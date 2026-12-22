"""A tool call the model asked for."""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from typing import Any, TypeVar

from prism import canonical
from prism.errors import ErrorCode, PrismError

__all__ = ["ToolCall"]

# The deepest nesting accepted. A provider wraps the arguments in its own request
# envelope, and the reference encodes that request with a depth limit of 512, so
# the limit leaves room for the deepest envelope.
_MAX_ARGUMENT_DEPTH = 500

# What a record holds in place of unusable arguments: text that is refused if the
# record is ever read back into a call.
_UNUSABLE_ARGUMENTS_RECORD = "]"

_T = TypeVar("_T")

#: The largest magnitude up to which a float holds every integer exactly.
_EXACT_INTEGER_LIMIT = 2**53


class _Derived:
    """The default of ``provider_item_id``: read from the call's ids."""

    def __repr__(self) -> str:
        return "<derived>"


_DERIVED: Any = _Derived()

_INTEGER_KEY = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)

_CONTROL_ESCAPES = {
    "\x08": "\\b",
    "\x09": "\\t",
    "\x0a": "\\n",
    "\x0c": "\\f",
    "\x0d": "\\r",
}


@dataclass
class ToolCall:
    """A single call, as the model emitted it.

    ``arguments`` is a union on purpose. Providers stream it as a JSON string
    and callers build it as a mapping, and the stored form keeps whichever it
    was given: normalising on the way in loses the provider's exact bytes, and
    normalising on the way out changes what gets re-sent.
    """

    id: str
    name: str
    arguments: str | dict[str, Any]
    result_id: str | None = None
    reasoning_id: str | None = None
    reasoning_summary: list[Any] | None = field(default=None)
    #: On OpenAI Responses, the item id the provider gave the call, or None.
    #: ``id`` is that item id when there is one, else the call id. Left out,
    #: it is read from the ids: the call's id when it is not its result id.
    provider_item_id: str | None = _DERIVED

    def __post_init__(self) -> None:
        if self.provider_item_id is _DERIVED:
            self.provider_item_id = (
                self.id
                if _is_id(self.id) and _is_id(self.result_id) and self.id != self.result_id
                else None
            )

    def decoded_arguments(self) -> dict[str, Any]:
        """The arguments as a mapping, decoding the string form if needed.

        These are the arguments a tool runs on, so they never carry a changed
        number: text holding a number spelled as a float that stands for an
        integer past 2^53 no float holds exactly is refused.

        Usable arguments are a JSON object, or empty text, which is no
        arguments and reads as ``{}``. Anything else is refused, never read as
        no arguments: null, a number, a list, text that decodes to anything but
        an object, text that cannot be decoded, and numbers that are not
        finite. So a tool is never run on an empty mapping the model did not
        send.

        :raises PrismError: with code ``malformed_tool_call_arguments`` when the
            arguments cannot be decoded or are not named values. Failing here,
            at mapping time, is the point: the alternative is a malformed
            function call reaching the provider. With code ``unsafe_integer``
            when usable arguments hold such an integer.
        """
        inexact: list[str] = []
        decoded = self._read(inexact)
        if inexact:
            raise PrismError.unsafe_integer(self.name)
        return decoded

    def readable_arguments(self) -> dict[str, Any]:
        """The arguments as a mapping, each number as a float reads it.

        For comparing and classifying a call, never for running it: refused
        exactly as :meth:`decoded_arguments` refuses, except that a number no
        float holds exactly is read as the nearest float.

        :raises PrismError: ``malformed_tool_call_arguments``
        """
        return self._read(None)

    def _read(self, inexact: list[str] | None) -> dict[str, Any]:
        if isinstance(self.arguments, str) and self.arguments == "":
            return {}

        decoded: Any = (
            self._decode(self.arguments, inexact)
            if isinstance(self.arguments, str)
            else self.arguments
        )

        # Integer-like keys are refused because the reference binds them to a
        # handler by position, and all three languages classify a call the same
        # way.
        if not isinstance(decoded, dict) or any(_is_integer_key(key) for key in decoded):
            raise PrismError.tool_call_arguments_not_an_object(self.name)

        # Admitted only if a follow-up request can carry it, in any language.
        if not _can_be_sent_back(decoded):
            raise PrismError.malformed_tool_call_arguments(self.name)

        return decoded

    @staticmethod
    def storable_arguments(value: Any) -> str | dict[str, Any]:
        """A provider's value as this class stores it.

        Text and a map are kept as given. No value, or null, is held as the
        text ``null``; any other value as a one-item list. Neither is an
        object, so each is refused whatever the value was: no arguments, ``0``
        and ``False`` must not turn into "no arguments" on the way in. The one
        reading of a provider's value, and of a stored record's.
        """
        if isinstance(value, (str, dict)):
            return value
        if value is None:
            return "null"

        try:
            return json.dumps([value])
        except (TypeError, ValueError):
            return "[null]"

    @staticmethod
    def append_argument_fragment(text: str, fragment: Any) -> str:
        """The accumulated text once a streamed fragment is added.

        A fragment that is not text makes the whole value unreadable, wherever
        it arrived: a leading ``]`` can never become valid JSON, whatever is
        appended after it.
        """
        if fragment is None:
            return text

        return text + fragment if isinstance(fragment, str) else f"]{text}"

    def replayable_arguments_text(self) -> str:
        """The arguments as text for a provider field that carries them as written.

        The original text, byte for byte, when it is valid JSON naming values,
        every number as written; otherwise the same value encoded, and ``{}``
        for no arguments or unusable ones.
        """
        if (
            isinstance(self.arguments, str)
            and not self.has_malformed_arguments()
            and self.readable_arguments()
        ):
            try:
                json.loads(self.arguments)
            except ValueError:
                pass  # Valid only after repair, so it is sent encoded.
            else:
                return self.arguments

        return canonical.encode(self.without_malformed_arguments().readable_arguments())

    def has_malformed_arguments(self) -> bool:
        """Whether :meth:`decoded_arguments` would refuse these arguments."""
        try:
            self.readable_arguments()
        except PrismError as error:
            if error.code == ErrorCode.MALFORMED_TOOL_CALL_ARGUMENTS:
                return True
            raise

        return False

    def without_malformed_arguments(self) -> ToolCall:
        """This call with unusable arguments replaced by none."""
        if not self.has_malformed_arguments():
            return self

        return replace(self, arguments={})

    def _decode(self, text: str, inexact: list[str] | None = None) -> Any:
        try:
            return _independent_of_caller_stack(lambda: _loads(text, inexact))
        except (ValueError, RuntimeError) as exc:
            # RuntimeError covers RecursionError, and a thread that could not start.
            raise PrismError.malformed_tool_call_arguments(self.name) from exc

    def to_dict(self) -> dict[str, Any]:
        """The stored record.

        Unusable arguments are never kept: the record holds a fixed text that is
        refused if it is ever read back into a call, and says so with
        ``arguments_malformed``, as the reference does.
        """
        malformed = self.has_malformed_arguments()

        return {
            "id": self.id,
            "name": self.name,
            "arguments": _UNUSABLE_ARGUMENTS_RECORD if malformed else self.arguments,
            **({"arguments_malformed": True} if malformed else {}),
            "result_id": self.result_id,
            "reasoning_id": self.reasoning_id,
            "reasoning_summary": self.reasoning_summary,
            # Always stated, null when the call has none.
            "provider_item_id": self.provider_item_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        # A record marked unusable stays unusable, whatever arguments it carries;
        # absent arguments, null and any value but text or a map are unusable.
        malformed = data.get("arguments_malformed") is True
        given = data.get("provider_item_id", _DERIVED)

        return cls(
            id=data["id"],
            name=data["name"],
            arguments=_UNUSABLE_ARGUMENTS_RECORD
            if malformed
            else cls.storable_arguments(data.get("arguments")),
            result_id=data.get("result_id"),
            reasoning_id=data.get("reasoning_id"),
            reasoning_summary=data.get("reasoning_summary"),
            # A record written before the field existed reads it from its ids.
            provider_item_id=given if given is _DERIVED or _is_id(given) else None,
        )


def _loads(text: str, inexact: list[str] | None = None) -> Any:
    """Decode ``text``; each float literal no float holds as the integer it
    stands for is added to ``inexact`` when it is given."""

    def parse_float(literal: str) -> float:
        value = float(literal)
        if inexact is not None and _stands_for_an_integer_no_float_holds(literal, value):
            inexact.append(literal)
        return value

    try:
        return json.loads(text, parse_constant=_refuse_constant, parse_float=parse_float)
    except ValueError:
        # Some providers (DeepSeek when streaming, notably) emit raw control
        # characters inside string values, which RFC 8259 requires to be
        # escaped. Escape them in place — stripping them would corrupt
        # intentional newlines and tabs — and decode again.
        if inexact is not None:
            inexact.clear()
        return json.loads(
            _escape_control_characters_in_strings(text),
            parse_constant=_refuse_constant,
            parse_float=parse_float,
        )


def _stands_for_an_integer_no_float_holds(literal: str, value: float) -> bool:
    """Whether a float literal is an integer past 2^53 that its float is not.

    A float of magnitude below 2^53 is never the nearest float of a larger
    number, and one that is not finite leaves the arguments unusable anyway.
    """
    if not math.isfinite(value) or abs(value) < _EXACT_INTEGER_LIMIT:
        return False
    try:
        exact = Decimal(literal)
    except InvalidOperation:
        return False
    _sign, digits, exponent = exact.as_tuple()
    if not isinstance(exponent, int):
        return False
    if exponent < 0 and any(digits[exponent:]):
        return False  # A fraction: not an integer at all.
    return abs(exact) > _EXACT_INTEGER_LIMIT and Decimal(value) != exact


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _independent_of_caller_stack(work: Callable[[], _T]) -> _T:
    """Run ``work`` so that its answer does not depend on the caller's stack depth.

    The decoder and the encoder recurse once per nesting level, and Python
    counts those levels against the same limit as the caller's own frames. A
    caller already deep in its stack would otherwise see valid arguments refused
    that a shallow caller sees accepted. When the first attempt runs out of
    room, the work is done again on a new thread, whose stack starts empty, so
    the answer is the one any caller gets. Input that is still too deep there is
    too deep for every caller.
    """
    try:
        return work()
    except RecursionError:
        pass

    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        # Any failure is handed back and raised on the caller's thread.
        try:
            outcome.append((True, work()))
        except BaseException as error:
            outcome.append((False, error))

    thread = threading.Thread(target=run, name="prism-tool-call-arguments", daemon=True)
    thread.start()
    thread.join()

    succeeded, value = outcome[0]
    if not succeeded:
        raise value

    return value  # type: ignore[no-any-return]


def _refuse_constant(name: str) -> Any:
    """``NaN`` and ``Infinity`` are not JSON; Python's decoder accepts them."""
    raise ValueError(f"{name} is not valid JSON")


def _has_lone_surrogate(text: str) -> bool:
    return not text.isascii() and any("\ud800" <= char <= "\udfff" for char in text)


def _is_finite_number(value: int | float) -> bool:
    """Whether the number fits a double, which is what the other languages hold."""
    if isinstance(value, float):
        return math.isfinite(value)

    try:
        float(value)
    except OverflowError:
        return False

    return True


def _can_be_sent_back(root: dict[str, Any]) -> bool:
    """Whether a decoded value survives the encode a follow-up request uses.

    In every language: no non-finite number, no key starting with NUL, no lone
    surrogate, and no deeper than the limit. Walked a level at a time, so deep
    input cannot overflow the call stack, and only nested values are held.
    """
    level: list[Any] = [root]
    depth = 1

    while level:
        following: list[Any] = []

        for value in level:
            if isinstance(value, dict):
                for key in value:
                    if (
                        not isinstance(key, str)
                        or key.startswith("\x00")
                        or _has_lone_surrogate(key)
                    ):
                        return False
                items = value.values()
            else:
                items = value

            for item in items:
                if isinstance(item, bool):
                    continue
                if isinstance(item, (int, float)):
                    if not _is_finite_number(item):
                        return False
                elif isinstance(item, str):
                    if _has_lone_surrogate(item):
                        return False
                elif isinstance(item, (list, dict)):
                    if depth >= _MAX_ARGUMENT_DEPTH:
                        return False
                    following.append(item)

        level = following
        depth += 1

    try:
        _independent_of_caller_stack(lambda: canonical.encode(root))
    except (TypeError, ValueError, RuntimeError, PrismError):
        # RuntimeError covers RecursionError, and a thread that could not start.
        return False

    return True


def _is_integer_key(key: object) -> bool:
    """A key PHP would store as an integer: canonical decimal, within 64 bits."""
    if isinstance(key, int):
        return True

    # Twenty characters is the longest 64-bit integer, with its sign.
    if not isinstance(key, str) or len(key) > 20 or _INTEGER_KEY.fullmatch(key) is None:
        return False

    return -(2**63) <= int(key) <= 2**63 - 1


def _escape_control_characters_in_strings(raw: str) -> str:
    """Escape raw control characters inside JSON string literals.

    Anything else is left as it is, so that the decode refuses it: a control
    character outside a string, or straight after a backslash, has no value it
    can be repaired to.
    """
    result: list[str] = []
    in_string = False
    escaped = False

    for char in raw:
        if ord(char) <= 0x1F:
            if in_string and not escaped:
                result.append(_CONTROL_ESCAPES.get(char, f"\\u{ord(char):04x}"))
            else:
                result.append(char)
            escaped = False
            continue

        result.append(char)

        if escaped:
            escaped = False
        elif in_string and char == "\\":
            escaped = True
        elif char == '"':
            in_string = not in_string

    return "".join(result)
