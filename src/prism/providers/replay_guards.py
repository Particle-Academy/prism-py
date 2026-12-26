"""Checks on replayed tool calls, tool results and stored provider content.

A MODULE, not a package: a directory here would be read as another provider.

Every refusal here happens before anything is sent and names no id, argument
or content. The codes and the rules are prism-ts 0.13.0's; the codes are the
shared contract across the ports.

- :func:`refuse_invalid_tool_call_ids`: an id that is not text, or not
  well-formed text, could pair a result with a call it does not answer.
- :func:`refuse_ambiguous_stored_content`: replayed stored blocks and items a
  lenient decoder (one matching keys without regard to case, or binding
  ``type`` to an enum without regard to case or separators) could read as
  something other than what the pairing checked.
- :func:`build_id_keyed_messages`: Mistral and OpenAI Chat Completions pair a
  result with its call by id alone. A stored conversation is sent there as it is
  stored; a new reply whose calls could not be told apart is refused when it
  arrives.
"""

from __future__ import annotations

import json
import re
import secrets
import unicodedata
from collections import Counter
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any, Literal, TypeVar, cast

from prism import canonical
from prism._php import data_get
from prism.enums import FinishReason
from prism.errors import PrismError
from prism.providers.message_guards import refuse_non_system_prompts, refuse_reserved_attributes
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolResultMessage,
    UserMessage,
)
from prism.value_objects.replayable_messages import without_empty_calls
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = [
    "INVISIBLE_ID_CODEPOINTS",
    "PAIRING_KEYS",
    "PairingKey",
    "build_id_keyed_messages",
    "is_empty_id",
    "is_well_formed_id",
    "refuse_ambiguous_stored_content",
    "refuse_invalid_tool_call_ids",
    "refuse_reserved_message_attributes",
    "wire_key",
]

_MISSING = object()


def is_well_formed_id(value: Any) -> bool:
    """Whether ``value`` is a string holding no surrogate code point.

    Python keeps a lone surrogate, and even a surrogate PAIR, as separate code
    points: neither is Unicode text, neither can be encoded as UTF-8, and
    decoders that replace one (with U+FFFD) read two different such ids as one.
    An astral character is one code point and is well-formed.
    """
    return isinstance(value, str) and (
        value.isascii() or not any("\ud800" <= char <= "\udfff" for char in value)
    )


#: The key a wire format pairs a tool result with its call by. Results are
#: paired by the key each provider's wire format carries, so an empty key pairs
#: nothing and is refused (see :func:`refuse_invalid_tool_call_ids`):
#:
#: - ``id``: the call's id (Anthropic ``tool_use_id``, Chat Completions and
#:   Mistral ``tool_call_id``).
#: - ``call_id``: OpenAI Responses, a call's result id, or its id when it has none.
#:
#: A wire format that pairs results by tool NAME (as some local servers' native
#: formats do) is neither of these. Its mapper must pair by the name, under the
#: same rule: a key made only of :data:`INVISIBLE_ID_CODEPOINTS` is empty and
#: pairs nothing, and any other key is compared exactly as given. It must add a
#: key here before it ships.
PairingKey = Literal["id", "call_id"]

#: The pairing keys of each built-in provider's wire formats. A provider built
#: in must be classified here before it ships; a test checks the registry
#: against this.
PAIRING_KEYS: Mapping[str, tuple[PairingKey, ...]] = {
    "anthropic": ("id",),
    "mistral": ("id",),
    "openai": ("call_id", "id"),
}

#: The codepoints an id may be made of and still be EMPTY: the ASCII controls
#: U+0000 and U+0009..U+000D, every space separator, the line and paragraph
#: separators, U+0085, and the zero-width characters U+200B..U+200D and U+FEFF.
#: Spelled out as data, identically in every language of the ecosystem: each
#: language's own whitespace (``str.strip``, ``trim()``, ``\s``) disagrees with
#: the others'. They decide only whether an id is empty. An id holding any other
#: codepoint is compared exactly as given and never stripped, since stripping
#: would rename an id the provider sent.
INVISIBLE_ID_CODEPOINTS: tuple[int, ...] = (
    0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
    0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
)  # fmt: skip

_INVISIBLE_ID_SET = frozenset(chr(codepoint) for codepoint in INVISIBLE_ID_CODEPOINTS)


def is_empty_id(value: str) -> bool:
    """Whether an id is empty: it has no codepoint outside :data:`INVISIBLE_ID_CODEPOINTS`.

    The empty string is empty. Nothing is stripped: an id is either empty or
    compared exactly as given.
    """
    return all(char in _INVISIBLE_ID_SET for char in value)


#: The characters of a minted Mistral id: Mistral accepts exactly nine of them.
MISTRAL_ID_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

MintedIdForm = Literal["call", "mistral"]


def history_call_ids(messages: Sequence[Message]) -> set[str]:
    """Every tool-call id a conversation already holds: its calls and its results."""
    held: set[str] = set()
    for message in messages:
        if isinstance(message, AssistantMessage):
            calls = message.tool_calls or ()  # None is read as no calls
            held.update(call.id for call in calls if isinstance(call.id, str))
        elif isinstance(message, ToolResultMessage):
            held.update(
                result.tool_call_id
                for result in message.tool_results
                if isinstance(result.tool_call_id, str)
            )
    return held


def _draw_call_id(form: MintedIdForm) -> str:
    if form == "mistral":
        return "".join(secrets.choice(MISTRAL_ID_ALPHABET) for _ in range(9))
    return f"call_{secrets.token_hex(16)}"


def received_call_ids(
    ids: Sequence[str],
    history: Sequence[Message] = (),
    form: MintedIdForm = "call",
    *,
    restart: bool = False,
) -> list[str]:
    """The ids of one response's calls, each usable as a pairing key.

    A call received with an empty or invisible-only id is given one from the
    operating system's secure source: ``call_`` and 32 lowercase hex digits
    (128 bits), or for Mistral, which accepts nothing else, nine ASCII letters
    and digits (about 53 bits). It is drawn again until it is distinct from
    every other id of the response and from every tool-call id already in the
    request's messages (``history``). An id with a visible codepoint is kept
    exactly as received, unless ``restart`` is set (a provider's
    ``call_ids_restart_per_reply``): every call is then given one. Only calls a
    provider sends get an id; replay never gives one.
    """
    taken = history_call_ids(history)
    taken.update(call_id for call_id in ids if not is_empty_id(call_id))
    out: list[str] = []
    for call_id in ids:
        if restart or is_empty_id(call_id):
            minted = _draw_call_id(form)
            while minted in taken:
                minted = _draw_call_id(form)
            taken.add(minted)
            call_id = minted
        out.append(call_id)
    return out


def refuse_invalid_tool_names(tools: Sequence[Any]) -> None:
    """Refuse tools whose name a model could not call them by.

    A name that is not a string, is empty, or is made only of
    :data:`INVISIBLE_ID_CODEPOINTS` is refused. Checked when a tool is
    registered and again when each provider builds its tools body, so a name
    changed after registration, or a request built without the builder, is
    refused before anything is sent. A visible name is kept exactly.

    :raises PrismError: ``invalid_tool_name``; names no tool.
    """
    for tool in tools:
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or is_empty_id(name):
            raise PrismError.invalid_tool_name()


def is_printable_ascii(value: str) -> bool:
    return all(" " <= character <= "~" for character in value)


def _letters(key: str) -> str:
    return "".join(character for character in key.lower() if character.isalnum())


def refuse_unclear_keys(raw: Any, fields: Sequence[str], kind: str | None = None) -> None:
    """The provider's own keys of one block, item, call or piece as received. With
    ``kind``, ``fields`` are those of this ``type``, and any other has only a type.

    A key that reads like a missing field (another case, a space or a hyphen) would
    lose what it holds: a tool would run without its arguments. One outside printable
    ASCII could be a field in another alphabet, and a ``type`` that holds others is no
    type: both are always refused. What a field holds is not looked at.

    :raises PrismError: ``unreplayable_stored_content``
    """
    if not isinstance(raw, Mapping):
        return
    if kind is not None:
        fields = ("type", *fields) if raw.get("type") == kind else ("type",)
    if isinstance(raw.get("type"), list | Mapping) or not all(map(is_printable_ascii, raw)):
        raise PrismError.unclear_tool_call()
    refuse_another_spelling(raw, fields)


def refuse_another_spelling(raw: Any, fields: Sequence[str]) -> None:
    """Only a key that reads like a missing field, for an object that holds none of a
    call's own fields: a stream event, a chunk, a choice or a response.

    :raises PrismError: ``unreplayable_stored_content``
    """
    if not isinstance(raw, Mapping):
        return
    missing = {_letters(field) for field in fields if raw.get(field) is None}
    if any(key not in fields and _letters(key) in missing for key in raw):
        raise PrismError.unclear_tool_call()


def refuse_unclear_type(event: Mapping[str, Any], known: Sequence[str]) -> None:
    """A stream event whose ``type``, the key or its value, is another spelling of one
    that is read. Ignored, it could leave a call without its arguments.

    :raises PrismError: ``unreplayable_stored_content``
    """
    refuse_another_spelling(event, ("type",))
    kind = event.get("type")
    if kind is None or kind in known:
        return
    if not isinstance(kind, str) or _letters(kind) in map(_letters, known):
        raise PrismError.unclear_tool_call()


def refuse_calls_sharing_an_id(ids: Sequence[Any]) -> None:
    """The ids of one reply's calls as received, before any call is handed over.

    Two calls sharing an id could not be told apart by the result that names it.
    An id that is absent, not text, or empty (see :func:`is_empty_id`) is no id,
    and is shared with none. Only the calls of this reply are compared: an id a
    server uses again in a later step is accepted here.

    :raises PrismError: ``duplicate_tool_call_id``; names no ids.
    """
    given = [value for value in ids if isinstance(value, str) and not is_empty_id(value)]
    if len(set(given)) < len(given):
        raise PrismError.shared_tool_call_id()


def refuse_calls_with_a_used_id(calls: Sequence[ToolCall], messages: Sequence[Message]) -> None:
    """The calls of a Responses reply, before any is handed over. An application may
    know a call by either of its two ids, and may hold a yes under it, so neither may
    be one that an earlier call or result has. An empty id is no id.

    :raises PrismError: ``duplicate_tool_call_id``; names no ids.
    """

    def ids(*given: Any) -> set[str]:
        return {each for each in given if isinstance(each, str) and not is_empty_id(each)}

    used: set[str] = set()
    for message in messages:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls or ():  # None is read as no calls
                used |= ids(call.id, call.result_id)
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                used |= ids(result.tool_call_id, result.tool_call_result_id)
    if any(used & ids(call.id, call.result_id) for call in calls):
        raise PrismError.used_tool_call_id()


def refuse_calls_that_could_not_follow(
    reply: AssistantMessage,
    messages: Sequence[Message],
    build: Callable[[Sequence[Message]], object],
) -> None:
    """One reply, before any of its calls is handed over, as the next request would send it.

    ``reply`` is the turn an application stores: the text, the calls and the
    provider content of the response. ``messages`` are those of the request it
    answers, and ``build`` maps messages onto a request of that provider. The
    next request holds this turn and a result for each of its calls, and is built
    here by the function that will build it then, so no tool runs for a reply
    that could not be sent back. A reply without a call is checked too. What a user
    turn holds is left out, so no attachment is read again. The id of an
    earlier call that still has no result is refused on every provider: a result
    could then be meant for either call. Mistral and Chat Completions send a
    stored conversation as it is, so there this is the check that stops a
    repeated id before a tool runs.

    A stream returns no provider content, so nothing but its calls is stored and
    checked. If a stream ever returns such content, it belongs into ``reply``.

    :raises PrismError: as building that request does, and
        ``unreplayable_stored_content`` where building it fails in any other way.
        The earlier messages were built the same way for the request just
        answered, so the refusal is about the reply. An app that reads a stored
        reply itself, beside messages that cannot be sent, is refused for those.
    """
    if not reply.tool_calls and not reply.additional_content:
        return
    # Everything that reads the reply stands inside, whatever the provider put there.
    try:
        waiting = _calls_without_a_result(without_empty_calls(messages))
        if any(call.id in waiting for call in reply.tool_calls):
            raise PrismError.duplicate_tool_call_id()
        earlier = [UserMessage("") if isinstance(each, UserMessage) else each for each in messages]
        results = [
            ToolResult(
                call.id,
                call.name,
                {} if call.has_malformed_arguments() else call.decoded_arguments(),
                "",
                call.result_id,
            )
            for call in reply.tool_calls
        ]
        build([*earlier, reply, *([ToolResultMessage(results)] if results else [])])
    except PrismError:
        raise
    except Exception:
        # The reply holds something the mapping cannot read: a refusal with a name.
        raise PrismError.unreplayable_stored_content() from None


def refuse_unclear_reply(reply: Any) -> None:
    """The body of a whole Chat Completions or Mistral reply, down to its calls."""
    choice = data_get(reply, "choices.0")
    refuse_another_spelling(reply, ("choices",))
    refuse_another_spelling(choice, ("message",))
    refuse_unclear_calls(data_get(choice, "message"))
    # One that cannot be read would be lost without a word.
    calls = data_get(choice, "message.tool_calls")
    listed = isinstance(calls, list) and all(isinstance(call, dict) for call in calls)
    if calls not in (None, "", {}) and not listed:
        raise PrismError.unclear_tool_call()


def refuse_unclear_calls(message: Any, *own: str) -> None:
    """:func:`refuse_unclear_keys` for the message of a Chat Completions or Mistral
    reply, whole or one streamed piece of it, and for its content blocks and calls.
    ``own`` are the fields only a piece of a call has."""
    refuse_unclear_keys(message, ("tool_calls", "content"))
    blocks, calls = (data_get(message, name) for name in ("content", "tool_calls"))
    for block in blocks if isinstance(blocks, list) else ():
        refuse_unclear_keys(block, ("type",))
    for call in calls if isinstance(calls, list) else ():
        refuse_unclear_keys(call, ("id", "function", *own))
        refuse_unclear_keys(data_get(call, "function"), ("name", "arguments"))


def close_received_calls(calls: Sequence[ToolCall], finish_reason: FinishReason) -> list[ToolCall]:
    """The calls of one reply, once its finish reason is known.

    A reply that did not finish by itself may have stopped inside its last call
    (see :meth:`ToolCall.cut_off`). The calls before it are complete.
    """
    closed = list(calls)
    if closed and finish_reason not in (FinishReason.STOP, FinishReason.TOOL_CALLS):
        closed[-1] = closed[-1].cut_off()
    return closed


def received_tool_name(value: Any) -> str:
    """The name of a tool call a provider sent, which must name its tool.

    A name that is absent, not a string, empty, or made only of the codepoints
    :func:`is_empty_id` lists names no tool, and is never given a default.
    Any other name is kept exactly as sent.

    :raises PrismError: ``invalid_tool_call_id``
    """
    if not isinstance(value, str) or is_empty_id(value):
        raise PrismError.unnamed_tool_call()
    return value


def refuse_invalid_tool_call_ids(messages: Sequence[Any], paired_by: PairingKey) -> None:
    """Refuse a tool call or result whose id is not well-formed text.

    A tool call's id must be a well-formed string, and its result id a
    well-formed string or ``None`` and never empty: it is the id its result is
    sent under. A tool result's call id must be a well-formed string, and its
    result id a well-formed string or ``None``. The types say so, but a value
    built from JSON or by hand can carry ``None``, a number or a mapping there,
    and such an id could pair a result with a call it does not answer.

    An id is EMPTY when it is made only of :data:`INVISIBLE_ID_CODEPOINTS` (see
    :func:`is_empty_id`); any other id is compared exactly as given. A result
    id, where there is one, may not be empty, and nor may the key the wire
    pairs by (``paired_by``): on ``id`` formats a call's or a result's id; on
    ``call_id`` (OpenAI Responses) the call_id a call is sent under (its result
    id, else its id) and the key a result is sent under (its result id, else
    its id).

    :raises PrismError: ``invalid_tool_call_id``; names no ids.
    """

    def optional(value: Any) -> bool:
        return value is None or is_well_formed_id(value)

    def key(own: Any, result_id: Any) -> str:
        # Both are well-formed strings (or the result id is None) by now.
        chosen = own if paired_by == "id" or result_id is None else result_id
        return str(chosen)

    for message in messages:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                call_id = getattr(call, "id", _MISSING)
                result_id = getattr(call, "result_id", _MISSING)
                if not is_well_formed_id(call_id) or not optional(result_id):
                    raise PrismError.invalid_tool_call_id()
                if result_id is not None and is_empty_id(str(result_id)):
                    raise PrismError.invalid_tool_call_id()
                if is_empty_id(key(call_id, result_id)):
                    raise PrismError.invalid_tool_call_id()
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                call_id = getattr(result, "tool_call_id", _MISSING)
                result_id = getattr(result, "tool_call_result_id", _MISSING)
                if not is_well_formed_id(call_id) or not optional(result_id):
                    raise PrismError.invalid_tool_call_id()
                if is_empty_id(key(call_id, result_id)):
                    raise PrismError.invalid_tool_call_id()


def refuse_reserved_message_attributes(messages: Sequence[Any]) -> None:
    """Every user message's attributes, before anything is mapped.

    :raises PrismError: ``reserved_message_attribute``
    """
    for message in messages:
        if isinstance(message, UserMessage):
            refuse_reserved_attributes(message.additional_attributes)


# ---------------------------------------------------------------------------
# stored provider content
# ---------------------------------------------------------------------------

#: The keys a replayed block or item is paired and typed by, on any provider.
_STRUCTURAL_KEYS = frozenset(
    {
        "id",
        "call_id",
        "type",
        "input",
        "arguments",
        "name",
        "tool_use_id",
        "content",
        "output",
        "role",
    }
)

#: Block and item types that carry, hold or answer a tool call.
_STRUCTURAL_TYPES = (
    "tool_use",
    "tool_result",
    "server_tool_use",
    "mcp_tool_use",
    "mcp_tool_result",
    "web_search_tool_result",
    "web_fetch_tool_result",
    "code_execution_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "function_call",
    "function_call_output",
)

_PLAIN_TYPE = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)


def _bare(type_name: str) -> str:
    return type_name.replace("_", "").replace("-", "")


_STRUCTURAL_BARE = frozenset(_bare(name) for name in _STRUCTURAL_TYPES)


def wire_key(key: Any) -> str:
    """A mapping key as the JSON encoder writes it.

    Python allows keys that are not strings, and :mod:`json` writes ``None``,
    booleans and numbers as text (``None`` becomes ``"null"``), so two keys
    that differ here can be one key on the wire.

    :raises PrismError: ``unreplayable_stored_content`` for a key the encoder
        cannot write at all.
    """
    if isinstance(key, str):
        return key
    try:
        written: str = next(iter(json.loads(json.dumps({key: 0}))))
        return written
    except (TypeError, ValueError) as error:
        raise PrismError.unreplayable_stored_content() from error


def _folded(key: str) -> str:
    """A key as a lenient decoder may read it: NFKC, then lower case."""
    return unicodedata.normalize("NFKC", key).lower()


def _unambiguous_type(value: Any) -> bool:
    """Whether only one decoder reading can be given to this ``type``.

    A string of lower-case letters, digits and underscores starting with a
    letter, and not a variant of a structural type: one that becomes a
    structural type once underscores and hyphens are dropped without being it,
    or ends in ``tooluse`` / ``toolresult`` that way without ending in
    ``_tool_use`` / ``_tool_result``.
    """
    if not isinstance(value, str) or _PLAIN_TYPE.fullmatch(value) is None:
        return False
    if value in _STRUCTURAL_TYPES:
        return True
    stripped = _bare(value)
    if stripped in _STRUCTURAL_BARE:
        return False
    if stripped.endswith("tooluse") and not value.endswith("_tool_use"):
        return False
    return not (stripped.endswith("toolresult") and not value.endswith("_tool_result"))


def refuse_ambiguous_stored_content(objects: Sequence[Mapping[Any, Any]]) -> None:
    """Refuse replayed stored blocks or items a lenient decoder reads differently.

    Checked on the top level of each block or item, which is where every id,
    type and input the pairing reads lives:

    - two keys that fold alike (NFKC, lower case), or a key that folds to a
      structural key without being it (``ID``, ``CALL_ID``, ``Type``);
    - a key outside printable ASCII, which no provider writes there;
    - a ``type`` that is not one plain lower-case name, or is a variant of a
      structural type;
    - a stored ``message`` item with a ``role`` other than ``assistant``.

    Nested values are data: nothing the pairing reads lives there.

    :raises PrismError: ``unreplayable_stored_content``
    """
    for stored in objects:
        seen: set[str] = set()
        for key in stored:
            written = wire_key(key)
            form = _folded(written)
            unclear = form in _STRUCTURAL_KEYS and written != form
            if form in seen or unclear or not is_printable_ascii(written):
                raise PrismError.unreplayable_stored_content()
            seen.add(form)
        if not _unambiguous_type(stored.get("type")):
            raise PrismError.unreplayable_stored_content()
        if stored.get("type") == "message" and "role" in stored and stored["role"] != "assistant":
            raise PrismError.unreplayable_stored_content()


# ---------------------------------------------------------------------------
# id-keyed wires: Mistral and OpenAI Chat Completions
# ---------------------------------------------------------------------------


@dataclass
class _OpenCalls:
    """The calls under one id that do not all have a result of their own yet."""

    calls: list[ToolCall] = field(default_factory=list)
    #: The calls no result was found for, by what they ask. Filled only when there are several.
    waiting: dict[tuple[str, str] | None, list[ToolCall]] = field(default_factory=dict)
    looked_at: int = 0
    answered: int = 0

    def closed_by(self, result: ToolResult) -> bool:
        """Whether every call has a result, now that ``result`` stands after them.

        One waiting call that asks for what the result answers takes it. Which
        one makes no difference: a later result stands after all of these calls too.
        """
        if len(self.calls) == 1:
            return True
        for call in self.calls[self.looked_at :]:
            self.waiting.setdefault(_asked_by_call(call), []).append(call)
        self.looked_at = len(self.calls)
        asked = _asked(result.tool_name, result.args or {})
        if asked is not None and self.waiting.get(asked):
            self.waiting[asked].pop()
            self.answered += 1
        return self.answered == len(self.calls)


def _asked(name: Any, arguments: Any) -> tuple[str, str] | None:
    """A tool and its arguments, to compare; ``None`` when they cannot be written."""
    try:
        written = canonical.comparable(arguments)
    except (TypeError, ValueError, RecursionError):
        return None
    return (str(name), written)


def _asked_by_call(call: ToolCall) -> tuple[str, str] | None:
    return _asked(call.name, {} if call.has_malformed_arguments() else call.decoded_arguments())


def _calls_without_a_result(messages: Sequence[Message]) -> set[str]:
    """The ids under which a call has no result of its own.

    Each call needs a result that stands after it, and no result serves two calls.
    One call takes any result with its id. Of several calls, each takes only a
    result with its tool and arguments, so one with no arguments is only for a call
    with none or with arguments that cannot be read, which is sent with none. Once
    an id is free, its calls so far are finished: a later call under the id starts
    anew.
    """
    open_calls: dict[str, _OpenCalls] = {}
    for message in messages:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                if isinstance(call.id, str):
                    open_calls.setdefault(call.id, _OpenCalls()).calls.append(call)
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                held = open_calls.get(result.tool_call_id)
                if held is not None and held.closed_by(result):
                    del open_calls[result.tool_call_id]
    return set(open_calls)


#: What the model reads for a call a person approved that has no result: whoever
#: ran it may have stopped before storing one.
MAY_HAVE_RUN = "Tool call has no stored result, it may have run"


def with_results_of_approved_calls(messages: Sequence[Message]) -> list[Message]:
    """The messages, with a result for each approved call the conversation left without one.

    Only for a call whose stored question has a stored yes and no other answer,
    with no result under its id after it and a later turn behind it, and with no
    stored no to another question about it, of its own turn or a later one. Nothing
    says whether it ran, and that is what its result says. A call whose arguments
    cannot be sent is left alone, and so is every other call without a result.
    """
    out = list(messages)
    # What stands after the message looked at, so the walk goes from the end.
    # A call a person refused counts as answered.
    answered: set[str] = set()
    said: dict[str, set[bool]] = {}
    clear = _approval_ids_of_one_call(messages)
    beside, turn_behind = len(out), False
    for at in range(len(messages) - 1, -1, -1):
        message = messages[at]
        if isinstance(message, ToolResultMessage):
            ids = [result.tool_call_id for result in message.tool_results]
            answered.update(each for each in ids if isinstance(each, str))
            for answer in _approval_rows(message.tool_approval_responses):
                if isinstance(answer.get("approval_id"), str):
                    yes = answer.get("approved") is True
                    said.setdefault(answer["approval_id"], set()).add(yes)
            continue
        if isinstance(message, AssistantMessage):
            answered.update(
                request["tool_call_id"]
                for request in _approval_rows(message.tool_approval_requests)
                if isinstance(request.get("tool_call_id"), str)
                and isinstance(request.get("approval_id"), str)
                and False in said.get(request["approval_id"], ())
            )
        if isinstance(message, AssistantMessage) and turn_behind:
            missing = _approved_without_a_result(message, answered, said, clear)
            if missing:
                out.insert(beside, ToolResultMessage(missing))
        beside, turn_behind = at, True
    return out


def _calls_with_an_id(turn: AssistantMessage) -> list[ToolCall]:
    """The turn's calls whose id is text. Anything else an application stored there is
    left to the check of the ids, which refuses it by name."""
    return [call for call in turn.tool_calls if isinstance(getattr(call, "id", None), str)]


def _approval_rows(stored: Any) -> list[Mapping[str, Any]]:
    """A message's approval questions or answers. ``None`` is read as none."""
    if not isinstance(stored, Iterable):
        return []
    return [row for row in stored if isinstance(row, Mapping)]


def _approval_ids_of_one_call(messages: Sequence[Message]) -> set[str]:
    """The approval ids whose yes can only be meant for one call: one question has it,
    or each question that has it names the same call, whose id no other call has."""
    calls: Counter[Any] = Counter()
    asked: dict[str, list[Any]] = {}
    for message in messages:
        if isinstance(message, AssistantMessage):
            calls.update(call.id for call in _calls_with_an_id(message))
            for each in _approval_rows(message.tool_approval_requests):
                if isinstance(each.get("approval_id"), str):
                    asked.setdefault(each["approval_id"], []).append(each.get("tool_call_id"))
    return {
        approval
        for approval, named in asked.items()
        if len(named) == 1
        or (
            isinstance(named[0], str)
            and calls[named[0]] == 1
            and named.count(named[0]) == len(named)
        )
    }


def _approved_without_a_result(
    turn: AssistantMessage,
    answered: Container[str],
    said: Mapping[str, set[bool]],
    clear: Container[str],
) -> list[ToolResult]:
    asked: dict[str, list[Any]] = {}
    for request in _approval_rows(turn.tool_approval_requests):
        if isinstance(request.get("tool_call_id"), str):
            of_call = asked.setdefault(request["tool_call_id"], [])
            if request.get("approval_id") not in of_call:
                of_call.append(request.get("approval_id"))
    if not asked:
        return []
    calls = _calls_with_an_id(turn)
    uses = Counter(call.id for call in calls)
    return [
        ToolResult(call.id, call.name, call.decoded_arguments(), MAY_HAVE_RUN, call.result_id)
        for call in calls
        if uses[call.id] == 1
        and call.id not in answered
        and len(own := asked.get(call.id, [])) == 1
        and isinstance(own[0], str)
        and own[0] in clear
        and said.get(own[0]) == {True}
        and not call.has_malformed_arguments()
    ]


@contextmanager
def _naming_the_way_out(messages: Sequence[Message]) -> Iterator[None]:
    try:
        yield
    except PrismError as error:
        if error.status != 400 or not _calls_without_a_result(
            with_results_of_approved_calls(without_empty_calls(messages))
        ):
            raise
        raise PrismError(
            error.code,
            f"{error.message} This conversation holds a tool call without a result. Store a "
            "result for it, or remove the call, then send again.",
            status=error.status,
            body=error.body,
        ).with_stream_failure_usage(error.stream_failure_usage()) from error


_Send = TypeVar("_Send", bound=Callable[..., Any])


def names_the_way_out(send: _Send) -> _Send:
    """A provider's ``text``, ``structured`` or ``stream``. When the provider refuses
    the request (status 400) and the conversation holds a call without a result,
    the error also says what the application can do. A stream is refused when it is
    called or when its first event is read."""

    @wraps(send)
    def sending(provider: Any, request: Any) -> Any:
        def reading(events: Iterator[Any]) -> Iterator[Any]:
            with _naming_the_way_out(request.messages):
                yield from events

        with _naming_the_way_out(request.messages):
            reply = send(provider, request)
        return reading(reply) if isinstance(reply, Iterator) else reply

    return cast(_Send, sending)


def build_id_keyed_messages(
    messages: Sequence[Message],
    system_prompts: Sequence[SystemMessage],
    map_message: Callable[[Message], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build a chat-completions request's messages: system prompts, then the conversation.

    A tool message answers a call by its ``tool_call_id`` alone. The conversation
    is sent as it is stored, an id stored as null as an empty one, and how a
    repeated id pairs is the server's: ids an earlier turn used, two calls or two
    results under one id, and a result that names no call all go out unchanged.
    What a new reply may bring is checked when it arrives
    (:func:`refuse_calls_that_could_not_follow`).

    A call whose arguments could not be parsed is sent with none once a later
    result names its id, whatever the result says. One no result names is refused.

    :raises PrismError: ``unknown_message_type``, ``invalid_tool_call_id``,
        ``reserved_message_attribute``, ``malformed_tool_call_arguments``
    """
    messages = with_results_of_approved_calls(without_empty_calls(messages, text_only=True))
    refuse_non_system_prompts(system_prompts)
    refuse_reserved_message_attributes(messages)
    _refuse_ids_that_are_not_text(messages)
    return [
        item
        for message in [*system_prompts, *_with_arguments_to_send(messages)]
        for item in map_message(message)
    ]


def _refuse_ids_that_are_not_text(messages: Sequence[Message]) -> None:
    """The id a call or a result is sent under is well-formed text, or none was stored.

    An empty id is sent as it is stored: a server may send none.

    :raises PrismError: ``invalid_tool_call_id``; names no ids.
    """
    for message in messages:
        given: list[Any] = []
        if isinstance(message, AssistantMessage):
            given = [getattr(call, "id", _MISSING) for call in message.tool_calls]
        elif isinstance(message, ToolResultMessage):
            given = [getattr(result, "tool_call_id", _MISSING) for result in message.tool_results]
        if any(value is not None and not is_well_formed_id(value) for value in given):
            raise PrismError.invalid_tool_call_id()


def _with_arguments_to_send(messages: Sequence[Message]) -> list[Message]:
    """The messages, with no arguments for each call whose own cannot be parsed and
    whose id a later result names. Any other such call is refused when it is mapped."""
    sent = list(messages)
    answered: set[str | None] = set()
    for at in range(len(sent) - 1, -1, -1):
        message = sent[at]
        if isinstance(message, ToolResultMessage):
            answered.update(result.tool_call_id for result in message.tool_results)
        elif isinstance(message, AssistantMessage) and answered:
            calls = [
                call.without_malformed_arguments() if call.id in answered else call
                for call in message.tool_calls
            ]
            sent[at] = replace(message, tool_calls=calls)
    return sent
