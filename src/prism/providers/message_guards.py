"""Refusals every provider's message mapping makes before anything is sent.

A MODULE, not a package: a directory here would be read as another provider.

Both close a way to send a turn the mapping never checked, and both match
prism-ts 0.13.0, code and key list alike:

- A user message's ``additional_attributes`` are spread into the request beside
  its ``role`` and ``content``. An attribute named ``role`` would turn it into a
  ``system`` (or assistant) turn that the placement and pairing checks never
  saw, so attributes that decide a turn's role, content or tool pairing are
  refused with ``reserved_message_attribute``.
- Anything but a :class:`SystemMessage` among the system prompts (only possible
  past the types) is refused with ``unknown_message_type``, rather than sent as
  the message it was, or read for its text into the system prompt.
- Replayed stored content (Anthropic ``content_blocks`` and
  ``thinking_blocks``, OpenAI ``output_items``) that a lenient decoder could
  read differently from what the checks here read is refused with
  ``unreplayable_stored_content``: a type that is not one plain lower-case
  name or is a variant of a structural type, a key holding a non-ASCII code
  point, two keys equal once A-Z alone is lower-cased, an ASCII key that
  lower-cases so to a structural key without being it, and a stored message item
  whose role is not ``assistant``.
- A tool call or tool result id (a replayed stored block's ``id``,
  ``tool_use_id`` or ``call_id`` too) holding a lone surrogate is refused with
  ``invalid_tool_call_id``, as prism-ts refuses it: it is no Unicode text, it
  could only fail in the encoder as a bare ``UnicodeEncodeError``, and a
  decoder that replaces it reads two different such ids as one.
- Every such id that is a ``str`` subclass is read as the exact string it
  holds before anything compares it: a subclass can define its own equality,
  and an id no set can find would be sent twice.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

from prism.errors import ErrorCode, PrismError
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolResultMessage,
    UserMessage,
)

__all__ = [
    "RESERVED_ATTRIBUTES",
    "STRUCTURAL_TYPES",
    "refuse_ambiguous_stored_content",
    "refuse_invalid_tool_call_ids",
    "refuse_non_system_prompts",
    "refuse_reserved_attributes",
    "refuse_role_keys",
]

#: Matched after NFKC normalisation and lower-casing, as decoders that match
#: keys without regard to case read ``Role`` and ``ROLE`` as ``role``.
RESERVED_ATTRIBUTES = frozenset(
    {
        "role",
        "content",
        "type",
        "tool_calls",
        "tool_call_id",
        "tool_use_id",
        "call_id",
        "function",
        "arguments",
        "input",
        "output",
    }
)


def _folded(key: Any) -> str:
    return unicodedata.normalize("NFKC", str(key)).lower()


def refuse_reserved_attributes(attributes: Mapping[Any, Any]) -> None:
    """:raises PrismError: ``reserved_message_attribute``. Names no field or value."""
    if any(_folded(key) in RESERVED_ATTRIBUTES for key in attributes):
        raise PrismError(
            ErrorCode.RESERVED_MESSAGE_ATTRIBUTE,
            "A user message's additional attributes may not set its role, content, type "
            "or tool-call fields.",
        )


def refuse_non_system_prompts(system_prompts: Iterable[Any]) -> None:
    """:raises PrismError: ``unknown_message_type`` for anything but a system message."""
    for prompt in system_prompts:
        if not isinstance(prompt, SystemMessage):
            raise PrismError.unknown_message_type(
                f"{type(prompt).__name__} among the system prompts; only a system message "
                "may be passed there"
            )


#: The top-level keys of a replayed stored block or item that hold an id.
_STORED_ID_KEYS = ("id", "tool_use_id", "call_id")

#: The stored content a provider map replays as blocks or items.
_REPLAYED_LISTS = ("content_blocks", "output_items")


def _not_unicode(value: Any) -> bool:
    """Whether ``value`` is a str holding a surrogate (in a str, always a lone one).

    A character scan, no pattern: it reads untrusted text in linear time.
    """
    return isinstance(value, str) and any(0xD800 <= ord(char) <= 0xDFFF for char in value)


def refuse_invalid_tool_call_ids(
    messages: Iterable[Message], *, result_ids: bool = False
) -> list[Message]:
    """The messages, once no tool call or tool result id in them is unusable.

    Checked over the whole request before anything is mapped or paired, so an
    empty id anywhere is refused as invalid before any step's pairing is
    judged; the error names no ids. An empty id is no id: on a wire that pairs
    by result id (``result_ids``, OpenAI Responses: the call_id) a call or
    result with an empty id is named by its result id when it has one. A user
    message's reserved attributes are refused before any id is read.

    :raises PrismError: ``reserved_message_attribute``, ``invalid_tool_call_id``
    """
    checked = list(messages)
    # A user message whose attributes would rewrite it is refused first, as
    # prism-ts refuses it, whatever else the request holds.
    for message in checked:
        if isinstance(message, UserMessage):
            refuse_reserved_attributes(message.additional_attributes)
    for message in checked:
        ids: list[Any] = []
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                ids.extend((call.id, call.result_id, call.reasoning_id))
            for stored in message.additional_content.values():
                if isinstance(stored, list):
                    for block in stored:
                        if isinstance(block, Mapping):
                            ids.extend(block.get(key) for key in _STORED_ID_KEYS)
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                ids.extend((result.tool_call_id, result.tool_call_result_id))
        if any(_not_unicode(each) for each in ids) or not _typed_ids(message):
            raise PrismError.invalid_tool_call_id()
        if not _named(message, result_ids):
            raise PrismError.invalid_tool_call_id()
    return [_exact_ids(message) for message in checked]


def _named(message: Message, result_ids: bool) -> bool:
    """Whether every call and result of the message is named by an id: its own
    when not empty, else, where results pair by result id, its result id."""

    def named(own: Any, result_id: Any) -> bool:
        return own != "" or (result_ids and result_id is not None)

    if isinstance(message, AssistantMessage):
        return all(named(call.id, call.result_id) for call in message.tool_calls)
    if isinstance(message, ToolResultMessage):
        return all(
            named(result.tool_call_id, result.tool_call_result_id)
            for result in message.tool_results
        )
    return True


def _typed_ids(message: Message) -> bool:
    """Whether every tool call and tool result id of the message has a type an id can have.

    A call's id and a result's call id are strings; a call's reasoning id is
    a string or absent; a call's result id and a result's result id are
    absent or a non-empty string (an empty id is no id, and a result id is
    the id a call is answered under). A value built from JSON or by hand can
    carry a number, a bool or a mapping there, which could pair a result with
    a call it does not answer, or fail later as something other than a typed
    refusal.
    """

    def optional(value: Any) -> bool:
        return value is None or isinstance(value, str)

    def result_id(value: Any) -> bool:
        return value is None or (isinstance(value, str) and value != "")

    if isinstance(message, AssistantMessage):
        # A replayed stored block or item: an id key it carries is a string.
        for key in _REPLAYED_LISTS:
            stored = message.additional_content.get(key)
            if isinstance(stored, list) and not all(
                optional(block.get(name))
                for block in stored
                if isinstance(block, Mapping)
                for name in _STORED_ID_KEYS
            ):
                return False
        return all(
            isinstance(call.id, str) and result_id(call.result_id) and optional(call.reasoning_id)
            for call in message.tool_calls
        )
    if isinstance(message, ToolResultMessage):
        return all(
            isinstance(result.tool_call_id, str) and result_id(result.tool_call_result_id)
            for result in message.tool_results
        )
    return True


def exact_id(value: Any) -> Any:
    """A ``str`` id as the exact string it holds; anything else as it is.

    ``str.__str__`` is called on the base type, so a subclass's own
    ``__str__``, ``__eq__`` or ``__hash__`` is never consulted.
    """
    if isinstance(value, str) and type(value) is not str:
        return str.__str__(value)
    return value


def _is_inexact(value: Any) -> bool:
    return isinstance(value, str) and type(value) is not str


def _exact_ids(message: Message) -> Message:
    """The message with every tool call, tool result and stored block id an exact ``str``."""
    if isinstance(message, AssistantMessage):
        calls = [
            replace(
                call,
                id=exact_id(call.id),
                result_id=exact_id(call.result_id),
                reasoning_id=exact_id(call.reasoning_id),
            )
            if any(_is_inexact(v) for v in (call.id, call.result_id, call.reasoning_id))
            else call
            for call in message.tool_calls
        ]
        stored: dict[str, Any] = {}
        for key, value in message.additional_content.items():
            if isinstance(value, list) and any(
                isinstance(block, Mapping)
                and any(_is_inexact(block.get(name)) for name in _STORED_ID_KEYS)
                for block in value
            ):
                stored[key] = [
                    {
                        name: exact_id(v) if name in _STORED_ID_KEYS else v
                        for name, v in block.items()
                    }
                    if isinstance(block, Mapping)
                    else block
                    for block in value
                ]
        if stored or any(
            new is not old for new, old in zip(calls, message.tool_calls, strict=True)
        ):
            return replace(
                message,
                tool_calls=calls,
                additional_content={**message.additional_content, **stored},
            )
        return message
    if isinstance(message, ToolResultMessage):
        results = [
            replace(
                result,
                tool_call_id=exact_id(result.tool_call_id),
                tool_call_result_id=exact_id(result.tool_call_result_id),
            )
            if _is_inexact(result.tool_call_id) or _is_inexact(result.tool_call_result_id)
            else result
            for result in message.tool_results
        ]
        if any(new is not old for new, old in zip(results, message.tool_results, strict=True)):
            return replace(message, tool_results=results)
    return message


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
        "cache_control",
    }
)

#: The block and item types that carry a tool call or result id the pairing
#: reads, or that hold or answer a call: Anthropic ``tool_use``,
#: ``tool_result``, ``server_tool_use``, ``mcp_tool_use``, ``mcp_tool_result``
#: and every server tool's ``*_tool_result``; OpenAI Responses
#: ``function_call`` and ``function_call_output``. prism-ts's list, the same.
STRUCTURAL_TYPES = (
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


def _bare(kind: str) -> str:
    """A type as a decoder binding it to an enum without regard to separators reads it."""
    return kind.replace("_", "").replace("-", "")


_STRUCTURAL_BARE = frozenset(_bare(kind) for kind in STRUCTURAL_TYPES)
_LOWER = frozenset("abcdefghijklmnopqrstuvwxyz")
_PLAIN = _LOWER | frozenset("0123456789_")


def _plain_name(kind: str) -> bool:
    """``[a-z][a-z0-9_]*``, by character scan (no pattern over untrusted text)."""
    return kind != "" and kind[0] in _LOWER and all(char in _PLAIN for char in kind)


def _unambiguous_type(kind: Any) -> bool:
    """Whether a replayed block's or item's ``type`` is one only one decoder reading can give.

    A string of lower-case letters, digits and underscores starting with a
    letter, and not a variant of a structural type (one that becomes a
    structural type once underscores are dropped, or ends like ``tool_use`` or
    ``tool_result`` without their underscores, without being it). Decoders that
    bind ``type`` to an enum read ``ToolUse``, ``tooluse``, `` tool_use`` and
    ``1`` alike, as the one type the checks here compare exactly.
    """
    if not isinstance(kind, str) or not _plain_name(kind):
        return False
    if kind in STRUCTURAL_TYPES:
        return True
    stripped = _bare(kind)
    if stripped in _STRUCTURAL_BARE:
        return False
    if stripped.endswith("tooluse") and not kind.endswith("_tool_use"):
        return False
    return not (stripped.endswith("toolresult") and not kind.endswith("_tool_result"))


_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ASCII_LOWER = str.maketrans(_UPPER, "abcdefghijklmnopqrstuvwxyz")


def _ascii_key(key: str) -> str | None:
    """``key`` with A-Z alone lower-cased; None when it holds a non-ASCII code point.

    The shared rule, the same in all three languages: no Unicode fold, as
    there is no list of the folds decoders use to guess at.
    """
    if any(ord(char) > 0x7F for char in key):
        return None
    return key.translate(_ASCII_LOWER)


def refuse_ambiguous_stored_content(objects: Iterable[Any]) -> None:
    """Refuse replayed stored blocks or items a lenient decoder could read differently.

    prism-ts's ``refuseAmbiguousStoredContent``, rule for rule, under the key
    rule shared by all three languages: a key holding any non-ASCII code point;
    two keys of one object equal once A-Z alone is lower-cased; an ASCII key
    whose A-Z-lower-cased form is a structural key without being it (``ID``,
    ``CALL_ID``, ``Type``); a ``type``
    that is not a plain lower-case name, or is a variant of a structural type;
    on a stored message item, a ``role`` other than ``assistant``. Checked on
    the top level of each block or item, where every id, type and input the
    pairing reads lives.

    :raises PrismError: ``unreplayable_stored_content``
    """
    for item in objects:
        if not isinstance(item, Mapping):
            raise PrismError.unreplayable_stored_content()
        seen: set[str] = set()
        for key in dict.keys(item) if isinstance(item, dict) else item.keys():
            if not isinstance(key, str):
                raise PrismError.unreplayable_stored_content()
            form = _ascii_key(key)
            if form is None or form in seen or (form in _STRUCTURAL_KEYS and key != form):
                raise PrismError.unreplayable_stored_content()
            seen.add(form)
        kind = item.get("type")
        if not _unambiguous_type(kind):
            raise PrismError.unreplayable_stored_content()
        if kind == "message" and "role" in item and item.get("role") != "assistant":
            raise PrismError.unreplayable_stored_content()


def refuse_role_keys(blocks: Iterable[Mapping[str, Any]]) -> None:
    """A stored Anthropic block never carries a ``role``: roles belong to messages.

    :raises PrismError: ``unreplayable_stored_content``
    """
    if any("role" in block for block in blocks):
        raise PrismError.unreplayable_stored_content()
