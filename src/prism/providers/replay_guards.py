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
  result with its call by id alone, so the pairing is checked on the messages
  BUILT, the request actually sent.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from prism.errors import PrismError
from prism.providers.message_guards import refuse_non_system_prompts, refuse_reserved_attributes
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolResultMessage,
    UserMessage,
)
from prism.value_objects.replayable_messages import replayable_messages

__all__ = [
    "build_id_keyed_messages",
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


def refuse_invalid_tool_call_ids(messages: Sequence[Any]) -> None:
    """Refuse a tool call or result whose id is not well-formed text.

    A tool call's id must be a well-formed string, and its result id a
    well-formed string or ``None`` and never empty: it is the id its result is
    sent under. A tool result's call id must be a well-formed string, and its
    result id a well-formed string or ``None``. The types say so, but a value
    built from JSON or by hand can carry ``None``, a number or a mapping there,
    and such an id could pair a result with a call it does not answer.

    :raises PrismError: ``invalid_tool_call_id``; names no ids.
    """

    def optional(value: Any) -> bool:
        return value is None or is_well_formed_id(value)

    for message in messages:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                call_id = getattr(call, "id", _MISSING)
                result_id = getattr(call, "result_id", _MISSING)
                if not is_well_formed_id(call_id) or not optional(result_id) or result_id == "":
                    raise PrismError.invalid_tool_call_id()
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                call_id = getattr(result, "tool_call_id", _MISSING)
                result_id = getattr(result, "tool_call_result_id", _MISSING)
                if not is_well_formed_id(call_id) or not optional(result_id):
                    raise PrismError.invalid_tool_call_id()


def refuse_reserved_message_attributes(messages: Sequence[Any]) -> None:
    """Every user message's attributes, before anything is mapped.

    :raises PrismError: ``reserved_message_attribute``
    """
    for message in messages:
        if isinstance(message, UserMessage):
            refuse_reserved_attributes(message.additional_attributes)


def refuse_conversation(messages: Sequence[Any], system_prompts: Sequence[Any] = ()) -> None:
    """The checks every provider makes on the conversation before mapping it.

    :raises PrismError: ``unknown_message_type``, ``reserved_message_attribute``,
        ``invalid_tool_call_id``
    """
    refuse_non_system_prompts(system_prompts)
    refuse_reserved_message_attributes(messages)
    refuse_invalid_tool_call_ids(messages)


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
            if form in seen or (form in _STRUCTURAL_KEYS and written != form):
                raise PrismError.unreplayable_stored_content()
            seen.add(form)
        if not _unambiguous_type(stored.get("type")):
            raise PrismError.unreplayable_stored_content()
        if stored.get("type") == "message" and "role" in stored and stored["role"] != "assistant":
            raise PrismError.unreplayable_stored_content()


# ---------------------------------------------------------------------------
# id-keyed wires: Mistral and OpenAI Chat Completions
# ---------------------------------------------------------------------------


def _serialised(value: Any) -> str | None:
    """An id as the request writes it. Distinct values that write alike are one id."""
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return None


def build_id_keyed_messages(
    messages: Sequence[Message],
    system_prompts: Sequence[SystemMessage],
    map_message: Callable[[Message], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Build a chat-completions request's messages, then check them as built.

    A call whose arguments could not be parsed is sent with empty arguments
    only once a result answers it (see :func:`replayable_messages`). On these
    wires a tool message answers a call by its ``tool_call_id`` alone, so the
    built request must show it: the call is the only one with its id in its
    assistant message, and a tool message naming that id follows it before any
    later assistant message holding the id. Otherwise the request is refused.

    :raises PrismError: ``unknown_message_type``, ``invalid_tool_call_id``,
        ``reserved_message_attribute``, ``malformed_tool_call_arguments``
    """
    refuse_conversation(messages, system_prompts)
    built: list[dict[str, Any]] = []
    for prompt in system_prompts:
        built.extend(map_message(prompt))
    stand_ins: list[tuple[dict[str, Any], dict[str, Any], AssistantMessage, int]] = []

    for index, message in enumerate(replayable_messages(messages)):
        mapped = map_message(message)
        built.extend(mapped)
        source = messages[index]
        if not isinstance(source, AssistantMessage) or not mapped:
            continue
        sent = mapped[0].get("tool_calls")
        if not isinstance(sent, list):
            continue
        for at, call in enumerate(source.tool_calls):
            wire = sent[at] if at < len(sent) else None
            if call.has_malformed_arguments() and isinstance(wire, dict):
                stand_ins.append((mapped[0], wire, source, at))

    for sent_message, sent_call, assistant, at in stand_ins:
        if _answered_on_wire(built, sent_message, sent_call):
            continue
        # Reading the arguments raises the precise refusal.
        assistant.tool_calls[at].decoded_arguments()
        raise PrismError.malformed_tool_call_arguments(assistant.tool_calls[at].name)

    return built


def _answered_on_wire(
    built: list[dict[str, Any]], message: dict[str, Any], call: dict[str, Any]
) -> bool:
    call_id = _serialised(call.get("id"))
    calls = message.get("tool_calls") or []
    if call_id is None or sum(1 for other in calls if _serialised(other.get("id")) == call_id) != 1:
        return False

    def names(candidate: dict[str, Any]) -> bool:
        tool_calls = candidate.get("tool_calls")
        return isinstance(tool_calls, list) and any(
            isinstance(other, dict) and _serialised(other.get("id")) == call_id
            for other in tool_calls
        )

    start = next(i for i, item in enumerate(built) if item is message)
    for following in built[start + 1 :]:
        if (
            following.get("role") == "tool"
            and _serialised(following.get("tool_call_id")) == call_id
        ):
            return True
        if following.get("role") == "assistant" and names(following):
            return False

    return False
