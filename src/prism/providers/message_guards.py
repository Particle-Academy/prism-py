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
- A tool call or tool result id (a replayed stored block's ``id``,
  ``tool_use_id`` or ``call_id`` too) holding a lone surrogate is refused with
  ``invalid_tool_call_id``, as prism-ts refuses it: it is no Unicode text, it
  could only fail in the encoder as a bare ``UnicodeEncodeError``, and a
  decoder that replaces it reads two different such ids as one.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from prism.errors import ErrorCode, PrismError
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolResultMessage,
)

__all__ = [
    "RESERVED_ATTRIBUTES",
    "refuse_invalid_tool_call_ids",
    "refuse_non_system_prompts",
    "refuse_reserved_attributes",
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


def _not_unicode(value: Any) -> bool:
    """Whether ``value`` is a str holding a surrogate (in a str, always a lone one).

    A character scan, no pattern: it reads untrusted text in linear time.
    """
    return isinstance(value, str) and any(0xD800 <= ord(char) <= 0xDFFF for char in value)


def refuse_invalid_tool_call_ids(messages: Iterable[Message]) -> list[Message]:
    """The messages, once no tool call or tool result id in them holds a lone surrogate.

    Checked before anything is mapped; the error names no ids.

    :raises PrismError: ``invalid_tool_call_id``
    """
    checked = list(messages)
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
        if any(_not_unicode(each) for each in ids):
            raise PrismError.invalid_tool_call_id()
    return checked
