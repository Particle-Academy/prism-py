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
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from prism.errors import ErrorCode, PrismError
from prism.value_objects.messages import SystemMessage

__all__ = ["RESERVED_ATTRIBUTES", "refuse_non_system_prompts", "refuse_reserved_attributes"]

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
