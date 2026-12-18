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

__all__ = [
    "RESERVED_ATTRIBUTES",
    "fold_key",
    "plain_attributes",
    "plain_key",
    "refuse_non_system_prompts",
    "refuse_reserved_attributes",
]

#: Matched after :func:`fold_key`, as decoders that match keys without regard
#: to case read ``Role`` and ``ROLE`` as ``role``.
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


#: The Turkic dotless and dotted i, which full case folding leaves apart from ``i``.
_TURKIC_I = str.maketrans({"\u0131": "i", "\u0130": "i"})


def fold_key(key: str) -> str:
    """A key as a decoder matching keys without regard to case or form may read it.

    A pure-ASCII key is lower-cased, as before. Any other key is put in NFKC,
    case folded, has the Turkic dotless and dotted i (and an ``i`` followed by
    a combining dot above, which case folding leaves) read as ``i``, and is put
    in NFKC again. So a key that is not pure ASCII and differs from a reserved
    or structural key only by case or compatibility form folds onto that key.
    """
    if key.isascii():
        return key.lower()
    folded = unicodedata.normalize("NFKC", key).casefold()
    folded = folded.translate(_TURKIC_I).replace("i\u0307", "i")
    return unicodedata.normalize("NFKC", folded)


def plain_key(key: str) -> str:
    """The text a key holds, as a plain :class:`str`.

    The JSON encoder writes a ``str`` subclass (a ``str`` enum member, say) as
    the text it holds, whatever its ``str()`` or case methods return, and a
    mapping matches it by that text. So that text is what is checked and sent.
    """
    return key if type(key) is str else str.__str__(key)


def plain_attributes(attributes: Mapping[Any, Any]) -> dict[str, Any]:
    """A user message's attributes with plain :class:`str` keys, once checked.

    :raises PrismError: ``reserved_message_attribute`` for a key that is not
        text, two keys holding the same text, or a key that folds onto a
        reserved key. Names no field or value.
    """
    plain: dict[str, Any] = {}
    for key, value in attributes.items():
        if not isinstance(key, str):
            raise _reserved()
        text = plain_key(key)
        if text in plain or fold_key(text) in RESERVED_ATTRIBUTES:
            raise _reserved()
        plain[text] = value
    return plain


def refuse_reserved_attributes(attributes: Mapping[Any, Any]) -> None:
    """:raises PrismError: ``reserved_message_attribute``. Names no field or value."""
    plain_attributes(attributes)


def _reserved() -> PrismError:
    return PrismError(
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
