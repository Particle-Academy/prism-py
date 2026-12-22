"""Ids minted for tool calls a provider response did not identify.

A tool call received without an id, or with an empty one, is given a fresh
id here, the way particle-academy/prism does it (``ToolCallId::resolve()``
with ``EventID::generate()``): the provider's name, an underscore and a ULID.
The id is random, so it says nothing about the step, the call's place or its
arguments, and it is stored like any id the provider sent.

The ULID is built from the standard library: 48 bits of milliseconds since the
epoch and 80 random bits from :mod:`secrets`, written as 26 uppercase
Crockford base-32 characters.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from typing import Any

from prism.errors import PrismError

__all__ = ["event_id", "mistral_tool_call_id", "resolve_tool_call_id", "ulid"]

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ALPHANUMERIC = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def ulid() -> str:
    """A ULID: 26 uppercase Crockford base-32 characters, time first."""
    value = ((time.time_ns() // 1_000_000) & ((1 << 48) - 1)) << 80 | secrets.randbits(80)
    return "".join(_CROCKFORD[(value >> shift) & 31] for shift in range(125, -1, -5))


def event_id(prefix: str) -> str:
    """``<prefix>_<ULID>``."""
    return f"{prefix}_{ulid()}"


def _non_empty(value: str) -> bool:
    return value != ""


def _nine_alphanumeric(value: str) -> bool:
    return len(value) == 9 and all(character in _ALPHANUMERIC for character in value)


def resolve_tool_call_id(
    value: Any,
    provider: str,
    fallback: Callable[[], str] | None = None,
    check: Callable[[str], bool] = _non_empty,
) -> str:
    """The id a provider sent, or a minted one when it sent none or an empty one.

    :raises PrismError: ``provider_response_error`` when a minted id does not
        have the form the provider declares.
    """
    if isinstance(value, str) and value != "":
        return value

    minted = fallback() if fallback is not None else event_id(provider)
    if not check(minted):
        raise PrismError.provider_response_error(
            "The generated tool-call ID does not match the declared format."
        )
    return minted


def mistral_tool_call_id(value: Any) -> str:
    """Mistral's form: nine letters or digits, the end of a minted event id."""
    return resolve_tool_call_id(
        value,
        "mistral",
        fallback=lambda: event_id("mistral")[-9:],
        check=_nine_alphanumeric,
    )
