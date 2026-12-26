"""Token accounting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["Usage", "usage_counts_missing"]


def usage_counts_missing(usage: Any, keys: Sequence[str]) -> bool:
    """Whether the provider's usage object lacks a count a response is billed by.

    ``keys`` are the provider's names for the input and the output count. A
    count is present when it is an integer; one present and equal to 0 is a
    count. Cache counts are never among ``keys``: an absent one is not
    missing usage.
    """
    if not isinstance(usage, Mapping):
        return True
    return any(
        not isinstance(usage.get(key), int) or isinstance(usage.get(key), bool) for key in keys
    )


@dataclass
class Usage:
    """The token counts for a request.

    Every optional counter serialises as an explicit ``null`` when unset rather
    than vanishing from the payload. This is the object an application bills
    against, and a stored row that omits unset counters rebuilds with different
    arithmetic.
    """

    prompt_tokens: int
    completion_tokens: int
    cache_write_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    thought_tokens: int | None = None
    cost: float | None = None
    # Five-minute cache writes; Anthropic bills 1.25x the base input price.
    cache_write_5m_input_tokens: int | None = None
    # One-hour cache writes; Anthropic bills 2x the base input price.
    cache_write_1h_input_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_write_input_tokens": self.cache_write_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "thought_tokens": self.thought_tokens,
            "cost": self.cost,
            "cache_write_5m_input_tokens": self.cache_write_5m_input_tokens,
            "cache_write_1h_input_tokens": self.cache_write_1h_input_tokens,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Usage:
        return cls(
            prompt_tokens=data["prompt_tokens"],
            completion_tokens=data["completion_tokens"],
            cache_write_input_tokens=data.get("cache_write_input_tokens"),
            cache_read_input_tokens=data.get("cache_read_input_tokens"),
            thought_tokens=data.get("thought_tokens"),
            cost=data.get("cost"),
            cache_write_5m_input_tokens=data.get("cache_write_5m_input_tokens"),
            cache_write_1h_input_tokens=data.get("cache_write_1h_input_tokens"),
        )
