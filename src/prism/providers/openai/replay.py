"""Ordered replay state; provider reasoning values remain opaque."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: The items a response keeps for replay.
_REPLAYABLE = ("message", "reasoning", "function_call")

#: The calls the provider runs itself, with their outcome in the item: a stored
#: one is sent as stored with the rest of its turn, never dropped.
PROVIDER_RUN_ITEMS = frozenset(
    {
        "mcp_call",
        "mcp_list_tools",
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
    }
)


def replayable_items(output: Sequence[Any], *, provider_run: bool = False) -> list[dict[str, Any]]:
    """The items of ``output`` a request may carry back, in order.

    ``provider_run`` keeps the calls the provider ran too: stored content
    replays them; what a response keeps for replay does not.
    """
    items = []
    for item in output:
        kind = item.get("type") if isinstance(item, Mapping) else None
        if kind not in _REPLAYABLE and not (provider_run and kind in PROVIDER_RUN_ITEMS):
            continue
        normalized = dict(item)
        if item.get("type") == "reasoning" and not isinstance(item.get("summary"), (list, dict)):
            normalized["summary"] = []
        items.append(normalized)
    return items


def response_replay_items(output: Sequence[Any]) -> list[dict[str, Any]]:
    kept = []
    followed_by_kept_item = False
    for item in reversed(replayable_items(output)):
        if item.get("type") == "function_call":
            followed_by_kept_item = False
            continue
        if item.get("type") == "reasoning" and not followed_by_kept_item:
            continue
        followed_by_kept_item = True
        kept.append(item)
    return list(reversed(kept))
