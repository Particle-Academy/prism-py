"""Cache marks in tool output are data, on every provider (G-391.2).

A ``cache_control`` anywhere in what a tool returned cannot place a
breakpoint, spend the caller's budget or get a conversation refused. Some
providers send a tool's result as text and some as it was returned (Chat
Completions, Mistral, and every gateway speaking their format, which may pass a
mark on to a model that honours it), so the marks are taken out once, where a
request's messages are set, for all of them: a provider added later reads the
same messages.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DroppedBreakpoint",
    "holds_cache_mark",
    "log_dropped_cache_marks",
    "without_cache_marks",
    "without_tool_output_marks",
]

logger = logging.getLogger("prism")


@dataclass(frozen=True)
class DroppedBreakpoint:
    """A cache mark that was not sent, and why."""

    #: ``derived`` or ``automatic``, or ``tool_output`` for a mark that arrived
    #: inside what a tool returned. An explicit mark is never dropped.
    kind: str
    #: Where it was. A breakpoint: ``tools.2``, ``system.0``,
    #: ``messages.5.content.1`` or ``cache_control``. A mark stripped from a tool
    #: result: that result in the request's messages, ``messages.2.tool_results.0``.
    #: One stripped from a replayed tool-result block: that block,
    #: ``messages.1.content.1``. However deep inside either it was.
    location: str
    #: ``last_block_ttl``, ``ttl_order``, ``breakpoint_limit`` or ``tool_output``.
    rule: str


def holds_cache_mark(value: Any) -> bool:
    """Whether ``value`` holds a non-null ``cache_control`` anywhere inside it.

    Iterative: output nested deep must not exhaust the stack.
    """
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            if current.get("cache_control") is not None:
                return True
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return False


def without_cache_marks(value: Any, where: str, dropped: list[DroppedBreakpoint]) -> Any:
    """A deep copy of ``value`` without any ``cache_control`` key, in document order.

    Each non-null mark removed is recorded in ``dropped`` as ``tool_output`` at
    ``where``: a path built per level would make deep output cost quadratic
    time. Iterative, and the original is never written to. A tuple comes back
    as a list, which is how it is sent.
    """
    root: list[Any] = [None]
    stack: list[tuple[Any, Any, Any]] = [(value, root, 0)]
    while stack:
        current, parent, slot = stack.pop()
        if isinstance(current, dict):
            copied: dict[Any, Any] = {}
            parent[slot] = copied
            children: list[tuple[Any, Any, Any]] = []
            for key, item in current.items():
                if key == "cache_control":
                    if item is not None:
                        dropped.append(DroppedBreakpoint("tool_output", where, "tool_output"))
                    continue
                copied[key] = None
                children.append((item, copied, key))
            stack.extend(reversed(children))
        elif isinstance(current, (list, tuple)):
            items: list[Any] = [None] * len(current)
            parent[slot] = items
            stack.extend(reversed([(item, items, i) for i, item in enumerate(current)]))
        else:
            parent[slot] = current
    return root[0]


def without_tool_output_marks(messages: Sequence[Any]) -> tuple[list[Any], list[DroppedBreakpoint]]:
    """The messages with every ``cache_control`` taken out of each tool result, and what went.

    A message with nothing to strip is kept as it was. A changed tool result
    message is a copy (``dataclasses.replace``, so its provider options and
    hint, the caller's own ``cacheType`` among them, carry over); the caller's
    message and its result are never written to.
    """
    # Imported here: the value objects import nothing from this module, and
    # the request imports this one.
    from prism.value_objects.messages import ToolResultMessage

    dropped: list[DroppedBreakpoint] = []
    result: list[Any] = []
    for index, message in enumerate(messages):
        if not isinstance(message, ToolResultMessage) or not any(
            holds_cache_mark(tool_result.result) for tool_result in message.tool_results
        ):
            result.append(message)
            continue
        tool_results = [
            dataclasses.replace(
                tool_result,
                result=without_cache_marks(
                    tool_result.result, f"messages.{index}.tool_results.{at}", dropped
                ),
            )
            if holds_cache_mark(tool_result.result)
            else tool_result
            for at, tool_result in enumerate(message.tool_results)
        ]
        result.append(dataclasses.replace(message, tool_results=tool_results))
    return result, dropped


def log_dropped_cache_marks(dropped: Sequence[DroppedBreakpoint]) -> None:
    """One warning on the ``prism`` logger per kind, location and rule, with the count.

    Not one per mark: how many marks a tool's output carries is the tool's
    choice, and must not be how many lines it writes into the consumer's logs.
    """
    counts: dict[tuple[str, str, str], int] = {}
    for drop in dropped:
        key = (drop.kind, drop.location, drop.rule)
        counts[key] = counts.get(key, 0) + 1
    for (kind, location, rule), count in counts.items():
        if kind == "tool_output":
            logger.warning(
                "Prism cache marks in tool output stripped: location=%s count=%d", location, count
            )
        else:
            logger.warning(
                "Prism cache marks dropped: kind=%s location=%s rule=%s count=%d",
                kind,
                location,
                rule,
                count,
            )
