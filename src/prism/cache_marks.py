"""Cache marks in tool output are data, on every provider (G-391.2).

A ``cache_control`` anywhere in what a tool returned cannot place a
breakpoint, spend the caller's budget or get a conversation refused. Some
providers send a tool's result as text and some as it was returned (Chat
Completions, Mistral, and every gateway speaking their format, which may pass a
mark on to a model that honours it), so the marks are taken out where every
provider reads a request's messages, for all of them: a provider added later
reads the same messages.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import re
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DroppedBreakpoint",
    "StrippedToolOutputMark",
    "log_dropped_cache_marks",
    "log_tool_output_marks",
    "tool_output_line",
    "without_cache_marks",
    "without_tool_output_marks",
]

logger = logging.getLogger("prism")


@dataclass(frozen=True)
class DroppedBreakpoint:
    """A breakpoint that was not sent, and why."""

    #: ``derived`` or ``automatic``. An explicit mark is never dropped.
    kind: str
    #: Where the provider's request held it: ``tools.2``, ``system.0``,
    #: ``messages.5.content.1`` or ``cache_control``.
    location: str
    #: ``last_block_ttl``, ``ttl_order`` or ``breakpoint_limit``.
    rule: str


@dataclass(frozen=True)
class StrippedToolOutputMark:
    """A mark that arrived inside what a tool returned, stripped before the wire.

    One per mark, however deep it was, naming the tool result it came out of,
    as particle-academy/prism names it.
    """

    #: ``tool_result``, or a replayed Anthropic block's type
    #: (``web_search_tool_result``, ``mcp_tool_result``, ...).
    type: str
    #: The tool call id (a replayed block's ``tool_use_id``).
    id: str
    kind: str = "tool_output"
    rule: str = "tool_output"


# Spelled as code points: the characters themselves end a line, or read as a
# mistake. A lone surrogate stands where PHP holds an invalid UTF-8 byte, which
# its json_encode (JSON_INVALID_UTF8_SUBSTITUTE) writes as U+FFFD; so do these.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_REPLACEMENT = chr(0xFFFD)
_LINE_SEPARATOR = chr(0x2028)
_PARAGRAPH_SEPARATOR = chr(0x2029)


def _json_string(value: str) -> str:
    """``value`` as PHP's json_encode writes it with JSON_UNESCAPED_SLASHES |
    JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE: slashes and Unicode as
    they are, control characters escaped, U+2028 and U+2029 escaped, and an
    invalid unit (a lone surrogate) as U+FFFD. Nothing a model or a tool chose
    can break the line it is written into.
    """
    # A str holds no surrogate pair, so every surrogate in one is lone.
    encoded = json.dumps(_LONE_SURROGATE.sub(_REPLACEMENT, str(value)), ensure_ascii=False)
    return encoded.replace(_LINE_SEPARATOR, "\\u2028").replace(_PARAGRAPH_SEPARATOR, "\\u2029")


def tool_output_line(count: int, kind: str, tool_id: str) -> str:
    """The line written for a tool result's stripped marks.

    Byte for byte the line of particle-academy/prism (ToolOutputMarks::report()).
    """
    return (
        f"Prism: dropped {count} tool_output cache breakpoint(s) from "
        f"{_json_string(kind)} {_json_string(tool_id)} "
        "(tool output is data and never places a breakpoint)."
    )


def log_tool_output_marks(count: int, kind: str, tool_id: str) -> None:
    """One warning on the ``prism`` logger for a tool result's marks; none for none.

    One line per tool result, not one per mark: how many marks a tool's output
    carries is the tool's choice, and must not be how many lines it writes.
    """
    if count:
        logger.warning("%s", tool_output_line(count, kind, tool_id))


def _is_cache_control(key: Any) -> bool:
    # Compared as the str JSON writes, whatever a subclass says about itself.
    return isinstance(key, str) and str.__eq__(key, "cache_control") is True


def without_cache_marks(value: Any, removed: list[int]) -> Any:
    """A plain copy of ``value``, as JSON would send it, without any ``cache_control`` key.

    ``removed[0]`` grows by one for each key removed (a null one too, as
    particle-academy/prism counts it).

    ONE pass, and it always copies: every value is read exactly once, here, and
    the copy is what is sent. A check that read the output and an encode that
    read it again could be told two different things; a mapping or list is read
    through ``dict.items`` and ``list.__iter__``, as the JSON encoder reads it,
    never through methods a subclass overrides, and copied as a plain dict or
    list. The original is never written to. Iterative: output nested deep must
    not exhaust the stack.
    """
    root: list[Any] = [None]
    stack: list[tuple[Any, Any, Any]] = [(value, root, 0)]
    while stack:
        current, parent, slot = stack.pop()
        if isinstance(current, dict):
            copied: dict[Any, Any] = {}
            parent[slot] = copied
            children: list[tuple[Any, Any, Any]] = []
            for key, item in dict.items(current):
                if _is_cache_control(key):
                    removed[0] += 1
                    continue
                copied[key] = None
                children.append((item, copied, key))
            stack.extend(reversed(children))
        elif isinstance(current, (list, tuple)):
            items = list(
                list.__iter__(current) if isinstance(current, list) else tuple.__iter__(current)
            )
            copies: list[Any] = [None] * len(items)
            parent[slot] = copies
            stack.extend(reversed([(item, copies, i) for i, item in enumerate(items)]))
        else:
            parent[slot] = current
    return root[0]


class _ReportedOnce:
    """Tool results already reported, by identity, held weakly.

    A tool result is a mutable dataclass, so it is neither hashable nor
    comparable by identity in a WeakSet; ids are, while the object lives.
    """

    def __init__(self) -> None:
        self._seen: dict[int, weakref.ref[Any]] = {}

    def first(self, item: Any) -> bool:
        """Whether ``item`` is seen here for the first time (and remember it)."""
        key = id(item)
        held = self._seen.get(key)
        if held is not None and held() is item:
            return False
        try:
            self._seen[key] = weakref.ref(item, functools.partial(self._forget, key))
        except TypeError:
            # Not weakly referenceable: reported each time rather than never.
            pass
        return True

    def _forget(self, key: int, ref: weakref.ref[Any]) -> None:
        if self._seen.get(key) is ref:
            del self._seen[key]


_reported = _ReportedOnce()


def _field_values(item: Any, cls: type) -> dict[str, Any]:
    """``item``'s init fields as ``cls`` declares them, each read once."""
    return {each.name: getattr(item, each.name) for each in dataclasses.fields(cls) if each.init}


def without_tool_output_marks(
    messages: Sequence[Any], *, report: bool = False
) -> tuple[list[Any], list[StrippedToolOutputMark]]:
    """The messages with every ``cache_control`` taken out of each tool result, and what went.

    Every tool result message is rebuilt as a plain ``ToolResultMessage`` of
    plain ``ToolResult`` objects holding plain copies (``without_cache_marks``):
    each field, list and output is read once, and a provider maps only what
    was read, so a subclass cannot answer differently later. Its provider
    options and hint (the caller's own ``cacheType`` among them) carry over. A
    string output is text, and goes as it is.

    With ``report``, each tool result's marks are logged once (see
    ``log_tool_output_marks``), however often a conversation holding it is read.
    """
    # Imported here: the value objects import nothing from this module, and
    # the request imports this one.
    from prism.value_objects.messages import ToolResultMessage
    from prism.value_objects.tool_result import ToolResult

    dropped: list[StrippedToolOutputMark] = []
    result: list[Any] = []
    for message in messages:
        if not isinstance(message, ToolResultMessage):
            result.append(message)
            continue
        fields = _field_values(message, ToolResultMessage)
        tool_results: list[Any] = []
        for tool_result in list(fields["tool_results"]):
            values = _field_values(tool_result, ToolResult)
            removed = [0]
            values["result"] = without_cache_marks(values["result"], removed)
            tool_results.append(ToolResult(**values))
            if not removed[0]:
                continue
            tool_id = str(values["tool_call_id"])
            dropped.extend(
                StrippedToolOutputMark("tool_result", tool_id) for _ in range(removed[0])
            )
            if report and _reported.first(tool_result):
                log_tool_output_marks(removed[0], "tool_result", tool_id)
        fields["tool_results"] = tool_results
        result.append(ToolResultMessage(**fields))
    return result, dropped


def log_dropped_cache_marks(
    dropped: Sequence[DroppedBreakpoint | StrippedToolOutputMark],
) -> None:
    """Warnings on the ``prism`` logger for what a request dropped.

    A tool result's marks are one line per tool result, PHP's
    (``tool_output_line``); a breakpoint budget's, one per kind, location and
    rule with the count. Never one per mark.
    """
    tool_output: dict[tuple[str, str], int] = {}
    breakpoints: dict[tuple[str, str, str], int] = {}
    for drop in dropped:
        if isinstance(drop, StrippedToolOutputMark):
            tool_output[(drop.type, drop.id)] = tool_output.get((drop.type, drop.id), 0) + 1
        else:
            key = (drop.kind, drop.location, drop.rule)
            breakpoints[key] = breakpoints.get(key, 0) + 1
    for (kind, tool_id), count in tool_output.items():
        log_tool_output_marks(count, kind, tool_id)
    for (kind, location, rule), count in breakpoints.items():
        logger.warning(
            "Prism cache marks dropped: kind=%s location=%s rule=%s count=%d",
            kind,
            location,
            rule,
            count,
        )
