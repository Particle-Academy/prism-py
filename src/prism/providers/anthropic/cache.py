"""Anthropic prompt-cache breakpoints: where they go, and how many may.

Anthropic takes at most four ``cache_control`` breakpoints in one request, and
the top-level automatic one takes a slot. A breakpoint with a longer lifetime
must come before every shorter one, in render order (tools, then system, then
messages). An explicit breakpoint on the last block whose lifetime differs from
the automatic one is refused. Each of these is a 400 from the provider.

So the built body is checked here, after every route to a mark has run, and a
request that would be refused is never sent:

- A mark this package DERIVED from a cache hint, and the AUTOMATIC one a caller
  asked for with the request option, are given up first, in that order, each
  reported in what :func:`settle_breakpoints` returns.
- A mark the caller PLACED (``cacheType`` on a message or tool,
  ``tool_result_cache_type``, or one carried in replayed content) is never moved
  or removed. When those alone break a rule, the request is refused with
  :class:`~prism.errors.PrismError` before anything is sent.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from prism.errors import ErrorCode, PrismError

__all__ = [
    "MAX_BREAKPOINTS",
    "UNCACHEABLE_TYPES",
    "DerivedMark",
    "DroppedBreakpoint",
    "cache_control_from",
    "settle_breakpoints",
    "with_cache_control",
]

#: Anthropic's limit, counting the top-level automatic breakpoint.
MAX_BREAKPOINTS = 4

#: Block types that never carry ``cache_control``. The reference's list.
UNCACHEABLE_TYPES = frozenset({"thinking", "redacted_thinking", "fallback", "connector_text"})

_TTLS = ("5m", "1h")
_DEFAULT_TTL = "5m"

Origin = Literal["explicit", "derived", "automatic"]

#: The order droppable marks are given up in. Explicit marks are never dropped.
_DROP_ORDER: dict[Origin, int] = {"derived": 0, "automatic": 1}


class DerivedMark(dict[str, Any]):
    """A ``cache_control`` value this package derived from a cache hint.

    A dict subclass so its origin travels with it through mapping. It is
    replaced by a plain dict before the body leaves :func:`settle_breakpoints`.
    """


@dataclass(frozen=True)
class DroppedBreakpoint:
    """A breakpoint that was not sent, and why."""

    #: ``derived`` or ``automatic``. An explicit mark is never dropped.
    origin: str
    #: ``over_budget``, ``ttl_order`` or ``last_block_ttl``.
    reason: str
    #: Where it would have gone, e.g. ``messages[3].content[0]`` or ``cache_control``.
    location: str


def cache_control_from(holder: Any) -> dict[str, Any] | None:
    """The explicit mark a message or tool asks for with ``cacheType``/``cacheTtl``.

    The reference's spelling: a falsy ``cacheType`` asks for nothing, and a
    falsy ``cacheTtl`` leaves the lifetime to the provider's default.
    """
    cache_type = holder.provider_option("cacheType")
    if not cache_type:
        return None
    value = cache_type.value if isinstance(cache_type, Enum) else cache_type
    ttl = holder.provider_option("cacheTtl")
    return {"type": value, "ttl": ttl} if ttl else {"type": value}


def with_cache_control(
    blocks: Sequence[Mapping[str, Any]], mark: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """The blocks, with ``mark`` on the last one that can carry it.

    One breakpoint per message, on its final block that can carry one (thinking
    blocks cannot), never on every part. The caller's blocks are not modified.
    """
    copied = [dict(block) for block in blocks]
    if mark is None:
        return copied
    for index in range(len(copied) - 1, -1, -1):
        if copied[index].get("type") not in UNCACHEABLE_TYPES:
            copied[index]["cache_control"] = mark
            break
    return copied


@dataclass
class _Mark:
    holder: dict[str, Any]
    origin: Origin
    ttl: str
    location: str


def _origin(mark: Any) -> Origin:
    return "derived" if isinstance(mark, DerivedMark) else "explicit"


def _check(mark: Any, location: str) -> str:
    """The mark's lifetime, after checking Anthropic would accept its shape."""
    if (
        not isinstance(mark, Mapping)
        or mark.get("type") != "ephemeral"
        or not set(mark) <= {"type", "ttl"}
        or ("ttl" in mark and mark["ttl"] not in _TTLS)
    ):
        raise PrismError(
            ErrorCode.INVALID_CACHE_CONTROL,
            f"The cache_control at {location} is not one Anthropic accepts: it takes "
            'type "ephemeral" and an optional ttl of "5m" or "1h", nothing else.',
        )
    ttl = mark.get("ttl", _DEFAULT_TTL)
    return ttl if isinstance(ttl, str) else _DEFAULT_TTL


def _blocks(content: Any, path: str) -> Iterator[tuple[dict[str, Any], str]]:
    if not isinstance(content, list):
        return
    for index, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        location = f"{path}[{index}]"
        # A tool result's own blocks render inside it, so before its own mark.
        if block.get("type") == "tool_result":
            yield from _blocks(block.get("content"), f"{location}.content")
        yield block, location


def _positions(body: Mapping[str, Any]) -> Iterator[tuple[dict[str, Any], str]]:
    """Every place a breakpoint can sit, in Anthropic's render order."""
    for index, tool in enumerate(body.get("tools") or []):
        if isinstance(tool, dict):
            yield tool, f"tools[{index}]"
    yield from _blocks(body.get("system"), "system")
    for index, message in enumerate(body.get("messages") or []):
        if isinstance(message, dict):
            yield from _blocks(message.get("content"), f"messages[{index}].content")


def _last_block(body: Mapping[str, Any]) -> dict[str, Any] | None:
    """The block the automatic breakpoint lands on: the last one that can carry one."""
    eligible = [
        block
        for block, _ in _positions(body)
        if "type" not in block or block.get("type") not in UNCACHEABLE_TYPES
    ]
    return eligible[-1] if eligible else None


def settle_breakpoints(body: dict[str, Any]) -> list[DroppedBreakpoint]:
    """Bring the body's breakpoints within Anthropic's rules, IN PLACE.

    Returns the breakpoints that were dropped. Every derived mark left in the
    body is replaced by a plain dict, so what is sent is plain JSON.

    :raises PrismError: ``invalid_cache_control`` for a mark Anthropic would
        refuse; ``cache_breakpoint_conflict`` when the caller's own marks break
        the limit of four, the lifetime order, or the last-block rule, since
        those are never moved.
    """
    marks: list[_Mark] = []
    for holder, location in _positions(body):
        if "cache_control" in holder:
            mark = holder["cache_control"]
            if mark is None:
                # A None mark is no mark; it must not reach the wire as null.
                del holder["cache_control"]
                continue
            marks.append(_Mark(holder, _origin(mark), _check(mark, location), location))

    if body.get("cache_control") is not None:
        automatic = body["cache_control"]
        marks.append(_Mark(body, "automatic", _check(automatic, "cache_control"), "cache_control"))
    elif "cache_control" in body:
        del body["cache_control"]

    dropped: list[DroppedBreakpoint] = []

    def drop(mark: _Mark, reason: str) -> None:
        del mark.holder["cache_control"]
        marks.remove(mark)
        dropped.append(DroppedBreakpoint(mark.origin, reason, mark.location))

    _settle_last_block(body, marks, drop)
    _settle_ttl_order(marks, drop)
    _settle_budget(marks, drop)

    for mark in marks:
        if isinstance(mark.holder["cache_control"], DerivedMark):
            mark.holder["cache_control"] = dict(mark.holder["cache_control"])

    return dropped


def _conflict(message: str) -> PrismError:
    return PrismError(ErrorCode.CACHE_BREAKPOINT_CONFLICT, message)


def _settle_last_block(body: Mapping[str, Any], marks: list[_Mark], drop: Any) -> None:
    """An explicit mark on the last block must share the automatic mark's lifetime."""
    automatic = next((mark for mark in marks if mark.origin == "automatic"), None)
    last = _last_block(body)
    if automatic is None or last is None:
        return
    on_last = next((mark for mark in marks if mark.holder is last), None)
    if on_last is None or on_last.ttl == automatic.ttl:
        return
    # Whichever of the two is droppable first goes; an explicit mark never does.
    candidates = [mark for mark in (on_last, automatic) if mark.origin != "explicit"]
    drop(min(candidates, key=lambda mark: _DROP_ORDER[mark.origin]), "last_block_ttl")


def _settle_ttl_order(marks: list[_Mark], drop: Any) -> None:
    """No 1h breakpoint may follow a 5m one. Automatic renders last."""
    while True:
        ordered = [mark for mark in marks if mark.origin != "automatic"] + [
            mark for mark in marks if mark.origin == "automatic"
        ]
        first_short = next((i for i, mark in enumerate(ordered) if mark.ttl != "1h"), None)
        if first_short is None:
            return
        late_long = [mark for mark in ordered[first_short + 1 :] if mark.ttl == "1h"]
        if not late_long:
            return
        involved = [ordered[first_short], *late_long]
        droppable = [mark for mark in involved if mark.origin != "explicit"]
        if not droppable:
            raise _conflict(
                f"A 1h cache_control at {late_long[0].location} follows a 5m one at "
                f"{ordered[first_short].location}. Anthropic requires longer lifetimes "
                "first; reorder the marks or give them one lifetime."
            )
        # Highest drop priority first; among equals the later mark, so the
        # earlier prefix keeps its read point.
        drop(
            min(
                reversed(droppable),
                key=lambda mark: _DROP_ORDER[mark.origin],
            ),
            "ttl_order",
        )


def _settle_budget(marks: list[_Mark], drop: Any) -> None:
    while len(marks) > MAX_BREAKPOINTS:
        droppable = [mark for mark in marks if mark.origin != "explicit"]
        if not droppable:
            raise _conflict(
                f"The request places {len(marks)} cache_control breakpoints; Anthropic "
                f"accepts at most {MAX_BREAKPOINTS}, counting the top-level automatic one."
            )
        # Derived before automatic; among derived marks the LATEST goes first,
        # so the longest-lived prefixes keep theirs.
        drop(min(reversed(droppable), key=lambda mark: _DROP_ORDER[mark.origin]), "over_budget")
