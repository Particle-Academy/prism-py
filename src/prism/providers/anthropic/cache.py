"""Anthropic prompt-cache breakpoints: where they go, and how many may.

Anthropic takes at most four ``cache_control`` breakpoints in one request, and
the top-level automatic one takes a slot. A breakpoint with a longer lifetime
must come before every shorter one, in render order (tools, then system, then
messages, then the automatic one). An explicit breakpoint on the last block
whose lifetime differs from the automatic one is refused. Each is a 400.

So the built body is settled here, once every route to a mark has run, by the
reference's algorithm (G-391.2 core shapes, section 6), and a request that
would be refused is never sent:

- A mark DERIVED from a cache hint, and the AUTOMATIC one the caller asked for
  with the request option, may be dropped. Each drop is logged as a warning
  naming the kind, the location and the rule, and returned.
- Every other mark is EXPLICIT and never dropped. When explicit marks alone
  break a rule, the request is refused before anything is sent.

One stricter rule than the reference: a mark at a block position whose shape
Anthropic would refuse (not ``{"type": "ephemeral"}`` with an optional ``ttl``
of ``5m`` or ``1h``) is refused here with ``invalid_cache_control``; the
reference sends it and lets the provider answer 400.
"""

from __future__ import annotations

import logging
import re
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
    "PlacedMark",
    "cache_control_from",
    "hint_ttl",
    "settle_breakpoints",
    "ttl_to_seconds",
    "with_cache_control",
]

logger = logging.getLogger("prism")

#: Anthropic's limit, counting the top-level automatic breakpoint.
MAX_BREAKPOINTS = 4

#: Block types that never carry ``cache_control``. The reference's list.
UNCACHEABLE_TYPES = frozenset({"thinking", "redacted_thinking", "fallback", "connector_text"})

Kind = Literal["explicit", "derived", "automatic"]


class DerivedMark(dict[str, Any]):
    """A ``cache_control`` value derived from a cache hint.

    A dict subclass so its kind travels with it through mapping. Replaced by a
    plain dict before the body leaves :func:`settle_breakpoints`, so the tag
    never reaches the wire.
    """


class PlacedMark(dict[str, Any]):
    """An explicit ``cache_control`` value the cache API placed on a message.

    Tagged so that a tool-result block's own mark is known to be the caller's
    rather than tool output's. Replaced by a plain dict before the body leaves
    :func:`settle_breakpoints`, so the tag never reaches the wire.
    """


@dataclass(frozen=True)
class DroppedBreakpoint:
    """A breakpoint that was not sent, and why."""

    #: ``derived`` or ``automatic``, or ``tool_output`` for a mark that arrived
    #: inside what a tool returned. An explicit mark is never dropped.
    kind: str
    #: Where it was: ``tools.2``, ``system.0``, ``messages.5.content.1`` or ``cache_control``.
    location: str
    #: ``last_block_ttl``, ``ttl_order``, ``breakpoint_limit`` or ``tool_output``.
    rule: str


def cache_control_from(holder: Any) -> dict[str, Any] | None:
    """The explicit mark a message or tool asks for with ``cacheType``/``cacheTtl``.

    The reference's spelling: a falsy ``cacheType`` asks for nothing, and a
    falsy ``cacheTtl`` leaves the lifetime to the provider's default. The TTL is
    passed through unchanged, as the caller wrote it.
    """
    cache_type = holder.provider_option("cacheType")
    if not cache_type:
        return None
    value = cache_type.value if isinstance(cache_type, Enum) else cache_type
    ttl = holder.provider_option("cacheTtl")
    return {"type": value, "ttl": ttl} if ttl else {"type": value}


def ttl_to_seconds(ttl: str, default: int = 3600) -> int:
    """The reference's ``CacheHints::ttlToSeconds`` grammar: ``300``, ``5m``, ``1h``, ``1d``.

    Anything else is ``default``. Never below 60 seconds.
    """
    # ASCII only, as PCRE without /u reads it: Python's \d would take any
    # Unicode digit, so an Arabic-Indic "1h" would mean an hour here and the default there.
    match = re.fullmatch(r"([0-9]+)[ \t\n\r\f\v]*([smhdSMHD])?", ttl.strip(" \t\n\r\0\x0b"))
    if match is None:
        return default
    unit = (match.group(2) or "s").lower()
    return max(60, int(match.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit])


def hint_ttl(ttl: str | None) -> str | None:
    """A cache hint's lifetime as Anthropic spells it: none (5m) up to 300s, else ``1h``."""
    if ttl is None:
        return None
    return "1h" if ttl_to_seconds(ttl) > 300 else None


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


#: Where a value sits: its parent's place and its own key. A location string
#: is built from it only when one is reported, so walking deep content stays
#: linear in its size rather than paying for a path at every level.
_Place = tuple[Any, str]


def _location(place: _Place) -> str:
    keys: list[str] = []
    at: _Place | None = place
    while at is not None:
        keys.append(at[1])
        at = at[0]
    return ".".join(reversed(keys))


@dataclass(eq=False)
class _Mark:
    holder: dict[str, Any]
    kind: Kind
    #: ``short`` (no ttl, or 5m), ``long`` (1h), or ``None``: not judged.
    rank: str | None
    place: _Place

    @property
    def location(self) -> str:
        return _location(self.place)


def _rank(mark: Any) -> str | None:
    ttl = mark.get("ttl") if isinstance(mark, Mapping) else None
    if ttl is None or ttl == "5m":
        return "short"
    return "long" if ttl == "1h" else None


def _check_shape(mark: Any, location: str) -> None:
    if (
        not isinstance(mark, Mapping)
        or mark.get("type") != "ephemeral"
        or not set(mark) <= {"type", "ttl"}
        or ("ttl" in mark and mark["ttl"] not in ("5m", "1h"))
    ):
        raise PrismError(
            ErrorCode.INVALID_CACHE_CONTROL,
            f"The cache_control at {location} is not one Anthropic accepts: it takes "
            'type "ephemeral" and an optional ttl of "5m" or "1h", nothing else.',
        )


#: Keys whose values are DATA, never request structure: a tool's arguments and a
#: tool's parameter schema. A ``cache_control`` key in either is a value the
#: model or the caller chose, not a breakpoint, and counting it would let a
#: model's tool arguments push every later replay of the conversation over the
#: limit of four. The one place this port does not follow "any depth".
_DATA_KEYS = frozenset({"input", "input_schema"})


def _walk(value: Any, section: str) -> Iterator[tuple[dict[str, Any], _Place]]:
    """Every dict holding a ``cache_control`` key, in document order, with its place.

    Iterative, so deeply nested stored content cannot exhaust the stack here,
    and linear: a place is a link to its parent, never a path built per level.
    """
    # (True, holder, place) yields a holder; (False, value, place) visits a value.
    stack: list[tuple[bool, Any, _Place]] = [(False, value, (None, section))]
    while stack:
        emit, current, place = stack.pop()
        if emit:
            yield current, place
            continue
        children: list[tuple[bool, Any, _Place]] = []
        if isinstance(current, dict):
            for key, item in current.items():
                if key == "cache_control":
                    children.append((True, current, place))
                elif key not in _DATA_KEYS:
                    children.append((False, item, (place, str(key))))
        elif isinstance(current, list):
            children = [(False, item, (place, str(index))) for index, item in enumerate(current)]
        stack.extend(reversed(children))


def _is_tool_result(block: Any) -> bool:
    """A client tool's (``tool_result``) or a server or MCP tool's (``*_tool_result``) block."""
    kind = block.get("type") if isinstance(block, dict) else None
    return isinstance(kind, str) and (kind == "tool_result" or kind.endswith("_tool_result"))


def _strip_tool_output(body: Mapping[str, Any]) -> list[DroppedBreakpoint]:
    """Tool output is DATA (G-391.2).

    Every ``cache_control`` inside a tool-result block of the messages is
    removed before the wire and reported as ``tool_output``: never counted and
    never a refusal, so what a tool returned cannot spend the caller's
    breakpoints or get a conversation refused. The block's OWN mark is kept
    only when the cache API placed it (a :class:`PlacedMark` or
    :class:`DerivedMark`); one that arrived with stored content is stripped.

    The block is replaced in its message's content by a deep copy: the dicts
    inside a replayed block are the caller's (the replay copy is shallow), and
    are never written to.
    """
    stripped: list[DroppedBreakpoint] = []

    def holds_mark(value: Any) -> bool:
        # Iterative, as _walk: deeply nested stored content must not exhaust the stack.
        stack = [value]
        while stack:
            current = stack.pop()
            if isinstance(current, dict):
                if current.get("cache_control") is not None:
                    return True
                stack.extend(current.values())
            elif isinstance(current, list):
                stack.extend(current)
        return False

    def clean(value: Any, where: str) -> Any:
        # An iterative deep copy without any cache_control key, in document
        # order. Each mark is reported at the tool-result block, `where`: a
        # path built per level would make deep output cost quadratic time.
        root: list[Any] = [None]
        stack: list[tuple[Any, Any, Any]] = [(value, root, 0)]
        while stack:
            current, parent, slot = stack.pop()
            if isinstance(current, dict):
                copy: dict[str, Any] = {}
                parent[slot] = copy
                children: list[tuple[Any, Any, Any]] = []
                for key, item in current.items():
                    if key == "cache_control":
                        if item is not None:
                            stripped.append(DroppedBreakpoint("tool_output", where, "tool_output"))
                        continue
                    copy[key] = None
                    children.append((item, copy, key))
                stack.extend(reversed(children))
            elif isinstance(current, list):
                items: list[Any] = [None] * len(current)
                parent[slot] = items
                stack.extend(reversed([(item, items, i) for i, item in enumerate(current)]))
            else:
                parent[slot] = current
        return root[0]

    for m, message in enumerate(body.get("messages") or []):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for b, block in enumerate(content):
            if not _is_tool_result(block):
                continue
            where = f"messages.{m}.content.{b}"
            own = block.get("cache_control")
            placed = isinstance(own, (PlacedMark, DerivedMark))
            strip_own = "cache_control" in block and not placed
            if not strip_own and not any(
                holds_mark(item) for key, item in block.items() if key != "cache_control"
            ):
                continue
            copy: dict[str, Any] = {}
            for key, item in block.items():
                if key == "cache_control":
                    if placed:
                        copy[key] = item
                    elif item is not None:
                        stripped.append(DroppedBreakpoint("tool_output", where, "tool_output"))
                    continue
                copy[key] = clean(item, where)
            content[b] = copy

    # One warning per tool-result block, with its count, not one per mark: how
    # many marks a tool's output carries is the tool's choice, and must not be
    # how many lines it writes into the consumer's logs.
    counts: dict[str, int] = {}
    for drop in stripped:
        counts[drop.location] = counts.get(drop.location, 0) + 1
    for location, count in counts.items():
        logger.warning(
            "Anthropic cache marks in tool output stripped: location=%s count=%d", location, count
        )
    return stripped


def _block_positions(body: Mapping[str, Any]) -> set[int]:
    """The ids of the dicts this request built at a breakpoint position."""
    found: set[int] = set()
    for tool in body.get("tools") or []:
        found.add(id(tool))
    system = body.get("system")
    for block in system if isinstance(system, list) else []:
        found.add(id(block))
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        # Each block is this request's own copy. The dicts INSIDE a replayed
        # block are not (the copy is shallow), so they are counted but neither
        # shape-checked nor modified.
        for block in content if isinstance(content, list) else []:
            found.add(id(block))
    return found


def _last_cacheable_block(body: Mapping[str, Any]) -> dict[str, Any] | None:
    """The block of ``messages`` the automatic breakpoint lands on."""
    for message in reversed(body.get("messages") or []):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in reversed(content):
            if isinstance(block, dict) and block.get("type") not in UNCACHEABLE_TYPES:
                return block
    return None


def settle_breakpoints(body: dict[str, Any]) -> list[DroppedBreakpoint]:
    """Bring the body's breakpoints within Anthropic's rules, IN PLACE.

    Returns what was dropped, in the order it was dropped.

    :raises PrismError: ``invalid_cache_control`` for a mark Anthropic would
        refuse; ``cache_breakpoint_conflict`` when explicit marks alone break the
        lifetime order or the limit of four.
    """
    stripped = _strip_tool_output(body)
    positions = _block_positions(body)
    marks: list[_Mark] = []

    for section in ("tools", "system", "messages"):
        for holder, place in _walk(body.get(section), section):
            mark = holder["cache_control"]
            if mark is None:
                # A null mark is no mark. At a block position the dict is this
                # request's own copy and the key is removed, so it never reaches
                # the wire as null; deeper, the dict may be the caller's stored
                # content, which is not modified.
                if id(holder) in positions:
                    del holder["cache_control"]
                continue
            if id(holder) in positions:
                _check_shape(mark, _location(place))
            kind: Kind = "derived" if isinstance(mark, DerivedMark) else "explicit"
            marks.append(_Mark(holder, kind, _rank(mark), place))

    if body.get("cache_control") is not None:
        _check_shape(body["cache_control"], "cache_control")
        marks.append(
            _Mark(body, "automatic", _rank(body["cache_control"]), (None, "cache_control"))
        )
    else:
        body.pop("cache_control", None)

    dropped: list[DroppedBreakpoint] = list(stripped)

    def drop(mark: _Mark, rule: str) -> None:
        del mark.holder["cache_control"]
        marks.remove(mark)
        dropped.append(DroppedBreakpoint(mark.kind, mark.location, rule))
        logger.warning(
            "Anthropic cache breakpoint dropped: kind=%s location=%s rule=%s",
            mark.kind,
            mark.location,
            rule,
        )

    while _apply_one_rule(body, marks, drop):
        pass

    for mark in marks:
        if isinstance(mark.holder["cache_control"], (DerivedMark, PlacedMark)):
            mark.holder["cache_control"] = dict(mark.holder["cache_control"])

    return dropped


def _droppable(mark: _Mark) -> bool:
    return mark.kind != "explicit"


def _apply_one_rule(body: Mapping[str, Any], marks: list[_Mark], drop: Any) -> bool:
    """Apply the first rule that fires, once. ``False`` when none does."""
    automatic = next((mark for mark in marks if mark.kind == "automatic"), None)

    # 1. Last-block conflict: the automatic mark gives way.
    if automatic is not None:
        last = _last_cacheable_block(body)
        on_last = next((mark for mark in marks if mark.holder is last), None)
        if on_last is not None and on_last.rank != automatic.rank:
            drop(automatic, "last_block_ttl")
            return True

    # 2. Lifetime order: the first short-then-long pair, automatic counted last.
    ordered = [mark for mark in marks if mark is not automatic]
    if automatic is not None:
        ordered.append(automatic)
    for i, earlier in enumerate(ordered):
        if earlier.rank != "short":
            continue
        later = next((mark for mark in ordered[i + 1 :] if mark.rank == "long"), None)
        if later is None:
            break
        if _droppable(later):
            drop(later, "ttl_order")
        elif _droppable(earlier):
            drop(earlier, "ttl_order")
        else:
            raise PrismError(
                ErrorCode.CACHE_BREAKPOINT_CONFLICT,
                f"A 1h cache_control at {later.location} follows a 5m one at "
                f"{earlier.location}. Anthropic requires longer lifetimes first.",
            )
        return True

    # 3. More than four: automatic first, then the LAST derived mark.
    if len(marks) > MAX_BREAKPOINTS:
        if automatic is not None:
            drop(automatic, "breakpoint_limit")
            return True
        derived = [mark for mark in marks if mark.kind == "derived"]
        if derived:
            drop(derived[-1], "breakpoint_limit")
            return True
        raise PrismError(
            ErrorCode.CACHE_BREAKPOINT_CONFLICT,
            f"The request places {len(marks)} cache_control breakpoints; Anthropic accepts "
            f"at most {MAX_BREAKPOINTS}, counting the top-level automatic one.",
        )

    return False
