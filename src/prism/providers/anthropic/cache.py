"""Anthropic prompt-cache breakpoints: where they go, and how many may.

Anthropic takes at most four ``cache_control`` breakpoints in one request, and
the top-level automatic one takes a slot. A breakpoint with a longer lifetime
must come before every shorter one, in render order (tools, then system, then
messages, then the automatic one). An explicit breakpoint on the last block
whose lifetime differs from the automatic one is refused. Each is a 400.

So the built body is settled here, once every route to a mark has run, by the
reference's algorithm, and a request that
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

from prism.cache_marks import (
    DroppedBreakpoint,
    StrippedToolOutputMark,
    log_tool_output_marks,
    without_cache_marks,
)
from prism.errors import ErrorCode, PrismError

__all__ = [
    "MAX_BREAKPOINTS",
    "UNCACHEABLE_TYPES",
    "DerivedMark",
    "DroppedBreakpoint",
    "PlacedMark",
    "StrippedToolOutputMark",
    "answers_a_call",
    "cache_control_from",
    "hint_ttl",
    "is_tool_result_block",
    "reported_id",
    "settle_breakpoints",
    "tool_output_without_marks",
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


def _is_tool_call_type(kind: Any) -> bool:
    return isinstance(kind, str) and (kind == "tool_use" or kind.endswith("_use"))


def is_tool_result_block(block: Any) -> bool:
    """Whether ``block`` holds tool output, known by its position rather than its type's name.

    A block holding a top-level ``tool_use_id`` (it answers a call, whatever
    its type), or whose type is ``tool_result`` or ends in ``_tool_result``,
    is a tool result: everything in it is tool output. A tool call (a type
    that is ``tool_use`` or ends in ``_use``) holds tool output too, in every
    key but its ``input``, whose value is sent exactly as stored (see
    tool_output_without_marks()). So a stored block cannot pass a mark
    through by naming its type something new.
    """
    if not isinstance(block, dict):
        return False
    return _is_tool_call_type(dict.get(block, "type")) or answers_a_call(block)


def answers_a_call(block: Any) -> bool:
    """Whether ``block`` answers a call; its own mark is tool output too.

    It holds a top-level ``tool_use_id``, or its type is ``tool_result`` or
    ends in ``_tool_result``.
    """
    if not isinstance(block, dict):
        return False
    if dict.__contains__(block, "tool_use_id"):
        return True
    kind = dict.get(block, "type")
    return isinstance(kind, str) and (kind == "tool_result" or kind.endswith("_tool_result"))


def reported_id(block: dict[str, Any]) -> str:
    """The id a block's marks are reported under: its ``tool_use_id``, else its ``id``."""
    value = dict.get(block, "tool_use_id")
    if value is None:
        value = dict.get(block, "id")
    return _scalar_id(value)


def tool_output_without_marks(
    block: dict[str, Any], removed: list[int], *, keep_root_mark: bool = False
) -> Any:
    """A plain copy of a tool-output block without its marks.

    A tool call's ``input`` is kept exactly as stored.
    """
    keep = "input" if _is_tool_call_type(dict.get(block, "type")) else None
    return without_cache_marks(block, removed, keep_root_mark=keep_root_mark, keep_root_key=keep)


def _strip_tool_output(body: Mapping[str, Any]) -> list[StrippedToolOutputMark]:
    """Tool output is DATA.

    Every ``cache_control`` inside a tool-result block of the messages is
    removed before the wire and reported as ``tool_output``: never counted and
    never a refusal, so what a tool returned cannot spend the caller's
    breakpoints or get a conversation refused. The block's OWN mark is kept
    only when the cache API placed it (a :class:`PlacedMark` or
    :class:`DerivedMark`); one that arrived with stored content is stripped.

    Every tool-result block is replaced in its message's content by a plain
    copy, read once (``without_cache_marks``), so what is checked is what is
    sent, and the dicts inside a replayed block, which are the caller's (the
    replay copy is shallow), are never written to. Each block's marks are one
    warning, particle-academy/prism's line, naming its type and ``tool_use_id``.
    """
    stripped: list[StrippedToolOutputMark] = []
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for b, block in enumerate(content):
            if not is_tool_result_block(block):
                continue
            removed = [0]
            own = isinstance(dict.get(block, "cache_control"), (PlacedMark, DerivedMark))
            # The whole block in one walk, as PHP strips it: its values are
            # counted against one limit, and a value it shares between keys is
            # copied once.
            copy: dict[str, Any] = tool_output_without_marks(block, removed, keep_root_mark=own)
            content[b] = copy
            kind = str(copy.get("type"))
            tool_id = reported_id(copy)
            stripped.extend(StrippedToolOutputMark(kind, tool_id) for _ in range(removed[0]))
            log_tool_output_marks(removed[0], kind, tool_id)
    return stripped


def _scalar_id(value: Any) -> str:
    """A block's ``tool_use_id`` as PHP's ``(string)`` writes a scalar one; else empty."""
    if isinstance(value, bool):
        return "1" if value else ""
    if isinstance(value, (str, int, float)):
        return str(value)
    return ""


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


def settle_breakpoints(body: dict[str, Any]) -> list[DroppedBreakpoint | StrippedToolOutputMark]:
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

    dropped: list[DroppedBreakpoint | StrippedToolOutputMark] = list(stripped)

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
