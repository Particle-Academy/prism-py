"""Cache marks in tool output are data, on every provider.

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
import logging
import math
import re
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_TOOL_OUTPUT_DEPTH",
    "MAX_TOOL_OUTPUT_VALUES",
    "CacheMarkHook",
    "DroppedBreakpoint",
    "DroppedCacheMark",
    "StrippedToolOutputMark",
    "log_dropped_cache_marks",
    "log_tool_output_marks",
    "report_once",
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
    #: Which request of the call it was dropped from: 0 for the first, then
    #: one more for each later request. Always 0 here: this core makes one
    #: request per call and runs no tools.
    step: int = 0

    def to_dict(self) -> dict[str, Any]:
        """The shared shape: ``{origin, location, reason, step}``."""
        return {
            "origin": self.kind,
            "location": self.location,
            "reason": self.rule,
            "step": self.step,
        }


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
    #: Which request of the call it was stripped from (see
    #: ``DroppedBreakpoint.step``); always 0 here.
    step: int = 0

    def to_dict(self) -> dict[str, Any]:
        """The shared shape: ``{origin, reason, type, id, step}``."""
        return {
            "origin": self.kind,
            "reason": self.rule,
            "type": self.type,
            "id": self.id,
            "step": self.step,
        }


#: A mark a request dropped, and why.
DroppedCacheMark = DroppedBreakpoint | StrippedToolOutputMark

#: Hears what a request dropped, once per request with drops, before it is
#: sent; never with an empty list. One that raises stops the request: nothing
#: is sent, and the caller gets the exception as raised.
CacheMarkHook = Callable[[list[DroppedCacheMark]], None]


# Spelled as code points: the characters themselves end a line, or read as a
# mistake. A lone surrogate stands where PHP holds an invalid UTF-8 byte, which
# its json_encode (JSON_INVALID_UTF8_SUBSTITUTE) writes as U+FFFD; so do these.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_REPLACEMENT = chr(0xFFFD)

#: Codepoints the line writes as a lowercase \uXXXX, because each can move the
#: cursor, reorder what a reader sees, or end a log record: C0, DEL, C1 (with
#: NEL and the 8-bit CSI), the Arabic letter mark, the LRM/RLM marks, the line
#: and paragraph separators, the bidi embeddings and overrides, the bidi
#: isolates and the byte order mark. particle-academy/prism's
#: ToolOutputMarks::LOG_ESCAPED, spelled out the same in every port.
_LOG_ESCAPED: frozenset[int] = frozenset(
    [
        *range(0x0000, 0x001F + 1),
        0x007F,
        *range(0x0080, 0x009F + 1),
        0x061C,
        0x200E,
        0x200F,
        0x2028,
        0x2029,
        *range(0x202A, 0x202E + 1),
        *range(0x2066, 0x2069 + 1),
        0xFEFF,
    ]
)

#: particle-academy/prism's ToolOutputMarks::MAX_DEPTH: 480 nested containers
#: are sent, 481 are refused.
MAX_TOOL_OUTPUT_DEPTH = 480

#: How many values (containers and scalars, a shared one counted once per
#: place it appears) tool output may hold as JSON; more is refused before
#: anything is sent, as particle-academy/prism refuses it
#: (ToolOutputMarks::MAX_NODES). Output small in memory can be huge as JSON
#: when it holds the same value many times over.
MAX_TOOL_OUTPUT_VALUES = 1_000_000


def _json_string(value: str) -> str:
    """``value`` as a JSON string for the log line, as particle-academy/prism's
    ToolOutputMarks::quote() writes it: an invalid unit (a lone surrogate) as
    U+FFFD, ``"`` and the backslash escaped, every ``_LOG_ESCAPED`` codepoint as
    a lowercase \\uXXXX (no short forms: a tab is \\u0009), and everything
    else (slashes, other Unicode) as it is. Nothing a model or a tool chose can
    break, forge or reorder the line it is written into.
    """
    out = ['"']
    # A str holds no surrogate pair, so every surrogate in one is lone.
    for char in _LONE_SURROGATE.sub(_REPLACEMENT, str(value)):
        if char in ('"', "\\"):
            out.append("\\" + char)
        elif ord(char) in _LOG_ESCAPED:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


#: The most characters of a host-supplied value a refusal message shows.
MESSAGE_VALUE_LIMIT = 128


def quoted_for_message(value: Any, limit: int = MESSAGE_VALUE_LIMIT) -> str:
    """At most ``limit`` characters of ``value``, quoted and escaped as the log line escapes them.

    For a refusal that shows a value the host supplied: nothing in it can
    break, forge or reorder the message.
    """
    return _json_string(str(value)[:limit])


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


#: A-Z to a-z and nothing else: the shared rule, no Unicode fold.
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _is_cache_control(key: Any) -> bool:
    """Whether ``key`` is the mark key in any ASCII case (``Cache_Control`` too).

    A decoder that matches keys without regard to case reads any of them as
    the mark, so in tool output each one goes. A-Z alone is lower-cased, as
    the stored-key rule lowers it: a key holding anything else is data.
    Compared as the str JSON writes, whatever a subclass says about itself.
    """
    return (
        isinstance(key, str)
        and str.__len__(key) == len("cache_control")
        and str.translate(key, _ASCII_LOWER) == "cache_control"
    )


def _is_exact_cache_control(key: Any) -> bool:
    return isinstance(key, str) and str.__eq__(key, "cache_control") is True


class _Frame:
    """A container being copied: its entries, read once, and what is known of it so far."""

    __slots__ = (
        "at",
        "counted",
        "depth",
        "entries",
        "height",
        "is_dict",
        "key",
        "marks",
        "out",
        "raw",
    )

    def __init__(self, raw: Any, key: Any, depth: int, counted: int) -> None:
        self.raw = raw
        self.key = key
        self.depth = depth
        #: The output's value count when this container was counted.
        self.counted = counted
        self.at = 0
        #: Containers from this one down its deepest branch, itself included.
        self.height = 1
        #: cache_control keys removed below it, once per place each is sent.
        self.marks = 0
        self.is_dict = isinstance(raw, dict)
        self.entries: list[tuple[Any, Any]]
        self.out: Any
        if self.is_dict:
            self.entries = list(dict.items(raw))
            self.out = {}
        else:
            items = list(list.__iter__(raw) if isinstance(raw, list) else tuple.__iter__(raw))
            self.entries = list(enumerate(items))
            self.out = [None] * len(items)


def _is_container(value: Any) -> bool:
    return isinstance(value, (dict, list, tuple))


def _resolved(value: Any, resolutions: dict[int, tuple[Any, Any, int]]) -> Any:
    """``value`` as the encoder sends it: resolved through ``canonical.json_form``.

    The encoder's own resolver, read until what it gives is JSON-native, so
    what the walk sees is what is sent. Each object is resolved once per walk
    (``to_dict`` is asked once, however often the object is held), and kept,
    with what it gave, in ``resolutions`` until the walk ends, so no id is
    reused while it runs. An object that resolves to itself, at any remove,
    or keeps giving new objects past MAX_TOOL_OUTPUT_DEPTH, is refused: the
    encoder would never finish it.

    Linear in the objects resolved: the chain is checked for a repeat by id,
    and a chain that reaches an object already resolved stops there, counting
    that object's own length against the limit.
    """
    from prism import canonical
    from prism.errors import PrismError

    if canonical.is_json_native(value):
        return value
    known = resolutions.get(id(value))
    if known is not None:
        return known[1]
    chain = [value]
    # Every object in chain is held by chain, so no id here is reused.
    in_chain = {id(value)}
    #: Objects past the chain that resolve to the same result (a resolved tail).
    beyond = 0
    current = canonical.json_form(value)
    while not canonical.is_json_native(current):
        tail = resolutions.get(id(current))
        if tail is not None and tail[0] is current:
            beyond = tail[2]
            if len(chain) + beyond > MAX_TOOL_OUTPUT_DEPTH:
                raise PrismError.invalid_tool_output(MAX_TOOL_OUTPUT_DEPTH)
            current = tail[1]
            break
        if len(chain) >= MAX_TOOL_OUTPUT_DEPTH or id(current) in in_chain:
            raise PrismError.invalid_tool_output(MAX_TOOL_OUTPUT_DEPTH)
        chain.append(current)
        in_chain.add(id(current))
        current = canonical.json_form(current)
    for index, each in enumerate(chain):
        resolutions[id(each)] = (each, current, len(chain) - index + beyond)
    return current


def _fits_length(value: Any, values: int) -> None:
    """Refused when a list's or tuple's entries alone would pass MAX_TOOL_OUTPUT_VALUES.

    Each entry is at least one value, so it is judged by its length (the
    builtin's, never an override) before anything is copied for it.
    """
    if isinstance(value, list):
        _counted(values + list.__len__(value))
    elif isinstance(value, tuple):
        _counted(values + tuple.__len__(value))


def _counted(values: int) -> int:
    """``values``, refused past MAX_TOOL_OUTPUT_VALUES."""
    from prism.errors import PrismError

    if values > MAX_TOOL_OUTPUT_VALUES:
        raise PrismError.tool_output_too_large(MAX_TOOL_OUTPUT_VALUES)
    return values


def _scalar(value: Any) -> Any:
    """A scalar as JSON sends it; a float JSON cannot write is refused, as PHP refuses it."""
    from prism.errors import PrismError

    if isinstance(value, float) and not math.isfinite(value):
        raise PrismError.tool_output_not_finite()
    return value


def without_cache_marks(
    value: Any,
    removed: list[int],
    *,
    keep_root_mark: bool = False,
    keep_root_key: str | None = None,
) -> Any:
    """A plain copy of ``value``, as JSON would send it, without any ``cache_control`` key.

    The key in any ASCII case (``Cache_Control``, ``CACHE_CONTROL``) is a mark
    too, removed and counted like it.

    ``removed[0]`` grows by one for each key removed in each place it is sent
    (a null one too, as particle-academy/prism counts it).

    ONE pass, and it always copies: every value is read exactly once, here, and
    the copy is what is sent. A check that read the output and an encode that
    read it again could be told two different things; a mapping or list is read
    through ``dict.items`` and ``list.__iter__``, as the JSON encoder reads it,
    never through methods a subclass overrides, and copied as a plain dict or
    list. The original is never written to.

    An object the encoder resolves (``to_dict``) is resolved here by the
    encoder's own resolver, ``canonical.json_form``, and walked as what it
    gives; the copy holds only what JSON writes as it is (dict, list, str,
    int, float, bool, None), so the encoder has nothing left to resolve and
    sends exactly what was walked. What the encoder cannot write is refused
    here with its TypeError.

    A container reached again in the same walk (shared by two references) is
    not walked again: every reference gets its one stripped copy, its marks and
    its values counted for each. Nothing is kept between walks, so every read
    copies afresh. Iterative, linear in the containers and entries walked.

    With ``keep_root_mark``, a ``cache_control`` on ``value`` itself is kept as
    it is, neither walked nor counted (a mark the cache API placed on the
    block); only that exact key, never another case of it.

    With ``keep_root_key``, that key of ``value`` itself (a tool call's
    ``input``) is kept as it is, neither walked nor counted.

    Raises PrismError ``invalid_tool_output`` when the output refers to itself
    or nests deeper than MAX_TOOL_OUTPUT_DEPTH (an object that resolves to
    itself included), when it would be more than
    MAX_TOOL_OUTPUT_VALUES JSON values, or when it holds a float JSON cannot
    write (inf, nan); each with particle-academy/prism's message.
    """
    from prism.errors import PrismError

    # Objects resolved for JSON (``to_dict``), each with what it gave.
    resolutions: dict[int, tuple[Any, Any, int]] = {}
    value = _resolved(value, resolutions)
    if not _is_container(value):
        return _scalar(value)
    # By identity. Every container is reachable from ``value`` for the whole
    # walk, so no id is reused while it runs.
    copied: dict[int, tuple[Any, int, int, int]] = {}
    on_path: set[int] = {id(value)}
    # Values JSON would write, a shared one once per place, as PHP counts them.
    values = 1
    parents: list[_Frame] = []
    _fits_length(value, values)
    frame = _Frame(value, None, 1, values)
    while True:
        if frame.at < len(frame.entries):
            key, child = frame.entries[frame.at]
            frame.at += 1
            if (
                keep_root_key is not None
                and frame.is_dict
                and not parents
                and isinstance(key, str)
                and str.__eq__(key, keep_root_key) is True
            ):
                frame.out[key] = child
                continue
            if frame.is_dict and _is_cache_control(key):
                if keep_root_mark and not parents and _is_exact_cache_control(key):
                    frame.out[key] = child
                else:
                    frame.marks += 1
                continue
            child = _resolved(child, resolutions)
            if not _is_container(child):
                values = _counted(values + 1)
                frame.out[key] = _scalar(child)
                continue
            known = copied.get(id(child))
            if known is not None:
                copy, height, marks, size = known
                if frame.depth + height > MAX_TOOL_OUTPUT_DEPTH:
                    raise PrismError.invalid_tool_output(MAX_TOOL_OUTPUT_DEPTH)
                values = _counted(values + size)
                frame.out[key] = copy
                frame.height = max(frame.height, height + 1)
                frame.marks += marks
                continue
            if id(child) in on_path or frame.depth + 1 > MAX_TOOL_OUTPUT_DEPTH:
                raise PrismError.invalid_tool_output(MAX_TOOL_OUTPUT_DEPTH)
            values = _counted(values + 1)
            parents.append(frame)
            on_path.add(id(child))
            _fits_length(child, values)
            frame = _Frame(child, key, frame.depth + 1, values)
            continue

        on_path.discard(id(frame.raw))
        copied[id(frame.raw)] = (frame.out, frame.height, frame.marks, values - frame.counted + 1)
        if not parents:
            removed[0] += frame.marks
            return frame.out
        parent = parents.pop()
        parent.out[frame.key] = frame.out
        parent.height = max(parent.height, frame.height + 1)
        parent.marks += frame.marks
        frame = parent


class _ReportedOnce:
    """What was already reported, per owner (by identity, held weakly) and place.

    An owner is a tool result, or a stored assistant turn whose server tool
    results are replayed on every send; a place is a block's type and
    ``tool_use_id``, as particle-academy/prism keys ``reportOnce``. Owners are
    mutable dataclasses, so neither hashable nor comparable by identity in a
    WeakSet; ids are, while the object lives.
    """

    def __init__(self) -> None:
        self._seen: dict[int, tuple[weakref.ref[Any], set[str]]] = {}

    def first(self, item: Any, place: str = "") -> bool:
        """Whether ``place`` of ``item`` is seen here for the first time (and remember it)."""
        key = id(item)
        held = self._seen.get(key)
        if held is not None and held[0]() is item:
            if place in held[1]:
                return False
            held[1].add(place)
            return True
        try:
            self._seen[key] = (
                weakref.ref(item, functools.partial(self._forget, key)),
                {place},
            )
        except TypeError:
            # Not weakly referenceable: reported each time rather than never.
            pass
        return True

    def _forget(self, key: int, ref: weakref.ref[Any]) -> None:
        held = self._seen.get(key)
        if held is not None and held[0] is ref:
            del self._seen[key]


_reported = _ReportedOnce()


def report_once(owner: Any, kind: str, tool_id: str, count: int) -> None:
    """``log_tool_output_marks`` once per ``owner``, type and id, however often it is sent."""
    if count and _reported.first(owner, kind + "\0" + tool_id):
        log_tool_output_marks(count, kind, tool_id)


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
