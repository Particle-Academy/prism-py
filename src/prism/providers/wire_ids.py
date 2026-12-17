"""Every tool call in a request is sent under an id no earlier part of it used.

A MODULE, not a package: a directory here would be read as another provider.

A provider pairs a tool result with its call by id, so two calls sent under
one id cannot be told apart, and nothing on the wire says which result answers
which. The ids as stored are never changed; only the copy a provider is sent:

- One set, USED, per request, filled oldest message first with every id the
  request emits: call ids, result ids, and on the Responses API item ids and
  call ids.
- The first occurrence of an id is sent as it is.
- A later call whose id is in USED is sent under the first candidate for
  n = 1, 2, 3 ... that is not in USED (see :func:`wire_candidate`; Mistral, which
  takes nine letters and digits, uses :func:`mistral_wire_candidate`). The
  chosen id joins USED.
- A Responses item id and call id are each renamed by the same rule, applied
  to its own value; a call whose call id equals its item id keeps them equal.
- Each result is sent with its call's ids. A result pairs only with the latest
  assistant message carrying calls (on Responses, the latest run of calls no
  output came between); results sharing an id answer that id's
  calls there in order.
- Pairing is ambiguous, and the request is refused before anything is sent,
  when an id has results there but not one for each of its calls, or more
  results than calls. A call with no result is sent as it always was.
- A result naming no call of that message is sent under its own id, which
  joins USED; if that id is already in USED, the request is refused.
- Stored provider content (Anthropic ``content_blocks``, Responses
  ``output_items``) is sent as stored, its ids renamed by the same walk: a
  stored block holding one of the message's calls takes that call's ids.

A wire id depends only on what came before it, so a request sent again inside
a longer one is sent again unchanged; and a request with no repeated id is sent
byte for byte as before.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, TypeGuard

from prism.errors import PrismError
from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = [
    "MAX_WIRE_ID_LENGTH",
    "StoredIds",
    "WireForm",
    "WireView",
    "apply_stored_ids",
    "mistral_wire_candidate",
    "unique_wire_ids",
    "wire_candidate",
]

#: The longest ``<id>_<n>``; past it, the hash form.
MAX_WIRE_ID_LENGTH = 64

#: How many characters of an id the hash form keeps.
_HASH_PREFIX = 47

#: [A-Za-z0-9_-], spelled out as in every port.
_WIRE_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")

#: Mistral's id alphabet, in the order the derivation indexes it.
_MISTRAL_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_MISTRAL_LENGTH = 9


class WireForm(Enum):
    """Which provider shape a request is built for."""

    ANTHROPIC = "anthropic"
    RESPONSES = "responses"
    CHAT = "chat"
    MISTRAL = "mistral"


def _digest(original: str, n: int) -> bytes:
    return hashlib.sha256((original + "\n" + str(n)).encode("utf-8")).digest()


def wire_candidate(original: str, n: int) -> str:
    """The n-th id a repeated ``original`` may be sent under.

    ``<id>_<n>`` when ``original`` is all [A-Za-z0-9_-] and the result is at
    most 64 characters; otherwise ``<p>_<h>``: ``<h>`` the first 16 lowercase
    hex characters of SHA-256 over ``original``, a line feed and ``n``, and
    ``<p>`` the characters of ``original`` in the alphabet, cut to 47, or
    ``id`` when none is left.
    """
    simple = f"{original}_{n}"
    if all(char in _WIRE_ALPHABET for char in original) and len(simple) <= MAX_WIRE_ID_LENGTH:
        return simple
    kept = "".join(char for char in original if char in _WIRE_ALPHABET)[:_HASH_PREFIX] or "id"
    return f"{kept}_{_digest(original, n).hex()[:16]}"


def mistral_wire_candidate(original: str, n: int) -> str:
    """The n-th id a repeated ``original`` may be sent to Mistral under.

    Nine characters, each ``D[H[i] mod 62]`` for the first nine bytes ``H`` of
    SHA-256 over ``original``, a line feed and ``n``, where ``D`` is the
    digits, then a-z, then A-Z.
    """
    digest = _digest(original, n)
    return "".join(_MISTRAL_DIGITS[digest[i] % 62] for i in range(_MISTRAL_LENGTH))


_CANDIDATES: dict[WireForm, Callable[[str, int], str]] = {
    WireForm.ANTHROPIC: wire_candidate,
    WireForm.RESPONSES: wire_candidate,
    WireForm.CHAT: wire_candidate,
    WireForm.MISTRAL: mistral_wire_candidate,
}


def _is_id(value: object) -> TypeGuard[str]:
    """An id that takes part: a non-empty string. Anything else is sent as it is."""
    return isinstance(value, str) and value != ""


class _Used:
    def __init__(self, candidate: Callable[[str, int], str]) -> None:
        self._ids: set[str] = set()
        self._candidate = candidate
        # The n each original id's next search starts from: every candidate
        # below it is already used, and USED only grows, so the first free
        # candidate is found without searching them again.
        self._next: dict[str, int] = {}
        #: The wire id each original call id was last sent under.
        self.latest: dict[str, str] = {}

    def __contains__(self, value: object) -> bool:
        return value in self._ids

    def claim(self, original: str) -> str:
        """``original`` when unused, else the first unused candidate. Either way it joins."""
        chosen = original
        n = self._next.get(original, 1) - 1
        while chosen in self._ids:
            n += 1
            chosen = self._candidate(original, n)
        if n:
            self._next[original] = n + 1
        self._ids.add(chosen)
        self.latest[original] = chosen
        return chosen

    def add(self, value: str) -> None:
        self._ids.add(value)

    def take(self, value: str) -> str:
        """``value`` itself, joining; refused when it is already used."""
        if value in self._ids:
            raise PrismError.duplicate_tool_call_id()
        self._ids.add(value)
        return value


#: Per stored block or item (by its position in the list the map replays), the
#: id fields to send in place of the stored ones.
StoredIds = dict[int, dict[str, str]]


@dataclass
class _Call:
    """A call the request emits, and the ids it is sent under."""

    pairs_as: str | None
    wire_id: str | None = None
    call_id: str | None = None
    wire_call_id: str | None = None
    answered: int = 0


@dataclass
class WireView:
    """The messages as sent, and the stored ids each assistant message sends."""

    messages: list[Message]
    stored: dict[int, StoredIds] = field(default_factory=dict)


def apply_stored_ids(items: list[dict[str, Any]], ids: StoredIds | None) -> None:
    """Rename the id fields of replayed stored blocks or items in place, keys kept in order.

    A field the stored block lacks (a Responses call id) is added last.
    """
    for index, fields in (ids or {}).items():
        renamed = {key: fields.get(key, value) for key, value in items[index].items()}
        items[index] = {**renamed, **{key: fields[key] for key in fields if key not in renamed}}


def _answering_message(latest: list[_Call] | None) -> list[_Call]:
    """The calls a result may answer: those of the latest assistant message carrying calls.

    The one place the pairing rule lives.
    """
    return latest or []


def _continues_a_run(form: WireForm) -> bool:
    """Whether calls in a later message join the turn before them until an output ends it.

    On Responses a turn is a run of function_call items no function_call_output
    breaks, as the reference reads it; elsewhere each assistant message is a turn.
    """
    return form is WireForm.RESPONSES


def _group_key(call: _Call) -> str | None:
    """The id results name a call by: a Responses call's call id, else its id."""
    return call.call_id if _is_id(call.call_id) else call.pairs_as


def _next_unanswered(same: list[_Call]) -> _Call:
    """The first call of ``same`` with no result yet, now answered; none left is ambiguous."""
    for call in same:
        if call.answered == 0:
            call.answered = 1
            return call
    raise PrismError.duplicate_tool_call_id()


def _refuse_ambiguous(same: list[_Call]) -> None:
    """Calls sharing an id answered by some results, but not one each, are ambiguous."""
    answered = sum(call.answered for call in same)
    if 0 < answered < len(same):
        raise PrismError.duplicate_tool_call_id()


def unique_wire_ids(messages: Sequence[Message], form: WireForm) -> WireView:
    """The messages with every call and result under its wire id.

    :raises PrismError: ``duplicate_tool_call_id`` when which call a result
        answers is ambiguous, or a result is sent under an id already used.
        Names no ids.
    """
    used = _Used(_CANDIDATES[form])
    view = WireView(messages=list(messages))
    latest: list[_Call] | None = None
    carried: list[list[_Call]] = []
    in_run = False

    for index, message in enumerate(view.messages):
        if isinstance(message, AssistantMessage):
            calls = _assistant(message, form, used, view, index, latest)
            if calls and in_run and latest is not None:
                latest.extend(calls)
            elif calls:
                latest = calls
                carried.append(calls)
            in_run = in_run or (bool(calls) and _continues_a_run(form))
        elif isinstance(message, ToolResultMessage):
            view.messages[index] = _results(message, form, used, latest)
            if message.tool_results:
                in_run = False

    for calls in carried:
        by_id: dict[str, list[_Call]] = {}
        for call in calls:
            key = _group_key(call)
            if key is not None:
                by_id.setdefault(key, []).append(call)
        for same in by_id.values():
            _refuse_ambiguous(same)

    return view


def _stored_list(message: AssistantMessage, form: WireForm) -> list[Mapping[str, Any]] | None:
    """The stored content the map replays for this message, or None when it sends its calls."""
    # Imported here: each provider's map imports this module.
    from prism.providers.anthropic.replay import replay_content_blocks
    from prism.providers.openai.replay import replayable_items

    if form is WireForm.ANTHROPIC:
        replay = message.additional_content.get("content_blocks")
        if isinstance(replay, list):
            if not all(isinstance(block, Mapping) for block in replay):
                return []  # Refused by the map; nothing to rename.
            return list(replay_content_blocks(replay))
    elif form is WireForm.RESPONSES:
        replay = message.additional_content.get("output_items")
        if isinstance(replay, list) and replay:
            return list(replayable_items(replay))
    return None


def _assistant(
    message: AssistantMessage,
    form: WireForm,
    used: _Used,
    view: WireView,
    index: int,
    latest: list[_Call] | None,
) -> list[_Call]:
    stored = _stored_list(message, form)
    if stored is not None:
        return _stored_calls(stored, form, used, view, index, latest)

    calls: list[_Call] = []
    renamed: list[ToolCall] = []
    for tool_call in message.tool_calls:
        call = _Call(pairs_as=tool_call.id if _is_id(tool_call.id) else None)
        if form is WireForm.RESPONSES:
            call.call_id = _sendable_call_id(tool_call.result_id, tool_call.id)
            call.wire_call_id, call.wire_id = _claim_responses(used, call.call_id, tool_call.id)
        else:
            call.wire_id = used.claim(tool_call.id) if _is_id(tool_call.id) else None
        calls.append(call)
        wire_id = tool_call.id if call.wire_id is None else call.wire_id
        result_id = call.wire_call_id if form is WireForm.RESPONSES else tool_call.result_id
        renamed.append(
            tool_call
            if wire_id == tool_call.id and result_id == tool_call.result_id
            else replace(tool_call, id=wire_id, result_id=result_id)
        )

    if any(new is not old for new, old in zip(renamed, message.tool_calls, strict=True)):
        view.messages[index] = replace(message, tool_calls=renamed)
    return calls


def _sendable_call_id(call_id: Any, item_id: Any) -> str:
    """A Responses call id to send: the call's result id, else its own id; never null.

    :raises PrismError: ``invalid_tool_call_id`` when it has neither.
    """
    if _is_id(call_id):
        return call_id
    if _is_id(item_id):
        return item_id
    raise PrismError.invalid_tool_call_id()


def _claim_responses(used: _Used, call_id: str, item_id: Any) -> tuple[str, str | None]:
    """A Responses call's wire call id, then its wire item id, each by its own rule.

    The call id is claimed first, as the reference claims it; an item id
    equal to it stays equal to it. An item id is optional.
    """
    wire_call_id = used.claim(call_id)
    if not _is_id(item_id):
        return wire_call_id, None
    if item_id == call_id:
        return wire_call_id, wire_call_id
    return wire_call_id, used.claim(item_id)


def _is_call_block(kind: Any) -> bool:
    """An Anthropic call block: ``tool_use`` or ``*_tool_use``."""
    return kind == "tool_use" or (isinstance(kind, str) and kind.endswith("_tool_use"))


def _is_result_block(kind: Any) -> bool:
    """An Anthropic result block: ``tool_result`` or ``*_tool_result``."""
    return kind == "tool_result" or (isinstance(kind, str) and kind.endswith("_tool_result"))


def _stored_calls(
    stored: list[Mapping[str, Any]],
    form: WireForm,
    used: _Used,
    view: WireView,
    index: int,
    latest: list[_Call] | None,
) -> list[_Call]:
    """The ids of replayed stored content, renamed by the walk; the message is not rebuilt.

    A stored block holding a call is the call as sent, so it takes the call's
    wire ids and its results pair with it.
    """
    renames: StoredIds = {}
    calls: list[_Call] = []

    if form is WireForm.RESPONSES:
        for position, item in enumerate(stored):
            if item.get("type") != "function_call":
                continue
            item_id = item.get("id")
            call_id = _sendable_call_id(item.get("call_id"), item_id)
            call = _Call(pairs_as=item_id if _is_id(item_id) else None, call_id=call_id)
            call.wire_call_id, call.wire_id = _claim_responses(used, call_id, item_id)
            fields: dict[str, str] = {}
            if call.wire_id is not None and call.wire_id != item_id:
                fields["id"] = call.wire_id
            if call.wire_call_id != item.get("call_id"):
                fields["call_id"] = call.wire_call_id
            if fields:
                renames[position] = fields
            calls.append(call)
    else:
        # Anthropic: the turn's calls (tool_use, *_tool_use) first, in order;
        # then the results in it, which pair with this turn's calls, or with
        # the latest turn's when this one has none.
        for position, block in enumerate(stored):
            block_id = block.get("id")
            if not (_is_call_block(block.get("type")) and _is_id(block_id)):
                continue
            wire_id = used.claim(block_id)
            calls.append(_Call(pairs_as=block_id, wire_id=wire_id))
            if wire_id != block_id:
                renames[position] = {"id": wire_id}
        answering = calls or _answering_message(latest)
        for position, block in enumerate(stored):
            named = block.get("tool_use_id")
            kind = block.get("type")
            if not (_is_result_block(kind) and isinstance(named, str)):
                continue
            same = [call for call in answering if call.pairs_as == named]
            if same:
                wire: str = str(_next_unanswered(same).wire_id)
            elif kind == "tool_result":
                wire = used.take(named)
            else:
                # A server tool's result carried on past a paused turn: under
                # the id its call was last sent under.
                wire = used.latest.get(named, named)
                used.add(wire)
            if wire != named:
                renames[position] = {"tool_use_id": wire}

    if renames:
        view.stored[index] = renames
    return calls


def _results(
    message: ToolResultMessage, form: WireForm, used: _Used, latest: list[_Call] | None
) -> ToolResultMessage:
    renamed: list[ToolResult] = []
    for result in message.tool_results:
        renamed.append(_result(result, form, used, _answering_message(latest)))

    if all(new is old for new, old in zip(renamed, message.tool_results, strict=True)):
        return message
    return replace(message, tool_results=renamed)


def _result(result: ToolResult, form: WireForm, used: _Used, calls: list[_Call]) -> ToolResult:
    named = result.tool_call_id
    by_call_id = form is WireForm.RESPONSES and _is_id(result.tool_call_result_id)
    # A Responses result names its call by call id when it has one.
    wanted = result.tool_call_result_id if by_call_id else named
    same = [
        call
        for call in calls
        if _group_key(call) is not None
        and (call.call_id if by_call_id else call.pairs_as) == wanted
    ]

    if same:
        # More results than calls for this id is refused here.
        call = _next_unanswered(same)
        wire_id: Any = named
        if call.wire_id is not None and named == call.pairs_as:
            wire_id = call.wire_id
        elif _is_id(call.call_id) and named == call.call_id:
            wire_id = call.wire_call_id
        result_id = result.tool_call_result_id
        if form is WireForm.RESPONSES:
            # A Responses result is sent under its call's call id.
            result_id = call.wire_call_id
        if wire_id == named and result_id == result.tool_call_result_id:
            return result
        return replace(result, tool_call_id=wire_id, tool_call_result_id=result_id)

    # A result naming no call of the message: sent under its own id, which
    # joins USED; an id already used is a late result, and refused.
    if form is WireForm.RESPONSES:
        # Sent under its result id, else its own id; never null.
        emitted = used.take(_sendable_call_id(result.tool_call_result_id, named))
        if emitted == result.tool_call_result_id:
            return result
        return replace(result, tool_call_result_id=emitted)
    if _is_id(named):
        used.take(named)
    return result
