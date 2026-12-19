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
  calls there in message order.
- Pairing is ambiguous, and the request is refused before anything is sent,
  when an id has results there but not one for each of its calls, or more
  results than calls, or when a result sharing an id with other calls states
  a name or arguments other than those of the call it answers in order.
- A result naming no call of that message is sent under its own id, which
  joins USED; if that id is already in USED, the request is refused. On
  Responses, a result naming a call of that message under a call id that
  call does not have is refused (``unresolved_tool_result``).
- Stored provider content (Anthropic ``content_blocks``, Responses
  ``output_items``) is sent as stored, its ids renamed by the same walk. A
  stored block or item holds one of the message's calls when it has that
  call's id and the same arguments; held blocks take ids in the order of the
  calls they hold, then the blocks holding none in stored order. On
  Responses, a call no stored item holds is sent after them, and takes ids
  after them.
- A call whose arguments cannot be read is compared with nothing. One a
  stored call anywhere in the request is under the id of (on Responses, the
  call id), and that no stored entry holds, is refused as malformed before
  any id is judged; one no stored call claims, sent after stored content and
  answered, is sent with no arguments.
- :func:`refuse_repeated_wire_ids` checks the body as built: no call id, item
  id or result id in it appears twice.
- Last, once every other check has passed, :func:`refuse_unreplayable_calls`
  refuses a client call no result answers anywhere in the request (a
  provider's own call may be pending), and a result naming no call anywhere
  in it. On Responses, a request continuing a stored response
  (``previous_response_id``) may lead with results naming no call of its
  own, before any assistant turn: they answer that response's calls.

A wire id depends only on what came before it, so a request sent again inside
a longer one is sent again unchanged; and a request with no repeated id is sent
byte for byte as before.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, TypeGuard

from prism.errors import PrismError
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    ToolResultMessage,
    UserMessage,
)
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = [
    "MAX_WIRE_ID_LENGTH",
    "StoredIds",
    "WireForm",
    "WireView",
    "apply_stored_ids",
    "arguments_key",
    "mistral_wire_candidate",
    "refuse_repeated_wire_ids",
    "refuse_unreplayable_calls",
    "response_item_id",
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
        #: The ids more than one call of the request has, and apart from them
        #: the Responses call ids more than one has.
        self.repeated_ids: set[str] = set()
        self.repeated_call_ids: set[str] = set()
        #: Every id, and apart from them every Responses call id, a call of
        #: the request is under: a result naming none of them is an orphan.
        self.call_ids_anywhere: _Claims | None = None
        #: Whether a result may answer a call of a stored response this
        #: request continues: on Responses, before any assistant turn.
        self.continues_a_response = False
        #: Whether a result naming no call anywhere is to be refused.
        self.orphaned = False
        #: The call ids results continuing a stored response were sent under.
        self.continued: set[str] = set()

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
    #: The tool name, and the arguments as :func:`_canonical_arguments` reads them.
    name: Any = None
    arguments: str | None = None
    #: A provider's own call (an Anthropic ``*_tool_use`` block), answered only
    #: by a result block of its kind; a client call only by a client result.
    server: bool = False
    #: A stored item or block that holds none of its message's tool calls.
    holds_no_call: bool = False
    #: Such an entry sharing an id with a tool call of its message: it takes
    #: no result, so a result beyond that call's is refused as surplus.
    takes_no_result: bool = False
    #: The tool call this is, when no stored entry holds it.
    tool_call: ToolCall | None = None
    #: Where a call sent after its message's stored content is in
    #: ``WireView.appended``: (message index, position).
    appended_at: tuple[int, int] | None = None
    #: Whether its message's stored list holds something that is not an object.
    beside_non_object: bool = False


@dataclass
class WireView:
    """The messages as sent, the stored ids each assistant message sends, and
    per Responses message replaying stored items, the calls no item holds,
    under their wire ids, to send after them."""

    messages: list[Message]
    stored: dict[int, StoredIds] = field(default_factory=dict)
    appended: dict[int, list[ToolCall]] = field(default_factory=dict)
    #: Whether stored content carries a call no tool call of its message holds
    #: and no result answers: refused by :func:`refuse_unreplayable_calls`
    #: once the body is built, after every other check.
    unheld_unanswered: bool = False
    #: Whether a client tool call no result answers is anywhere in the
    #: request, or a result naming no call anywhere: refused with it.
    unanswered_or_orphaned: bool = False


def refuse_unreplayable_calls(view: WireView) -> None:
    """Refuse a request whose stored content carries a call of its own, that
    holds a client call no result answers, or a result naming no call.

    Run last, once the body is built and checked: a stored call whose
    arguments cannot be parsed is refused as malformed, and repeated ids as
    duplicates, before this.

    :raises PrismError: ``unreplayable_stored_content``
    """
    if view.unheld_unanswered or view.unanswered_or_orphaned:
        raise PrismError.unreplayable_stored_content()


def apply_stored_ids(items: list[dict[str, Any]], ids: StoredIds | None) -> None:
    """Rename the id fields of replayed stored blocks or items in place, keys kept in order.

    A field the stored block lacks (a Responses call id) is added last.
    """
    for index, fields in (ids or {}).items():
        renamed = {key: fields.get(key, value) for key, value in items[index].items()}
        items[index] = {**renamed, **{key: fields[key] for key in fields if key not in renamed}}


class _Answering:
    """Calls results may answer, indexed by the ids results name them by.

    Each lookup and each answer costs the same however many calls share an id,
    so a request's pairing grows with its size, not its square.
    """

    def __init__(self, calls: Sequence[_Call] = ()) -> None:
        #: The calls in order; extended in place as a Responses run grows.
        self.calls: list[_Call] = []
        self._by_id: dict[tuple[bool, str], list[_Call]] = {}
        self._by_call_id: dict[str, list[_Call]] = {}
        #: Per item id, the call ids of the client tool calls with it, and of
        #: the stored items with it that hold no tool call.
        self._call_ids: dict[str, set[str]] = {}
        self._held_nothing_call_ids: dict[str, set[str]] = {}
        # Per list, where its first call with no result may be: calls before
        # it are all answered, and an answer is never undone.
        self._from: dict[int, int] = {}
        #: Per list, how many stored items holding no call end it.
        self._holding_none: dict[int, int] = {}
        self.extend(calls)

    def extend(self, calls: Sequence[_Call]) -> None:
        for call in calls:
            self.calls.append(call)
            if call.takes_no_result:
                continue
            if _is_id(call.pairs_as):
                self._add(self._by_id.setdefault((call.server, call.pairs_as), []), call)
            if _is_id(call.call_id) and not call.server:
                self._add(self._by_call_id.setdefault(call.call_id, []), call)
                if _is_id(call.pairs_as):
                    owners = self._held_nothing_call_ids if call.holds_no_call else self._call_ids
                    owners.setdefault(call.pairs_as, set()).add(call.call_id)

    def _add(self, same: list[_Call], call: _Call) -> None:
        """Add a call to its id's list: a tool call before every stored item
        holding none, so a run's later call is answered before an earlier
        turn's empty item; otherwise in order."""
        if call.holds_no_call:
            same.append(call)
            self._holding_none[id(same)] = self._holding_none.get(id(same), 0) + 1
            return
        at = len(same) - self._holding_none.get(id(same), 0)
        same.insert(at, call)
        if self._from.get(id(same), 0) > at:
            self._from[id(same)] = at

    def by_id(self, value: Any, server: bool = False) -> list[_Call]:
        """The calls of one kind with this id, in order.

        :raises PrismError: ``duplicate_tool_call_id`` when no call of that
            kind has it but a call of the other kind does: a result answers
            only a call of its own kind.
        """
        if not _is_id(value):
            return []
        same = self._by_id.get((server, value), [])
        if not same and (not server, value) in self._by_id:
            raise PrismError.duplicate_tool_call_id()
        return same

    def call_ids_of(self, value: Any) -> set[str]:
        """The call ids of the client tool calls whose id is this one; when no
        tool call has it, those of the stored items with it that hold none."""
        if not _is_id(value):
            return set()
        return self._call_ids.get(value) or self._held_nothing_call_ids.get(value, set())

    def by_call_id(self, value: Any) -> list[_Call]:
        """The Responses calls with this call id, in order."""
        return self._by_call_id.get(value, []) if _is_id(value) else []

    def next_unanswered(self, same: list[_Call]) -> _Call:
        """The first call of ``same`` with no result yet, now answered; none left is ambiguous."""
        at = self._from.get(id(same), 0)
        while at < len(same) and same[at].answered:
            at += 1
        if at == len(same):
            raise PrismError.duplicate_tool_call_id()
        same[at].answered = 1
        self._from[id(same)] = at + 1
        return same[at]


def _answering_message(latest: _Answering | None) -> _Answering:
    """The calls a result may answer: those of the latest assistant message carrying calls.

    The one place the pairing rule lives.
    """
    return latest if latest is not None else _Answering()


def _continues_a_run(form: WireForm) -> bool:
    """Whether calls in a later message join the turn before them until an output ends it.

    On Responses a turn is a run of function_call items no function_call_output
    breaks, as the reference reads it; elsewhere each assistant message is a turn.
    """
    return form is WireForm.RESPONSES


def _group_key(call: _Call) -> tuple[bool, str] | None:
    """The id results name a call by (a Responses call's call id, else its id), with its kind."""
    key = call.call_id if _is_id(call.call_id) else call.pairs_as
    return None if key is None else (call.server, key)


def _refuse_ambiguous(same: list[_Call]) -> None:
    """Calls sharing an id answered by some results, but not one each, are ambiguous."""
    answered = sum(call.answered for call in same)
    if 0 < answered < len(same):
        raise PrismError.duplicate_tool_call_id()


def unique_wire_ids(
    messages: Sequence[Message],
    form: WireForm,
    refuse_unreadable: Callable[[AssistantMessage], None] | None = None,
    continues_response: bool = False,
) -> WireView:
    """The messages with every call and result under its wire id.

    :raises PrismError: ``duplicate_tool_call_id`` when which call a result
        answers is ambiguous, or a result is sent under an id already used;
        and records in the view when stored content carries a call no tool call
        of its message holds and no result answers. Names no ids.
    """
    # One refusal order over the whole request: unusable ids, then stored
    # content that cannot be read as checked (the map's own checks), then
    # pairing; a stored call nothing holds or answers is the map's last check.
    _refuse_unusable_stored_ids(messages, form)
    if refuse_unreadable is not None:
        for message in messages:
            if isinstance(message, AssistantMessage):
                refuse_unreadable(message)
    _refuse_non_object_blocks(messages, form)
    _refuse_nameless_stored_calls(messages, form)
    _refuse_stored_calls_contradicting_their_call(messages, form)
    claims = _stored_claims(messages, form)
    used = _Used(_CANDIDATES[form])
    used.repeated_ids, used.repeated_call_ids = _repeated_call_ids(messages, form)
    used.call_ids_anywhere = _call_ids_anywhere(messages, form, claims)
    used.continues_a_response = form is WireForm.RESPONSES and continues_response
    view = WireView(messages=list(messages))
    latest: _Answering | None = None
    carried: list[list[_Call]] = []
    in_run = False

    for index, message in enumerate(view.messages):
        if isinstance(message, AssistantMessage):
            used.continues_a_response = False
            calls = _assistant(message, form, used, view, index, latest)
            if calls and in_run and latest is not None:
                latest.extend(calls)
            elif calls:
                latest = _Answering(calls)
                carried.append(latest.calls)
            in_run = in_run or (bool(calls) and _continues_a_run(form))
        elif isinstance(message, ToolResultMessage):
            view.messages[index] = _results(message, form, used, latest)
            if message.tool_results:
                in_run = False
        elif isinstance(message, UserMessage):
            # A user message ends the request turn: a result after it answers
            # no call of an earlier step, and is late.
            latest = None
            in_run = False

    # Stored content holding no call, whose arguments cannot be read and that
    # nothing answers, is malformed; so is a call with arguments that cannot
    # be read that a stored entry claims, compared with nothing. Both are
    # refused before any id they share is judged ambiguous.
    for calls in carried:
        for call in calls:
            if (
                call.holds_no_call
                and not call.server
                and not call.answered
                and call.arguments is None
            ):
                name = call.name if isinstance(call.name, str) else ""
                raise PrismError.malformed_tool_call_arguments(name)
            if (
                call.tool_call is not None
                and call.arguments is None
                and (claims.claim(call.tool_call) or call.beside_non_object)
            ):
                _refuse_as_itself(call.tool_call)
    for calls in carried:
        by_id: dict[tuple[bool, str], list[_Call]] = {}
        for call in calls:
            key = _group_key(call)
            if key is not None:
                by_id.setdefault(key, []).append(call)
        for same in by_id.values():
            _refuse_ambiguous(same)
        # Stored content carries no call of its own: a stored call no tool
        # call of its message holds must be answered by a result, or the
        # request would hand the model a call nobody made.
        if any(call.holds_no_call and not call.server and not call.answered for call in calls):
            view.unheld_unanswered = True
        # A client tool call is answered by a result of any content; a
        # provider's own call may be pending.
        if any(not call.server and not call.answered for call in calls):
            view.unanswered_or_orphaned = True
    if used.orphaned:
        view.unanswered_or_orphaned = True

    # A call sent after stored content, answered, whose arguments cannot be
    # sent, goes with none: no stored entry claims it (refused above).
    for calls in carried:
        for call in calls:
            if call.appended_at is not None and call.answered and call.tool_call is not None:
                at, position = call.appended_at
                view.appended[at][position] = _without_unusable_arguments(
                    view.appended[at][position]
                )

    return view


def _refuse_as_itself(tool_call: ToolCall) -> None:
    """Refuse a call with arguments that cannot be read with its own refusal.

    :raises PrismError: ``malformed_tool_call_arguments``, or the refusal
        reading its arguments gives.
    """
    tool_call.decoded_arguments()
    raise PrismError.malformed_tool_call_arguments(tool_call.name)


def _without_unusable_arguments(tool_call: ToolCall) -> ToolCall:
    """The call with unusable arguments replaced by none; any other kept as it is."""
    try:
        return tool_call.without_malformed_arguments()
    except PrismError:
        return tool_call


@dataclass
class _Claims:
    """The ids the stored calls of a whole request are under."""

    form: WireForm
    ids: set[str] = field(default_factory=set)
    call_ids: set[str] = field(default_factory=set)

    def claim(self, tool_call: ToolCall) -> bool:
        """Whether a stored call is under this call's id (on Responses, its
        call id, or its id when it has no result id)."""
        if self.form is not WireForm.RESPONSES:
            return tool_call.id in self.ids
        if _own_call_id(tool_call) in self.call_ids:
            return True
        return not _is_id(tool_call.result_id) and tool_call.id in self.ids


def _call_ids_anywhere(messages: Sequence[Message], form: WireForm, stored: _Claims) -> _Claims:
    """Every id a call of the request is under, its stored calls' with its tool
    calls'; on Responses also every call id."""
    every = _Claims(form, set(stored.ids), set(stored.call_ids))
    responses = form is WireForm.RESPONSES
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        for call in message.tool_calls:
            if _is_id(call.id):
                every.ids.add(call.id)
            if responses and _is_id(_own_call_id(call)):
                every.call_ids.add(_own_call_id(call))
    return every


def _names_no_call_anywhere(result: ToolResult, form: WireForm, every: _Claims) -> bool:
    """Whether a result's id (on Responses, also its call id) is no call's in the request."""
    if result.tool_call_id in every.ids:
        return False
    if form is not WireForm.RESPONSES:
        return True
    call_id = _sendable_call_id(result.tool_call_result_id, result.tool_call_id)
    return result.tool_call_id not in every.call_ids and call_id not in every.call_ids


def _orphan(used: _Used, names_no_call: bool) -> None:
    """Record a result answering no call of its step or an earlier one, to be
    refused last: it names no call, or one only a later step makes. On
    Responses, before any assistant turn of a request continuing a stored
    response, it is sent when it names no call of the request: it answers one
    of that response."""
    if not (used.continues_a_response and names_no_call):
        used.orphaned = True


def _refuse_non_object_blocks(messages: Sequence[Message], form: WireForm) -> None:
    """An Anthropic stored list holding anything but objects cannot be read as
    checked: refused with the stored content that cannot be read, whatever a
    map checks.

    :raises PrismError: ``unreplayable_stored_content``
    """
    if form is not WireForm.ANTHROPIC:
        return
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        replay = message.additional_content.get("content_blocks")
        if isinstance(replay, list) and not all(isinstance(b, Mapping) for b in replay):
            raise PrismError.unreplayable_stored_content()


#: The Responses items that are a call naming its tool.
_NAMED_ITEMS = frozenset({"function_call", "custom_tool_call"})


def _refuse_nameless_stored_calls(messages: Sequence[Message], form: WireForm) -> None:
    """Every stored call names its tool with text: an Anthropic call block
    (``tool_use`` or ``*_tool_use``), or a Responses call item, without one
    cannot be read as a call, whether or not a call of its message is under
    its id.

    :raises PrismError: ``unreplayable_stored_content``
    """
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        for entry in _stored_list(message, form) or ():
            kind = entry.get("type")
            is_call = kind in _NAMED_ITEMS if form is WireForm.RESPONSES else _is_call_block(kind)
            if is_call and not isinstance(entry.get("name"), str):
                raise PrismError.unreplayable_stored_content()


def _holds_non_object(message: AssistantMessage, form: WireForm) -> bool:
    """Whether the stored list a message replays holds something that is not an object."""
    key = "output_items" if form is WireForm.RESPONSES else "content_blocks"
    replay = message.additional_content.get(key)
    return isinstance(replay, list) and not all(isinstance(e, Mapping) for e in replay)


def _stored_claims(messages: Sequence[Message], form: WireForm) -> _Claims:
    """Every id a stored call in the request is under: on Anthropic a call
    block's id; on Responses a function_call's call id and item id."""
    claims = _Claims(form)
    responses = form is WireForm.RESPONSES
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        for entry in _stored_list(message, form) or ():
            kind = entry.get("type")
            if responses and kind == "function_call":
                if _is_id(entry.get("call_id")):
                    claims.call_ids.add(entry["call_id"])
                if _is_id(entry.get("id")):
                    claims.ids.add(entry["id"])
            elif not responses and _is_call_block(kind) and _is_id(entry.get("id")):
                claims.ids.add(entry["id"])
    return claims


def _refuse_unusable_stored_ids(messages: Sequence[Message], form: WireForm) -> None:
    """Every stored id the walk reads, checked over the whole request before any
    step is paired: a stored call or result with no usable id is refused first,
    wherever it is.

    :raises PrismError: ``invalid_tool_call_id``
    """
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        stored = _stored_list(message, form)
        if form is WireForm.RESPONSES:
            # A function_call is sent and answered under its call id: one
            # stored without it cannot be sent as stored, even where it holds
            # its call.
            for entry in stored or ():
                if entry.get("type") == "function_call":
                    _usable_id(entry.get("call_id"))
            continue
        for entry in stored or ():
            kind = entry.get("type")
            if _is_call_block(kind):
                _usable_id(entry.get("id"))
            elif _is_result_block(kind):
                _usable_id(entry.get("tool_use_id"))


def _refuse_stored_calls_contradicting_their_call(
    messages: Sequence[Message], form: WireForm
) -> None:
    """A stored call under a call's id (on Responses, its call id) names that
    call's tool: under another tool's name it is not the call's record, and is
    refused before any step is paired, whatever its arguments, when the call's
    arguments can be read. On Responses a stored function_call under the item
    id of a call with a call id of its own, with another call id, contradicts
    that call, and is refused the same way.

    :raises PrismError: ``unreplayable_stored_content``
    """
    responses = form is WireForm.RESPONSES
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        stored = _stored_list(message, form)
        if not stored:
            continue
        if responses:
            call_ids: dict[str, set[str]] = {}
            for call in message.tool_calls:
                if _is_id(call.id) and _is_id(call.result_id):
                    call_ids.setdefault(call.id, set()).add(call.result_id)
            for entry in stored:
                item_id = entry.get("id")
                if (
                    entry.get("type") == "function_call"
                    and item_id in call_ids
                    and entry.get("call_id") not in call_ids[item_id]
                ):
                    raise PrismError.unreplayable_stored_content()
        names: dict[str, set[str]] = {}
        for call in message.tool_calls:
            key = _own_call_id(call) if responses else call.id
            # A call whose arguments cannot be read is compared with nothing.
            if _is_id(key) and _canonical_arguments(call.name, call.arguments) is not None:
                names.setdefault(key, set()).add(call.name)
        for entry in stored:
            if entry.get("type") != ("function_call" if responses else "tool_use"):
                continue
            key = entry.get("call_id" if responses else "id")
            if key in names and entry.get("name") not in names[key]:
                raise PrismError.unreplayable_stored_content()


def _stored_list(message: AssistantMessage, form: WireForm) -> list[Mapping[str, Any]] | None:
    """The stored content the map replays for this message, or None when it sends its calls."""
    # Imported here: each provider's map imports this module.
    from prism.providers.anthropic.replay import replay_content_blocks
    from prism.providers.openai.replay import replayable_items

    if form is WireForm.ANTHROPIC:
        replay = message.additional_content.get("content_blocks")
        if isinstance(replay, list):
            # Its object entries: one holding anything else is refused before
            # pairing, after the ids of these are checked.
            return list(replay_content_blocks(replay))
    elif form is WireForm.RESPONSES:
        replay = message.additional_content.get("output_items")
        if isinstance(replay, list) and replay:
            return list(replayable_items(replay, provider_run=True))
    return None


def _assistant(
    message: AssistantMessage,
    form: WireForm,
    used: _Used,
    view: WireView,
    index: int,
    latest: _Answering | None,
) -> list[_Call]:
    stored = _stored_list(message, form)
    if stored is not None:
        return _stored_calls(message, stored, form, used, view, index, latest)

    calls: list[_Call] = []
    renamed: list[ToolCall] = []
    for tool_call in message.tool_calls:
        call = _Call(
            pairs_as=tool_call.id if _is_id(tool_call.id) else None,
            name=tool_call.name,
            arguments=_canonical_arguments(tool_call.name, tool_call.arguments),
            tool_call=tool_call,
        )
        if form is WireForm.RESPONSES:
            call.call_id = _sendable_call_id(tool_call.result_id, tool_call.id)
            call.wire_call_id, call.wire_id = _claim_responses(
                used, call.call_id, response_item_id(tool_call)
            )
            calls.append(call)
            renamed.append(_as_sent(tool_call, call))
            continue
        call.wire_id = used.claim(_usable_id(tool_call.id))
        calls.append(call)
        renamed.append(
            tool_call if call.wire_id == tool_call.id else replace(tool_call, id=call.wire_id)
        )

    if any(new is not old for new, old in zip(renamed, message.tool_calls, strict=True)):
        view.messages[index] = replace(message, tool_calls=renamed)
    return calls


def _as_sent(tool_call: ToolCall, call: _Call) -> ToolCall:
    """A Responses call under its wire ids: its item id when it has one, else
    its call id, as a received call is."""
    item_id = call.wire_id
    call_id = call.wire_call_id or ""
    sent_id = item_id if item_id is not None else call_id
    if (tool_call.id, tool_call.result_id, tool_call.provider_item_id) == (
        sent_id,
        call_id,
        item_id,
    ):
        return tool_call
    return replace(tool_call, id=sent_id, result_id=call_id, provider_item_id=item_id)


def response_item_id(tool_call: ToolCall) -> str | None:
    """The item id a Responses call is sent with, or None to send none.

    The item id the provider gave the call. A call recorded without one (made
    before the field existed, or by the host) has an item id only when its id
    is not its call id.
    """
    return tool_call.provider_item_id if _is_id(tool_call.provider_item_id) else None


def _usable_id(value: Any) -> str:
    """An id a call or result is sent under; an empty one is no id.

    :raises PrismError: ``invalid_tool_call_id`` when it is not a non-empty string.
    """
    if not _is_id(value):
        raise PrismError.invalid_tool_call_id()
    return value


def _stored_id(value: Any) -> str | None:
    """A stored block's id: None when it has none, else a usable id.

    :raises PrismError: ``invalid_tool_call_id`` when it has one that is empty
        or not a string.
    """
    return None if value is None else _usable_id(value)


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


def _canonical_arguments(name: Any, value: Any) -> str | None:
    """Arguments as compared: :func:`arguments_key` of the mapping they decode
    to; None when unreadable."""
    probe = ToolCall("", name if isinstance(name, str) else "", ToolCall.storable_arguments(value))
    try:
        return arguments_key(probe.readable_arguments())
    except (PrismError, TypeError, ValueError):
        return None


#: The largest magnitude up to which every whole number is a float exactly.
_EXACT_FLOAT_LIMIT = 2**53


def arguments_key(arguments: Mapping[str, Any]) -> str:
    """The key two sets of decoded arguments are compared by: equal keys, the same arguments.

    Sorted JSON of the value with every whole float of magnitude at most 2^53
    written as its integer, so ``1.0`` is ``1``, ``-0.0`` is ``0`` and ``1e2``
    is ``100``. Integers are kept exactly and booleans are not numbers.

    :raises ValueError: for a number that is not finite.
    :raises TypeError: for a value JSON cannot hold.
    """
    return json.dumps(
        _whole_floats_as_integers(arguments),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _whole_floats_as_integers(value: Any) -> Any:
    """A copy of a decoded value with each whole float within 2^53 an integer.

    Read as :func:`prism.canonical.normalize` reads a value to send it: a
    dict through its ``items()``, a list or tuple through iteration; anything
    else is left for :func:`json.dumps`, which refuses what it cannot write.
    Walked with a stack, so deep input cannot overflow the call stack.
    """
    root: list[Any] = [value]
    pending: list[tuple[Any, Any]] = [(root, 0)]
    while pending:
        holder, at = pending.pop()
        item = holder[at]
        if isinstance(item, bool):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("A number that is not finite has no key.")
            if item.is_integer() and abs(item) <= _EXACT_FLOAT_LIMIT:
                holder[at] = int(item)
        elif isinstance(item, dict):
            copied = dict(item.items())
            holder[at] = copied
            pending.extend((copied, key) for key in copied)
        elif isinstance(item, (list, tuple)):
            listed = list(iter(item))
            holder[at] = listed
            pending.extend((listed, index) for index in range(len(listed)))
    return root[0]


#: How a stored entry and a call are compared by id: (the entry's id, the call's id).
_IdPass = tuple[Callable[[Mapping[str, Any]], Any], Callable[[ToolCall], Any]]


def _tie(
    tool_calls: Sequence[ToolCall],
    entries: list[tuple[int, Mapping[str, Any]]],
    arguments_key: str,
    passes: Sequence[_IdPass],
) -> dict[int, int]:
    """Per call, by its place in the message, the position of the stored entry holding it.

    An entry holds a call when a pass finds them the same id, the same tool
    name and the same arguments. Arguments that cannot be read are no arguments,
    so they are never the same as any: an entry and a call with such
    arguments tie only as the provider's own record of that call, with the
    same id, the same tool name and the same raw text. Each pass runs over
    every call, in message order, before the next; the first free entry in
    stored order is taken; an entry holds one call at most.
    """
    taken: set[int] = set()
    tied: dict[int, int] = {}
    held_arguments = {
        position: _canonical_arguments(entry.get("name"), entry.get(arguments_key))
        for position, entry in entries
    }
    for entry_id, call_id in passes:
        free: dict[tuple[str, str, str], deque[int]] = {}
        # Unusable arguments, by id, tool name and raw text.
        free_unusable: dict[tuple[str, str, str], deque[int]] = {}
        for position, entry in entries:
            key = entry_id(entry)
            if position in taken or not _is_id(key):
                continue
            name = entry.get("name")
            if not isinstance(name, str):
                continue
            held = held_arguments[position]
            if held is not None:
                free.setdefault((key, name, held), deque()).append(position)
                continue
            raw = ToolCall.storable_arguments(entry.get(arguments_key))
            if isinstance(raw, str):
                free_unusable.setdefault((key, name, raw), deque()).append(position)
        for at, tool_call in enumerate(tool_calls):
            key = call_id(tool_call)
            if at in tied or not _is_id(key):
                continue
            wanted = _canonical_arguments(tool_call.name, tool_call.arguments)
            if wanted is not None:
                positions = free.get((key, tool_call.name, wanted))
            elif isinstance(tool_call.arguments, str):
                positions = free_unusable.get((key, tool_call.name, tool_call.arguments))
            else:
                positions = None
            if positions:
                tied[at] = positions.popleft()
                taken.add(tied[at])
    return tied


def _own_call_id(tool_call: ToolCall) -> Any:
    """The call id a call is sent with: its result id, else its own id."""
    return tool_call.result_id if _is_id(tool_call.result_id) else tool_call.id


#: An Anthropic block holds a call with its id.
_BLOCK_PASSES: tuple[_IdPass, ...] = ((lambda block: block.get("id"), lambda call: call.id),)

#: A Responses item holds a call with its call id; failing that, a call with no
#: result id is held by an item whose id is the call's.
_ITEM_PASSES: tuple[_IdPass, ...] = (
    (lambda item: item.get("call_id"), _own_call_id),
    (lambda item: item.get("id"), lambda call: None if _is_id(call.result_id) else call.id),
)


def _stored_calls(
    message: AssistantMessage,
    stored: list[Mapping[str, Any]],
    form: WireForm,
    used: _Used,
    view: WireView,
    index: int,
    latest: _Answering | None,
) -> list[_Call]:
    """The ids of replayed stored content, renamed by the walk; the message is not rebuilt.

    A stored block holding a call is the call as sent, so it takes the call's
    wire ids and its results pair with it. The calls are returned in message
    order, then the blocks holding none in stored order.
    """
    renames: StoredIds = {}

    if form is WireForm.RESPONSES:
        calls = _stored_items(message, stored, used, view, index, renames)
    else:
        calls = _stored_blocks(message, stored, used, view, index, latest, renames)

    if renames:
        view.stored[index] = renames
    return calls


def _held_first(tied: dict[int, int], entries: list[tuple[int, Mapping[str, Any]]]) -> list[int]:
    """Stored positions in the order they take ids: those holding calls, in the
    calls' order, then the rest in stored order."""
    held = [tied[at] for at in sorted(tied)]
    holding = set(held)
    return held + [position for position, _entry in entries if position not in holding]


def _in_stored_slots(
    tied: dict[int, int], entries: list[tuple[int, Mapping[str, Any]]]
) -> list[int]:
    """Stored positions in the order they take ids: stored order, the slots of
    the blocks holding calls taken by those blocks in the calls' order."""
    held = iter(tied[at] for at in sorted(tied))
    holding = set(tied.values())
    return [next(held) if position in holding else position for position, _entry in entries]


def _stored_items(
    message: AssistantMessage,
    stored: list[Mapping[str, Any]],
    used: _Used,
    view: WireView,
    index: int,
    renames: StoredIds,
) -> list[_Call]:
    """Responses: the stored function_call items, then the calls no item holds."""
    items = [(p, item) for p, item in enumerate(stored) if item.get("type") == "function_call"]
    tied = _tie(message.tool_calls, items, "arguments", _ITEM_PASSES)

    by_position: dict[int, _Call] = {}
    for position in _held_first(tied, items):
        item = stored[position]
        item_id = item.get("id")
        # Usable: checked over the whole request before the walk.
        call_id = _usable_id(item.get("call_id"))
        call = _Call(
            pairs_as=item_id if _is_id(item_id) else None,
            call_id=call_id,
            name=item.get("name"),
            arguments=_canonical_arguments(item.get("name"), item.get("arguments")),
        )
        call.wire_call_id, call.wire_id = _claim_responses(used, call_id, item_id)
        fields: dict[str, str] = {}
        if call.wire_id is not None and call.wire_id != item_id:
            fields["id"] = call.wire_id
        if call.wire_call_id != item.get("call_id"):
            fields["call_id"] = call.wire_call_id
        if fields:
            renames[position] = fields
        by_position[position] = call

    # Results name a held call by the call's own id.
    for at, position in tied.items():
        if _is_id(message.tool_calls[at].id):
            by_position[position].pairs_as = message.tool_calls[at].id

    # A call no stored item holds is sent after them, never left out.
    in_order: list[_Call] = []
    appended: list[ToolCall] = []
    for at, tool_call in enumerate(message.tool_calls):
        if at in tied:
            in_order.append(by_position[tied[at]])
            continue
        call = _Call(
            pairs_as=tool_call.id if _is_id(tool_call.id) else None,
            call_id=_sendable_call_id(tool_call.result_id, tool_call.id),
            name=tool_call.name,
            arguments=_canonical_arguments(tool_call.name, tool_call.arguments),
            tool_call=tool_call,
            appended_at=(index, len(appended)),
            beside_non_object=_holds_non_object(message, WireForm.RESPONSES),
        )
        call.wire_call_id, call.wire_id = _claim_responses(
            used, call.call_id or "", response_item_id(tool_call)
        )
        appended.append(_as_sent(tool_call, call))
        in_order.append(call)
    if appended:
        view.appended[index] = appended

    held = set(tied.values())
    shared = {call.pairs_as for call in in_order if _is_id(call.pairs_as)} | {
        call.call_id for call in in_order if _is_id(call.call_id)
    }
    for p, _item in items:
        if p not in held:
            entry = by_position[p]
            entry.holds_no_call = True
            entry.takes_no_result = entry.pairs_as in shared or entry.call_id in shared
    return in_order + [by_position[p] for p, _item in items if p not in held]


def _stored_blocks(
    message: AssistantMessage,
    stored: list[Mapping[str, Any]],
    used: _Used,
    view: WireView,
    index: int,
    latest: _Answering | None,
    renames: StoredIds,
) -> list[_Call]:
    """Anthropic: the turn's calls (tool_use, *_tool_use), then the calls no block
    holds; then the results in it, which pair with this turn's calls, or with
    the latest turn's when this one has none."""
    # Every call and result block has a usable id: _refuse_unusable_stored_ids
    # checked the whole request before the walk.
    blocks = [
        (p, block)
        for p, block in enumerate(stored)
        if _is_call_block(block.get("type")) and _stored_id(block.get("id")) is not None
    ]
    # A tool call is a client call: only a tool_use block holds one.
    tied = _tie(
        message.tool_calls,
        [(p, block) for p, block in blocks if block.get("type") == "tool_use"],
        "input",
        _BLOCK_PASSES,
    )

    by_position: dict[int, _Call] = {}
    for position in _in_stored_slots(tied, blocks):
        block = stored[position]
        block_id = str(block.get("id"))
        wire_id = used.claim(block_id)
        by_position[position] = _Call(
            pairs_as=block_id,
            wire_id=wire_id,
            name=block.get("name"),
            arguments=_canonical_arguments(block.get("name"), block.get("input")),
            server=block.get("type") != "tool_use",
        )
        if wire_id != block_id:
            renames[position] = {"id": wire_id}

    # A call no stored block holds is sent after them, never left out.
    in_order: list[_Call] = []
    appended: list[ToolCall] = []
    for at, tool_call in enumerate(message.tool_calls):
        if at in tied:
            in_order.append(by_position[tied[at]])
            continue
        wire_id = used.claim(_usable_id(tool_call.id))
        in_order.append(
            _Call(
                pairs_as=tool_call.id,
                wire_id=wire_id,
                name=tool_call.name,
                arguments=_canonical_arguments(tool_call.name, tool_call.arguments),
                tool_call=tool_call,
                appended_at=(index, len(appended)),
            )
        )
        appended.append(tool_call if wire_id == tool_call.id else replace(tool_call, id=wire_id))
    if appended:
        view.appended[index] = appended

    # A call the provider runs and a client call under one id in one message:
    # no result can say which of the two it answers.
    every = [*in_order, *(by_position[p] for p, _block in blocks)]
    server_ids = {call.pairs_as for call in every if call.server and _is_id(call.pairs_as)}
    if any(not call.server and call.pairs_as in server_ids for call in every):
        raise PrismError.duplicate_tool_call_id()

    held = set(tied.values())
    shared = {call.pairs_as for call in in_order if _is_id(call.pairs_as)}
    for p, _block in blocks:
        entry = by_position[p]
        if p not in held and not entry.server:
            entry.holds_no_call = True
            if entry.pairs_as in shared:
                # A client block holding no call, with the id of a call of its
                # message: it takes no result.
                entry.takes_no_result = True
    calls = in_order + [by_position[p] for p, _block in blocks if p not in held]

    answering = _Answering(calls) if calls else _answering_message(latest)
    for position, block in enumerate(stored):
        named = block.get("tool_use_id")
        kind = block.get("type")
        named = _stored_id(named) if _is_result_block(kind) else None
        if named is None:
            continue
        same = answering.by_id(named, server=kind != "tool_result")
        if same:
            wire: str = str(answering.next_unanswered(same).wire_id)
        elif kind == "tool_result":
            # No earlier call is under its id (that is a late result, refused
            # here): it answers no call of its step or an earlier one.
            wire = used.take(named)
            used.orphaned = True
        else:
            # A server tool's result carried on past a paused turn: under
            # the id its call was last sent under.
            wire = used.latest.get(named, named)
            used.add(wire)
        if wire != named:
            renames[position] = {"tool_use_id": wire}
    return calls


def _repeated_call_ids(messages: Sequence[Message], form: WireForm) -> tuple[set[str], set[str]]:
    """The ids, and apart from them the Responses call ids, more than one call
    of the whole request has: a result naming one is compared with the call it
    pairs with, wherever the other call is.

    A Responses call with no call id is sent under its own id as its call id,
    so counts under it. A stored entry holding none of its message's tool
    calls counts as a call: by its id, and on Responses its call id.
    """
    ids: dict[str, int] = {}
    call_ids: dict[str, int] = {}

    def count(counts: dict[str, int], value: Any) -> None:
        if _is_id(value):
            counts[value] = counts.get(value, 0) + 1

    responses = form is WireForm.RESPONSES
    for message in messages:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                count(ids, call.id)
                if responses:
                    count(call_ids, _own_call_id(call))
            for entry in _unheld_stored_calls(message, form):
                count(ids, entry.get("id"))
                if responses:
                    count(call_ids, entry.get("call_id"))

    def repeated(counts: dict[str, int]) -> set[str]:
        return {value for value, n in counts.items() if n > 1}

    return repeated(ids), repeated(call_ids)


def _unheld_stored_calls(message: AssistantMessage, form: WireForm) -> list[Mapping[str, Any]]:
    """The client calls in a message's stored content that hold none of its tool
    calls, as the walk ties them."""
    stored = _stored_list(message, form)
    if stored is None:
        return []
    if form is WireForm.RESPONSES:
        entries = [(p, e) for p, e in enumerate(stored) if e.get("type") == "function_call"]
        tied = _tie(message.tool_calls, entries, "arguments", _ITEM_PASSES)
    else:
        # Every call block's id is usable: checked over the whole request first.
        entries = [(p, e) for p, e in enumerate(stored) if e.get("type") == "tool_use"]
        tied = _tie(message.tool_calls, entries, "input", _BLOCK_PASSES)
    held = set(tied.values())
    return [entry for position, entry in entries if position not in held]


def _results(
    message: ToolResultMessage, form: WireForm, used: _Used, latest: _Answering | None
) -> ToolResultMessage:
    renamed: list[ToolResult] = []
    answering = _answering_message(latest)
    for result in message.tool_results:
        renamed.append(_result(result, form, used, answering))

    if all(new is old for new, old in zip(renamed, message.tool_results, strict=True)):
        return message
    return replace(message, tool_results=renamed)


def _result(result: ToolResult, form: WireForm, used: _Used, calls: _Answering) -> ToolResult:
    named = result.tool_call_id
    by_call_id = form is WireForm.RESPONSES and _is_id(result.tool_call_result_id)
    # A Responses result names its call by call id when it has one.
    wanted = result.tool_call_result_id if by_call_id else named
    if by_call_id:
        # A result naming a call of the message must carry that call's call id.
        owners = calls.call_ids_of(named)
        if owners and wanted not in owners:
            raise PrismError.unresolved_tool_result()
    same = calls.by_call_id(wanted) if by_call_id else calls.by_id(wanted)

    if same:
        # More results than calls for this id is refused here.
        call = calls.next_unanswered(same)
        if len(same) > 1 and _contradicts(result, call):
            # Same-id results pair in order; one stating another call is ambiguous.
            raise PrismError.duplicate_tool_call_id()
        if (
            call.pairs_as in used.repeated_ids or call.call_id in used.repeated_call_ids
        ) and _states_another_call(result, call):
            # Where its id repeats anywhere in the request, another step too,
            # a result stating another call's name or arguments is ambiguous;
            # only an id one call of the whole request has leaves them unread.
            raise PrismError.duplicate_tool_call_id()
        if by_call_id and named != call.pairs_as and _names_another_tool(result, call):
            # Found only by its call id, a result stating another tool's name
            # contradicts even a lone call; a lone call's arguments are never
            # compared.
            raise PrismError.duplicate_tool_call_id()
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
    # joins USED; an id already used is a late result, and refused. Any other
    # answers no call of its step or an earlier one, and is refused last.
    every = used.call_ids_anywhere or _Claims(form)
    if form is WireForm.RESPONSES:
        # Sent under its result id, else its own id; never null.
        sendable = _sendable_call_id(result.tool_call_result_id, named)
        names_no_call = _names_no_call_anywhere(result, form, every)
        if used.continues_a_response and names_no_call and sendable in used.continued:
            # Two leading results under one call id continue no call of the
            # stored response: each names no call, refused last. Held apart
            # until then, under an id of its own, as it is never sent.
            used.orphaned = True
            return replace(result, tool_call_result_id=used.claim(sendable))
        emitted = used.take(sendable)
        if used.continues_a_response and names_no_call:
            used.continued.add(emitted)
        _orphan(used, names_no_call)
        if emitted == result.tool_call_result_id:
            return result
        return replace(result, tool_call_result_id=emitted)
    used.take(_usable_id(named))
    _orphan(used, _names_no_call_anywhere(result, form, every))
    return result


def _names_another_tool(result: ToolResult, call: _Call) -> bool:
    """Whether a result states a tool name other than its call's; no name states none."""
    name = result.tool_name
    return isinstance(name, str) and bool(name) and isinstance(call.name, str) and call.name != name


def _states_another_call(result: ToolResult, call: _Call) -> bool:
    """Whether a result states a name or arguments other than its call's.

    No name states none. Arguments claim a call only as a mapping, and an
    empty one makes no claim; any other states them, and contradicts a call
    whose own cannot be read.
    """
    if _names_another_tool(result, call):
        return True
    if not isinstance(result.args, Mapping):
        return False
    given = _canonical_arguments(result.tool_name, result.args)
    if given is None or given == "{}":
        return False
    return call.arguments is None or given != call.arguments


def _contradicts(result: ToolResult, call: _Call) -> bool:
    """Whether a result states an id, a name or arguments other than its call's.

    A result found by call id that names another call by its own id
    contradicts it. A result stating no name says nothing about the name; only
    absent arguments, or ``{}``, say nothing about the arguments, so concrete
    arguments contradict a call or stored entry whose own cannot be read.
    """
    named = result.tool_call_id
    if _is_id(named) and named not in (call.pairs_as, call.call_id):
        return True
    return _states_another_call(result, call)


def refuse_repeated_wire_ids(sent: Sequence[Any]) -> None:
    """The last check on a built message list: no id appears twice where it names one thing.

    Calls (tool_use and ``*_tool_use`` blocks, Chat Completions tool calls,
    Responses function_call items by call id and item id) share one set;
    results (tool_result and ``*_tool_result`` blocks, tool messages,
    function_call_output items) another. A Responses item whose id is its call
    id counts once.

    :raises PrismError: ``duplicate_tool_call_id``. Names no ids.
    """
    calls: set[str] = set()
    results: set[str] = set()

    def once(seen: set[str], values: Sequence[Any]) -> None:
        exact = (str.__str__(value) for value in values if _is_id(value))
        for value in dict.fromkeys(exact):
            if value in seen:
                raise PrismError.duplicate_tool_call_id()
            seen.add(value)

    for entry in sent:
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("type")
        if kind == "function_call":
            once(calls, (entry.get("call_id"), entry.get("id")))
        elif kind == "function_call_output":
            once(results, (entry.get("call_id"),))
        elif entry.get("role") == "tool":
            once(results, (entry.get("tool_call_id"),))
        tool_calls = entry.get("tool_calls")
        for call in tool_calls if isinstance(tool_calls, list) else ():
            if isinstance(call, Mapping):
                once(calls, (call.get("id"),))
        content = entry.get("content")
        for block in content if isinstance(content, list) else ():
            if not isinstance(block, Mapping):
                continue
            if _is_call_block(block.get("type")):
                once(calls, (block.get("id"),))
            elif _is_result_block(block.get("type")):
                once(results, (block.get("tool_use_id"),))
