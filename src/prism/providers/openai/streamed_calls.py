"""The function calls of one Responses stream, each once, with its arguments."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from prism import canonical
from prism.errors import PrismError
from prism.providers.openai.maps import refuse_unclear_item
from prism.providers.replay_guards import refuse_another_spelling
from prism.streaming.shape import StreamShapeError
from prism.value_objects.tool_call import ToolCall

__all__ = ["ARGUMENT_EVENTS", "StreamedCalls"]

#: The events that give a call's arguments, and the field each gives them in.
ARGUMENT_EVENTS = {
    "response.function_call_arguments.delta": "delta",
    "response.function_call_arguments.done": "arguments",
}


@dataclass
class _Arguments:
    """What the events say one call's arguments are: in pieces, and whole."""

    #: Each with its number in the stream: an event may name its call in another way
    #: than the one before it.
    pieces: list[tuple[int, str]] = field(default_factory=list)
    whole: list[Any] = field(default_factory=list)

    def add(self, other: _Arguments) -> None:
        self.pieces += other.pieces
        self.whole += other.whole

    def agreed(self) -> Any:
        """The first form that says something; ``None`` when none does.

        :raises StreamShapeError: when another form reads as other arguments
        """
        joined = "".join(text for _, text in sorted(self.pieces))
        forms = [form for form in (joined, *self.whole) if form not in (None, "")]
        if len({_read(form) for form in forms}) > 1:
            raise StreamShapeError("The stream gave one tool call different arguments.")
        return forms[0] if forms else None

    def says_something(self) -> bool:
        texts = [text for _, text in self.pieces]
        return any(form not in (None, "") for form in (*texts, *self.whole))


#: Which call an event names: by its item id, its place in the output, its call_id.
_Named = tuple[str | None, int | None, str | None]


@dataclass
class _Call:
    payload: Mapping[str, Any]
    index: int | None
    told: _Arguments = field(init=False)

    def __post_init__(self) -> None:
        self.told = _Arguments(whole=[self.payload["item"].get("arguments")])

    def text(self, key: str) -> str:
        value = self.payload["item"].get(key)
        return value if isinstance(value, str) else ""

    def place(self) -> int | None:
        """The place the stream gave it. That of a listed one is none."""
        return _whole_number(self.payload.get("output_index"))

    def known_as(self) -> list[tuple[str, Any]]:
        return [(key, self.text(key)) for key in ("id", "call_id")] + [("place", self.place())]


#: What makes a listed call a given one, in this order. A server may list other
#: ids than it streamed.
_SAME: tuple[Callable[[_Call], Any], ...] = (
    lambda call: call.text("id"),
    lambda call: call.text("call_id"),
    lambda call: (call.text("name"), _read(call.told.agreed())),
)


class StreamedCalls:
    def __init__(self) -> None:
        #: The ``output_item.done`` events that hold a call.
        self.given: list[Mapping[str, Any]] = []
        self._told: dict[_Named, _Arguments] = {}
        #: What an opened item holds itself: only for a call nothing else gives arguments.
        self._begun: dict[_Named, _Arguments] = {}
        self._events = 0
        self._opened = 0
        #: The item ids of messages, reasoning and other tools.
        self._other_ids: set[Any] = set()
        #: The names of the calls opened under an item id, or at a place.
        self._names: dict[tuple[str, Any], set[str]] = {}
        #: The call_ids opened under an item id, each with its places; and the places alone.
        self._items: dict[str, dict[str | None, set[int | None]]] = {}
        self._at: set[tuple[str | None, int | None]] = set()
        #: The number of the opened call that has an item id, a call_id or a place.
        self._opened_as: dict[tuple[str, Any], int] = {}
        #: The call_ids and names opened under an item id, and at a place in the output.
        self._call_ids: dict[tuple[str, Any], set[tuple[str | None, str]]] = {}

    def record(self, payload: Mapping[str, Any]) -> None:
        """Keep the arguments this event gives, and count the call it opens."""
        self._events += 1
        item = payload.get("item")
        if isinstance(item, Mapping) and item.get("type") != "function_call":
            if isinstance(item.get("id"), str) and item["id"]:
                self._other_ids.add(item["id"])
        if payload.get("type") == "response.output_item.added":
            self._open(payload.get("item"), _whole_number(payload.get("output_index")))
        named = ARGUMENT_EVENTS.get(str(payload.get("type")))
        if named is None:
            return
        refuse_another_spelling(payload, ("item_id", "output_index", named))
        item_id, index, value = (payload.get(key) for key in ("item_id", "output_index", named))
        call_id = payload.get("call_id")
        place = (
            item_id if isinstance(item_id, str) else None,
            _whole_number(index),
            call_id if isinstance(call_id, str) and call_id else None,
        )
        told = self._told.setdefault(place, _Arguments())
        if named == "arguments":
            told.whole.append(value)
        elif isinstance(value, str):
            told.pieces.append((self._events, value))
        elif value is not None:  # A piece that is no text cannot be read.
            told.whole.append("]")

    def told_of_any(self) -> bool:
        """Whether the stream gave a call, opened one, or gave arguments for one."""
        return bool(self.given or self._opened or self._told)

    def _open(self, item: Any, place: int | None) -> None:
        """One opening may be sent twice: with the same item id, call_id or place it is one."""
        if not isinstance(item, Mapping) or item.get("type") != "function_call":
            return
        ids = [(key, item[key]) for key in ("id", "call_id") if isinstance(item.get(key), str)]
        known_as = [each for each in (*ids, ("place", place)) if each[1] not in ("", None)]
        name = item.get("name")
        opening = dict(ids).get("call_id") or None, name if isinstance(name, str) else ""
        for known in known_as:
            self._call_ids.setdefault(known, set()).add(opening)
        known_as = known_as or [("nothing", None)]
        number = self._opening(known_as)
        if number is None:
            number, self._opened = self._opened, self._opened + 1
        for known in known_as:
            self._opened_as.setdefault(known, number)
            self._names.setdefault(known, set()).add(opening[1])
        item_id = dict(ids).get("id") or None
        if item_id is not None:
            self._items.setdefault(item_id, {}).setdefault(opening[0], set()).add(place)
            self._at.add((item_id, place))
        if _read(item.get("arguments")) != _read(None):
            begun = self._begun.setdefault((item_id, place, opening[0]), _Arguments())
            begun.whole.append(item["arguments"])

    def _opening(self, known_as: Iterable[tuple[str, Any]]) -> int | None:
        return next((self._opened_as[each] for each in known_as if each in self._opened_as), None)

    def _placed(self) -> set[int]:
        return {number for (key, _), number in self._opened_as.items() if key == "place"}

    def _left_open(self, calls: list[_Call], agreed: list[Any]) -> bool:
        """Whether an opened call is not among these. Each of these is one opened call: the
        one with its id, else at its place. Else the arguments sent for the opened call
        tell, when the stream gave neither a place, or this one is only listed."""
        found = [self._opening(call.known_as()) for call in calls]
        others = Counter(
            (at >= len(self.given), _read(agreed[at]))
            for at, number in enumerate(found)
            if number is None and agreed[at] is not None
            if at >= len(self.given) or calls[at].index is None
        )
        sent: dict[int | None, _Arguments] = {}
        for (item_id, index, _), told in self._told.items():
            number = self._opening([("id", item_id), ("place", index)])
            sent.setdefault(number, _Arguments()).add(told)
        placed = self._placed()
        for number in set(range(self._opened)).difference(found):
            arguments = sent[number].agreed() if number in sent else None
            same = [(listed, _read(arguments)) for listed in (number in placed, True)]
            fits = next((each for each in same if arguments is not None and others[each]), None)
            if fits is None:
                return True
            others[fits] -= 1
        return False

    def _was_opened(self, call: _Call) -> bool:
        """Whether this call was opened under its item id, and not only another one was."""
        item_id, call_id, place = call.text("id"), call.text("call_id"), call.place()
        under = self._items.get(item_id, {})
        same = not call_id or None in under or call_id in under
        return bool(under) and (same or (place is not None and (item_id, place) in self._at))

    def _dropped(self, calls: list[_Call]) -> dict[str, tuple[set[str], set[int | None]]]:
        """The call_ids and places of calls opened under the item id of one of these,
        and not among them."""
        given = {call.text("call_id") for call in calls}
        blank = {call.text("id") for call in calls if not call.text("call_id")}
        stands = {
            (call.text("id"), call.place())
            for call in calls
            if call.text("call_id") not in self._items.get(call.text("id"), {})
        }
        dropped: dict[str, tuple[set[str], set[int | None]]] = {}
        for item_id in {call.text("id") for call in calls} - blank:
            for call_id, places in self._items.get(item_id, {}).items():
                known = {(item_id, place) for place in places if place is not None}
                if call_id and call_id not in given and not known & stands:
                    call_ids, all_places = dropped.setdefault(item_id, (set(), set()))
                    call_ids.add(call_id)
                    all_places |= places
        return dropped

    def _lost(
        self, homeless: list[tuple[tuple[str, Any] | None, _Arguments]], bare: list[_Call]
    ) -> bool:
        """Whether a reply that stopped sent arguments that one of these calls, which have
        none, may lack: those of no opened call, or of an opened one it may be."""
        bare = [call for call in bare if not self._was_opened(call)]
        numbers = [self._opening(call.known_as()[1:]) for call in bare]
        others = [call for call, number in zip(bare, numbers, strict=True) if number is None]
        anywhere = {call.text("name") for call in others}
        unplaced = {call.text("name") for call in others if call.place() is None}
        for known, told in homeless:
            if _read(told.agreed()) == _read(None):
                continue
            if known is None or self._opened_as[known] in numbers:
                return True
            placed = known[0] == "place" or (known[1], None) not in self._at
            names, own = unplaced if placed else anywhere, self._names[known]
            if names & {"", *own} or (names and "" in own):
                return True
        return False

    def _call(self, payload: Mapping[str, Any], place: int | None) -> _Call:
        """The call this event finishes. One without a call_id has that of the call opened
        under its item id, else at its place, where only one was, and under no other name."""
        call = _Call(payload, place)
        if payload["item"].get("call_id") is None:
            for finished in (("id", call.text("id")), ("place", place)):
                opened = self._call_ids.get(finished, set())
                call_id, name = min(opened) if len(opened) == 1 else (None, "")
                if call_id and name in ("", call.text("name")):
                    item = {**payload["item"], "call_id": call_id}
                    return _Call({**payload, "item": item}, place)
        return call

    def complete(self, output: Any, *, stopped: bool = False) -> list[dict[str, Any]]:
        """The events of the calls to hand over, given the output the response lists.

        A reply that ``stopped``, because the model declined or at the token limit,
        may leave a call unfinished: that one is left out.

        A call keeps the ids it was streamed under. One that is only listed comes
        after the others. ``output_index`` is its place in the output, or None.

        :raises StreamShapeError: when calls are left on both sides, more were opened
            than there are, or the stream does not say what the name or the arguments
            of a call are
        """
        given = [self._call(each, _whole_number(each.get("output_index"))) for each in self.given]
        listed = []
        for index, item in enumerate(output if isinstance(output, list) else []):
            if isinstance(item, Mapping) and item.get("type") == "function_call":
                refuse_unclear_item(item)
                payload = {"type": "response.output_item.done", "item": item}
                listed.append(self._call(payload, index))
        homeless = self._give_arguments(self._told, stopped, given, listed)

        calls = list(given)
        for same in _SAME:
            waiting: dict[Any, list[_Call]] = {}
            for call in given:
                waiting.setdefault(same(call), []).append(call)
            rest = []
            for call in listed:
                key = same(call)
                if key and waiting.get(key):
                    found = waiting[key].pop()
                    if call.text("name") not in ("", found.text("name")):
                        raise StreamShapeError("The stream gave one tool call different names.")
                    found.told.add(call.told)
                else:
                    rest.append(call)
            given, listed = [call for left in waiting.values() for call in left], rest
        if given and listed:
            raise StreamShapeError("The response lists other tool calls than it streamed.")

        calls += listed
        if any(call.told.agreed() is None for call in calls):
            homeless += self._give_arguments(self._begun, stopped, calls)
        agreed = [call.told.agreed() for call in calls]
        if not stopped and self._left_open(calls, agreed):
            raise StreamShapeError("The stream did not finish a tool call it opened.")
        # Those that fit no call may be the ones a call without arguments lacks.
        bare = [call for call, arguments in zip(calls, agreed, strict=True) if arguments is None]
        known = {_read(None), *(() if bare else map(_read, agreed))}
        if stopped:
            lost = bool(bare) and self._lost(homeless, bare)
        else:
            sent: dict[Any, _Arguments] = {}
            for at, (key, told) in enumerate(homeless):
                sent.setdefault(key or at, _Arguments()).add(told)
            lost = any(_read(told.agreed()) not in known for told in sent.values())
        if lost:
            raise StreamShapeError("The stream gave arguments for no tool call it named.")
        return [
            {
                **call.payload,
                "output_index": call.index,
                "item": {**call.payload["item"], "arguments": arguments},
            }
            for call, arguments in zip(calls, agreed, strict=True)
        ]

    def _give_arguments(
        self, said: Mapping[_Named, _Arguments], stopped: bool, *sides: list[_Call]
    ) -> list[tuple[tuple[str, Any] | None, _Arguments]]:
        """Give each call what was ``said`` of it: by its item id, else by that of the
        opened call it is, else by its place in the output. What an opened item holds is
        for a call without arguments. Returns what fits no call, with what the opened call
        it is for is known as.

        :raises StreamShapeError: for arguments that name two calls, a call and a place
            where it is not, an item that is no call, or one of two that share an item id
            and not which
        """
        dropped = self._dropped([call for side in sides for call in side])
        ids: dict[str | None, _Call] = {}
        places: dict[Any, _Call | None] = {}
        numbers: dict[int | None, _Call | None] = {}
        standing: dict[int | None, set[int | None]] = {}
        given_ids = {call.text("call_id") for side in sides for call in side}
        #: The places known for an item id, and for the number of an opened call.
        homes: dict[Any, set[int]] = {}
        for (key, value), at in self._opened_as.items():
            if key == "place":
                homes.setdefault(at, set()).add(value)
        for opened_id, place in self._at:
            if place is not None:
                homes.setdefault(opened_id, set()).add(place)
        opened_ids = {key: {each for each, _ in told} for key, told in self._call_ids.items()}
        for calls in sides:
            here: dict[Any, _Call | None] = {}
            opened: dict[int | None, _Call | None] = {}
            for call in calls:
                ids.setdefault(call.text("id") or None, call)
                here[call.index] = None if call.index in here else call
                by_id, *others = call.known_as()
                # One that has the item id of an opened call has no other's arguments.
                number = None if by_id in self._opened_as else self._opening(others)
                opened[number] = None if number in opened else call
                standing.setdefault(others[-1][1], set()).add(number)
                place = call.place()
                if place is not None:
                    homes.setdefault(by_id[1], set()).add(place)
            places = {**here, **places}
            numbers = {**opened, **numbers}
        ids.pop(None, None)
        places.pop(None, None)
        numbers.pop(None, None)
        standing.pop(None, None)
        another = StreamShapeError("The stream gave a tool call's arguments to another.")
        homeless: list[tuple[tuple[str, Any] | None, _Arguments]] = []
        for (item_id, index, call_id), told in said.items():
            number = self._opening([("id", item_id)])
            found, left = ids.get(item_id), dropped.get(item_id or "")
            by_item = number is not None or found is not None
            taken = index in standing or ("place", index) in self._opened_as
            own = (item_id, index) in self._at
            if left is not None and found is not None and told.says_something():
                # The item id is that of a dropped call too: only its place can tell.
                call_ids, theirs = left
                own, its = index in theirs, found.place()
                unclear = index is None or its is None or None in theirs or own == (index == its)
                if call_id is not None and (call_id in call_ids) != own:
                    unclear = True
                if not stopped or unclear:
                    raise another
                found = None if own else found
            elif found is None:
                found = places.get(index) if number is None else numbers.get(number)
            if not by_item and item_id in self._other_ids and told.says_something():
                if taken or index in places:
                    raise another
            if by_item and found and index is not None and told.says_something():
                same = self._opening([("id", item_id), *found.known_as()[:2]])
                home = [each for each in (homes.get(item_id), homes.get(same)) if each]
                known_place = found.place()
                if index != known_place and not any(index in each for each in home):
                    # Where no place of its call is known, one that stands there is another.
                    if home or known_place is not None or taken:
                        raise another
            under = self._items.get(item_id or "", {})
            if call_id is not None and (under or found) and not (call_id in under or None in under):
                if found is None or found.text("call_id") not in ("", call_id):
                    raise another
            if found is None:
                if number is not None and number not in standing.get(index, {number}):
                    if not (stopped and own):
                        raise another
                keys: tuple[tuple[str, Any], ...] = (("id", item_id), ("place", index))
                known = next((key for key in keys if key in self._opened_as), None)
                if stopped and call_id is not None and told.says_something():
                    openings = opened_ids[known] if known else {None}
                    if call_id in given_ids or not (call_id in openings or None in openings):
                        raise another
                homeless.append((known, told))
            elif said is self._told or found.told.agreed() is None:
                found.told.add(told)
        return homeless


def _whole_number(value: Any) -> int | None:
    """A place in the output as sent, 1.0 as 1. Any other value names no place."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    return value if type(value) is int else None


def _read(arguments: Any) -> str:
    """The arguments as they are read, to compare: object keys in any order."""
    call = ToolCall("", "", ToolCall.storable_arguments(arguments))
    try:
        read = canonical.normalize(call.decoded_arguments())
        return json.dumps(read, sort_keys=True, allow_nan=False)
    except (PrismError, TypeError, ValueError, RecursionError):
        return f"unreadable {call.arguments!r}"
