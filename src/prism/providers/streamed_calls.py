"""The tool calls of a Chat Completions or Mistral stream, joined from their pieces."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from prism._php import data_get
from prism.enums import FinishReason
from prism.providers.replay_guards import (
    close_received_calls,
    is_empty_id,
    received_tool_name,
    refuse_another_spelling,
    refuse_calls_sharing_an_id,
    refuse_unclear_calls,
)
from prism.streaming.shape import StreamShapeError
from prism.value_objects.tool_call import ToolCall

__all__ = ["StreamedCalls", "choice_and_delta"]


def choice_and_delta(chunk: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The choice this stream is read from, and its delta: the one with index 0 or
    without an index. Any other is another reply. None when the chunk holds none.

    :raises StreamShapeError: for something that is there and cannot be read
    :raises PrismError: ``unreplayable_stored_content`` for an unclear key
    """
    refuse_another_spelling(chunk, ("choices",))
    choices = [choice for choice in _list(chunk.get("choices")) if _is_the_first(choice)]
    if not choices:
        return None
    if len(choices) > 1:
        raise _no_one_call()
    refuse_another_spelling(choices[0], ("delta",))
    return choices[0], _object(choices[0].get("delta"))


class StreamedCalls:
    """A piece is for the call its index names, or, with no index, the call whose
    id it carries. A piece with neither is unmarked. Alone in its chunk it is for
    the last call, if the last chunk was for one. Any other starts a call when it
    names a tool.

    A piece that fits no one call fails the stream, as joining it could run a call
    on the arguments of another, or on a part of its own:

    - an unmarked one, named or not, when the last chunk to start any calls
      started several: servers do not all keep their order;
    - one that names another tool than its call, or starts a call where one is
      open;
    - one that carries an id its call does not have;
    - one that starts a call that could be an open one, sent again with an index
      or an id that one lacks, or without one it has.

    ``last_copy``: a server can send a whole call again, and the last copy is the call.
    """

    def __init__(self, *, last_copy: bool = False) -> None:
        self._last_copy = last_copy
        #: In the order they started, by index, or by a key no index equals.
        self._calls: dict[Any, dict[str, str]] = {}
        #: The first of them with each id.
        self._by_id: dict[str, Any] = {}
        #: The place of each in the order they started.
        self._place: dict[Any, int] = {}
        #: How many there are, by what marks them, alone and with their name.
        self._marked: Counter[str | tuple[str, str]] = Counter()
        #: Those the last chunk to start any started.
        self._opened: list[Any] = []
        #: Those the last chunk that held pieces was for, in the order it named them.
        self._touched: list[Any] = []

    def add(self, delta: Mapping[str, Any]) -> None:
        """Join one chunk's pieces. A call keeps the first id and name it is given.

        :raises StreamShapeError: for a piece that fits no one call
        :raises PrismError: ``unreplayable_stored_content`` for one with an unclear key
        """
        refuse_unclear_calls(delta, "index")
        pieces = _list(delta.get("tool_calls"))
        if not all(isinstance(piece, dict) for piece in pieces):
            raise _no_one_call()
        for piece in pieces:
            _object(piece.get("function"))
            if not isinstance(piece.get("id"), str | None):
                raise _no_one_call()
        pieces = [{**piece, "index": _index(piece.get("index"))} for piece in pieces]
        if not pieces:
            return
        if len(self._opened) > 1 and any(map(_unmarked, pieces)):
            raise _no_one_call()
        alone = len(pieces) == len(self._touched) == 1
        opened: list[Any] = []
        joined: dict[Any, None] = {}
        for piece in pieces:
            call_id = _string(piece.get("id"))
            name = _string(data_get(piece, "function.name"))
            index = piece.get("index")
            if _number(index) is not None:
                key = index
            elif _unmarked(piece):
                key = self._touched[0] if alone else self._new(name)
            else:
                key = self._by_id[call_id] if call_id in self._by_id else self._new(name)
            if key not in self._calls and self._may_be_open(key, call_id, name):
                raise _no_one_call()
            call = self._calls.get(key, {"id": "", "name": "", "args": ""})
            # A piece with an id is a piece of its call only if the call has that
            # id, with or without a name. A piece with no id continues by its index.
            another = key in self._calls and not (is_empty_id(call_id) or call_id == call["id"])
            if another or (name and (key in joined or call["name"] not in ("", name))):
                raise _no_one_call()
            arguments = data_get(piece, "function.arguments")
            again = self._last_copy and name and not is_empty_id(call_id)
            if again and _follows_a_whole_call(call["args"], arguments):
                call["args"] = ""
            if key in self._calls:
                self._count(key, call, -1)
            else:
                self._place[key] = len(self._place)
                opened.append(key)
            self._calls[key] = call = {
                "id": call_id if is_empty_id(call["id"]) and call_id else call["id"],
                "name": call["name"] or name,
                "args": ToolCall.append_argument_fragment(call["args"], arguments),
            }
            self._count(key, call, 1)
            first = self._by_id.setdefault(call["id"], key)
            if self._place[key] < self._place[first]:
                self._by_id[call["id"]] = key
            joined[key] = None
        if opened:
            self._opened = opened
        self._touched = list(joined)

    def _may_be_open(self, key: Any, call_id: str, name: str) -> bool:
        """Whether a new call could be an open one that is marked differently.

        It differs in whether it has an index, or, when neither has an index,
        in whether it has an id. Two different indexes are two calls.
        """
        others = {"index", "id", "neither"} - {_mark(key, call_id)}
        fitting = [(mark, its) for mark in others for its in ("", name)] if name else others
        return any(self._marked[which] > 0 for which in fitting)

    def _count(self, key: Any, call: dict[str, str], by: int) -> None:
        mark = _mark(key, call["id"])
        self._marked[mark] += by
        self._marked[mark, call["name"]] += by

    def _new(self, name: str) -> Any:
        """A call with no index. Only the first of a reply may start without a name."""
        if self._calls and not name:
            raise _no_one_call()
        return ("no index", len(self._calls))

    def received(
        self, finish_reason: FinishReason, ids: Callable[[Sequence[str]], Sequence[str]]
    ) -> list[ToolCall]:
        """The calls, once the reply is over. ``ids`` gives the id each is known by.

        :raises PrismError: ``duplicate_tool_call_id`` when two of the calls
            share an id, ``invalid_tool_call_id`` when one names no tool
        """
        received = [call["id"] for call in self._calls.values()]
        refuse_calls_sharing_an_id(received)
        calls = [
            ToolCall(call_id, received_tool_name(call["name"]), call["args"])
            for call, call_id in zip(self._calls.values(), ids(received), strict=True)
        ]
        return close_received_calls(calls, finish_reason)


def _follows_a_whole_call(held: str, added: Any) -> bool:
    """Whether another object begins after arguments that are a whole JSON object."""
    if not isinstance(added, str) or not added.lstrip().startswith("{"):
        return False
    held = held.strip()
    whole = held.startswith("{") and held.endswith("}")
    return whole and not ToolCall("", "", held).has_malformed_arguments()


def _no_one_call() -> StreamShapeError:
    return StreamShapeError("The stream sent a piece of a tool call that does not fit one call.")


def _index(value: Any) -> int | None:
    """The index of a piece: a whole number from 0, None when it has none."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        raise _no_one_call()
    # Above this a float no longer holds every whole number.
    if isinstance(value, float) and (value % 1 or value > 2**53 - 1):
        raise _no_one_call()
    return int(value)


def _is_the_first(choice: Any) -> bool:
    """Whether the index of a choice is 0 or missing. One that is no whole number tells nothing."""
    refuse_another_spelling(choice, ("index",))
    index = choice.get("index", 0) if isinstance(choice, dict) else ""
    if index is None:
        return True
    if isinstance(index, bool) or not isinstance(index, int | float) or index % 1:
        raise _no_one_call()
    return index == 0


def _list(value: Any) -> list[Any]:
    """A list, or nothing. Anything else could hold a piece that would be lost."""
    if isinstance(value, list):
        return value
    if value is not None and value not in ("", {}):
        raise _no_one_call()
    return []


def _object(value: Any) -> dict[str, Any]:
    """An object, or nothing, as in :func:`_list`."""
    if isinstance(value, dict):
        return value
    if value is not None and value not in ("", []):
        raise _no_one_call()
    return {}


def _mark(key: Any, call_id: str) -> str:
    """What marks a call: its index, else its id, else neither."""
    if _number(key) is not None:
        return "index"
    return "neither" if is_empty_id(call_id) else "id"


def _unmarked(piece: dict[str, Any]) -> bool:
    return _number(piece.get("index")) is None and is_empty_id(_string(piece.get("id")))


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _number(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
