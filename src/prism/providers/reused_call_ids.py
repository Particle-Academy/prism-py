"""Ids a request sends as given though they name no single call, kept apart while it is built."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from prism.providers.replay_guards import PairingKey, is_empty_id
from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = ["ReusedCallIds"]

#: Per pairing key: where a turn keeps the provider's own items, the type of a
#: call among them, and the keys that hold an id of a call or a result.
_STORED = {
    "id": ("content_blocks", "tool_use", ("id",)),
    "call_id": ("output_items", "function_call", ("id", "call_id")),
}
_WIRE_KEYS = {
    "tool_use": ("id",),
    "tool_result": ("tool_use_id",),
    "function_call": ("id", "call_id"),
    "function_call_output": ("call_id",),
}


@dataclass(eq=False)
class _Use:
    """One call: the ids it has, what they are renamed to, and the results it has so far."""

    names: set[str]
    new: Mapping[str, str]
    results: int = 0


@dataclass
class _Latest:
    """The latest turn that used an id: the one call of it that has the id, if one alone
    does, and whether every use before it was answered."""

    use: _Use | None
    earlier_answered: bool

    def answered(self) -> bool:
        return self.earlier_answered and self.use is not None and self.use.results == 1


class ReusedCallIds:
    """The messages of a request, each later use of an id under a name of its own.

    A server may give a call an id that an earlier step has used. Each use has its
    own result, and the id goes out unchanged. The checks of a request compare ids
    over all of it, so each later use is renamed in ``messages`` before them, and
    :meth:`restore` puts the id back into the request built.

    A result is for the latest use before it. A use is renamed only when every
    earlier one had exactly one result by then. Any other repeat keeps its id, and
    is refused as a duplicate, as is a second result for one use.

    A request that continues a stored OpenAI response may hold a result whose call only
    the server has. That call is answered, so a later call under its id is a later use.

    An id made only of invisible characters that a call is paired by is named the same
    way, so it goes out as it was stored. Where the conversation holds several calls with
    an empty or invisible id and one of them has no result, none is named: a result could
    be read under the wrong one, and the request is refused.

    With ``lone_empty_id``, the only call of the conversation whose id is the empty
    string is named too while the request is built, and so is its result, so both go
    out with the empty id they have. Its result must be the only one with that id and
    stand directly after its turn. Otherwise the empty id is left, and refused.
    """

    def __init__(
        self,
        messages: Sequence[Message],
        paired_by: PairingKey,
        *,
        lone_empty_id: bool = False,
    ) -> None:
        self._paired_by = paired_by
        self._originals: dict[str, str] = {}
        self._uses: dict[str, int] = {}
        self._taken = {
            name
            for message in messages
            for item in _calls_or_results(message)
            for name in self._names(item)
        } | {name for message in messages for name in self._stored_names(message)}
        self.messages = self._apart(self._with_invisible_ids_named(messages))
        if lone_empty_id:
            self._name_lone_empty_id()

    def _names(self, item: ToolCall | ToolResult) -> set[str]:
        own, second = (
            (item.id, item.result_id)
            if isinstance(item, ToolCall)
            else (item.tool_call_id, item.tool_call_result_id)
        )
        return {
            name
            for name in (own, second if self._paired_by == "call_id" else None)
            if isinstance(name, str) and not is_empty_id(name)
        }

    def _stored_calls(self, message: Message) -> list[Mapping[str, Any]]:
        field, kind, _ = _STORED[self._paired_by]
        if not isinstance(message, AssistantMessage):
            return []
        held = message.additional_content.get(field)
        items = held if isinstance(held, list) else []
        return [item for item in items if isinstance(item, Mapping) and item.get("type") == kind]

    def _stored_names(self, message: Message) -> set[str]:
        keys = _STORED[self._paired_by][2]
        found = [item.get(key) for item in self._stored_calls(message) for key in keys]
        return {name for name in found if isinstance(name, str) and not is_empty_id(name)}

    def _pairing_id(self, item: ToolCall | ToolResult) -> str | None:
        """The id a call and its result are paired by, if it is text."""
        own, second = (
            (item.id, item.result_id)
            if isinstance(item, ToolCall)
            else (item.tool_call_id, item.tool_call_result_id)
        )
        chosen: Any = own if self._paired_by == "id" or second is None else second
        return chosen if isinstance(chosen, str) else None

    def _with_invisible_ids_named(self, messages: Sequence[Message]) -> Sequence[Message]:
        calls = [
            (at, name)
            for at, message in enumerate(messages)
            if isinstance(message, AssistantMessage)
            for call in _calls_or_results(message)
            if (name := self._pairing_id(call)) is not None and is_empty_id(name)
        ]
        invisible = {name for _, name in calls if name != ""}
        if not invisible:
            return messages
        answered_at = {
            self._pairing_id(result): at
            for at, message in enumerate(messages)
            if isinstance(message, ToolResultMessage)
            for result in _calls_or_results(message)
        }
        if len(calls) > 1 and any(answered_at.get(name, -1) < at for at, name in calls):
            return messages
        new = {name: self._new_name(name) for name in sorted(invisible)}
        named: list[Message] = []
        for message in messages:
            if isinstance(message, AssistantMessage):
                message = self._renamed_turn(message, new)
            elif isinstance(message, ToolResultMessage):
                results = [
                    _renamed_result(result, new) if isinstance(result, ToolResult) else result
                    for result in message.tool_results
                ]
                message = replace(message, tool_results=results)
            named.append(message)
        return named

    def _apart(self, messages: Sequence[Message]) -> list[Message]:
        apart = list(messages)
        latest: dict[str, _Latest] = {}
        answered_elsewhere: set[str] = set()
        for at, message in enumerate(messages):
            if isinstance(message, ToolResultMessage):
                if self._paired_by == "call_id":
                    for result in _calls_or_results(message):
                        names = self._names(result)
                        if latest.keys().isdisjoint(names):
                            answered_elsewhere |= names
                apart[at] = self._with_its_uses(message, latest)
            if not isinstance(message, AssistantMessage):
                continue
            calls = [self._names(call) for call in _calls_or_results(message)]
            used = self._stored_names(message).union(*calls)
            closed = {
                name
                for name in used
                if (latest[name].answered() if name in latest else name in answered_elsewhere)
            }
            new = {name: self._new_name(name) for name in sorted(closed)}
            if new:
                apart[at] = self._renamed_turn(message, new)
            by_name: dict[str, list[_Use]] = {}
            for names in calls:
                use = _Use(names, new)
                for name in names:
                    by_name.setdefault(name, []).append(use)
            for name in used:
                owners = by_name.get(name, [])
                latest[name] = _Latest(
                    owners[0] if len(owners) == 1 else None, name not in latest or name in closed
                )
        return apart

    def _with_its_uses(self, message: ToolResultMessage, latest: Mapping[str, _Latest]) -> Message:
        """The results of a message, each under the ids of the call it is for."""
        results = []
        for result in message.tool_results:
            names = self._names(result) if isinstance(result, ToolResult) else set()
            found = {
                id(each.use): each.use
                for name in names
                if (each := latest.get(name)) is not None and each.use is not None
            }
            for use in found.values():
                use.results += 1
            # A result that names two calls is left as it is, for the checks to refuse.
            new = next(iter(found.values())).new if len(found) == 1 else {}
            results.append(_renamed_result(result, new) if new else result)
        return replace(message, tool_results=results)

    def _name_lone_empty_id(self) -> None:
        """Name the one call and the one result that have the empty id, where nothing else does."""
        places = [
            (at, item)
            for at, message in enumerate(self.messages)
            for item in _calls_or_results(message)
            if isinstance(own := _own_id(item), str) and is_empty_id(own)
        ]
        if [_own_id(item) for _, item in places] != ["", ""]:
            return
        (turn, call), (answer, result) = places
        if not isinstance(call, ToolCall) or not isinstance(result, ToolResult):
            return
        if any(not isinstance(m, ToolResultMessage) for m in self.messages[turn + 1 : answer + 1]):
            return
        new = self._new_name("")
        asked, given = self.messages[turn], self.messages[answer]
        if isinstance(asked, AssistantMessage) and isinstance(given, ToolResultMessage):
            named = [replace(each, id=new) if each is call else each for each in asked.tool_calls]
            self.messages[turn] = replace(asked, tool_calls=named)
            answers = [
                replace(each, tool_call_id=new) if each is result else each
                for each in given.tool_results
            ]
            self.messages[answer] = replace(given, tool_results=answers)

    def _new_name(self, name: str) -> str:
        new = name
        while new in self._taken or new == name:
            self._uses[name] = self._uses.get(name, 1) + 1
            new = f"{name}#{self._uses[name]}"
        self._taken.add(new)
        # A use named twice goes out under the id it came with.
        self._originals[new] = self._originals.get(name, name)
        return new

    def _renamed_turn(self, message: AssistantMessage, new: Mapping[str, str]) -> AssistantMessage:
        calls = [
            replace(call, id=_new(call.id, new), result_id=_new(call.result_id, new))
            if isinstance(call, ToolCall)
            else call
            for call in message.tool_calls
        ]
        field, _, keys = _STORED[self._paired_by]
        content = message.additional_content
        if own := {id(item) for item in self._stored_calls(message)}:
            items = [_with(item, keys, new) if id(item) in own else item for item in content[field]]
            content = {**content, field: items}
        return replace(message, tool_calls=calls, additional_content=content)

    def restore(self, built: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The items or messages built, every id as it was given."""
        if not self._originals:
            return built
        out = []
        for item in built:
            blocks = item.get("content")
            if isinstance(blocks, list) and self._paired_by == "id":
                out.append({**item, "content": [self._restored(block) for block in blocks]})
            else:
                out.append(self._restored(item))
        return out

    def _restored(self, item: Any) -> Any:
        kind = item.get("type") if isinstance(item, Mapping) else None
        keys = _WIRE_KEYS.get(kind, ()) if isinstance(kind, str) else ()
        return _with(item, keys, self._originals) if keys else item


def _calls_or_results(message: Message) -> list[Any]:
    if isinstance(message, AssistantMessage):
        return [call for call in message.tool_calls if isinstance(call, ToolCall)]
    if isinstance(message, ToolResultMessage):
        return [result for result in message.tool_results if isinstance(result, ToolResult)]
    return []


def _own_id(item: ToolCall | ToolResult) -> Any:
    return item.id if isinstance(item, ToolCall) else item.tool_call_id


def _renamed_result(result: ToolResult, new: Mapping[str, str]) -> ToolResult:
    return replace(
        result,
        tool_call_id=_new(result.tool_call_id, new),
        tool_call_result_id=_new(result.tool_call_result_id, new),
    )


def _new(name: Any, new: Mapping[str, str]) -> Any:
    return new.get(name, name) if isinstance(name, str) else name


def _with(item: Mapping[str, Any], keys: Sequence[str], new: Mapping[str, str]) -> dict[str, Any]:
    return {key: _new(value, new) if key in keys else value for key, value in item.items()}
