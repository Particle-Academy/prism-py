"""The conversation as a provider can be sent it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = ["replayable_messages", "results_in_call_order"]


def replayable_messages(messages: Sequence[Message]) -> list[Message]:
    """Replace unusable arguments on every tool call a later message answered.

    A tool call whose arguments could not be parsed cannot go back as written,
    and a provider requires the call beside its result. Once answered, the error
    is on record and the call is sent with no arguments. A call nobody answered
    is left alone, so that mapping it still fails with
    ``malformed_tool_call_arguments``.
    """
    replayable = list(messages)
    answered: set[str] = set()

    for index in range(len(replayable) - 1, -1, -1):
        message = replayable[index]

        if isinstance(message, ToolResultMessage):
            # An empty id is no id: it answers nothing.
            answered.update(
                result.tool_call_id for result in message.tool_results if result.tool_call_id != ""
            )
            continue

        if not isinstance(message, AssistantMessage) or not answered:
            continue

        calls = [
            call.without_malformed_arguments() if call.id in answered else call
            for call in message.tool_calls
        ]

        if any(new is not old for new, old in zip(calls, message.tool_calls, strict=True)):
            replayable[index] = replace(message, tool_calls=calls)

    return replayable


def results_in_call_order(messages: Sequence[Message]) -> list[Message]:
    """Each step's results in the order of its calls, when every result is placed.

    A step is one assistant message's calls and every tool-result message after
    it, up to the next assistant message carrying calls. Its results are placed
    together, across all of those messages: a result goes to the step's only
    call with its id. Where the id repeats in the step, results and calls are
    grouped by id and tool name as stored, and the results of a group fill its
    calls in row order. A result cannot be placed when its id repeats and it
    has no name, when no call has its id, or when its group has more results
    than calls; then the whole step keeps its order. A step whose call ids are
    all distinct is never reordered. Otherwise the step's results are sorted,
    stably, by the place of their calls, and given back to the step's
    messages in the slots they held: each message keeps its number of
    results. Arguments never place a result. Results are then paired in order
    when ids are assigned, and a contradiction is refused there. The stored
    messages are not changed.
    """
    ordered = list(messages)
    step: _StepIndex | None = None
    slots: list[int] = []

    for index, message in enumerate(ordered):
        if isinstance(message, AssistantMessage):
            if message.tool_calls:
                _place_step(ordered, step, slots)
                step = _index(message.tool_calls)
                slots = []
            continue
        if isinstance(message, ToolResultMessage) and step is not None:
            slots.append(index)
    _place_step(ordered, step, slots)

    return ordered


def _place_step(ordered: list[Message], step: _StepIndex | None, slots: list[int]) -> None:
    """Sort one step's results by the place of their calls, across its messages, in place."""
    if step is None or not slots:
        return
    held: list[ToolResultMessage] = []
    for index in slots:
        message = ordered[index]
        assert isinstance(message, ToolResultMessage)
        held.append(message)
    results = [result for message in held for result in message.tool_results]
    if len(results) < 2:
        return
    places = _places(results, step)
    if places is None or places == sorted(places):
        return
    in_order = iter(
        result
        for _place, result in sorted(zip(places, results, strict=True), key=lambda pair: pair[0])
    )
    for index, message in zip(slots, held, strict=True):
        given = [next(in_order) for _result in message.tool_results]
        if any(new is not old for new, old in zip(given, message.tool_results, strict=True)):
            ordered[index] = replace(message, tool_results=given)


#: A step's calls by id, and by id and tool name: (by_id, by_id_and_name), or
#: None when its call ids are all distinct (such a step is never reordered).
_StepIndex = tuple[dict[str, list[int]], dict[tuple[str, str], list[int]]]


def _index(step: Sequence[ToolCall]) -> _StepIndex | None:
    """The places of a step's calls by id and by id and name, built once per step."""
    by_id: dict[str, list[int]] = {}
    by_id_and_name: dict[tuple[str, str], list[int]] = {}
    for at, call in enumerate(step):
        by_id.setdefault(call.id, []).append(at)
        by_id_and_name.setdefault((call.id, call.name), []).append(at)
    if all(len(places) == 1 for places in by_id.values()):
        return None
    return by_id, by_id_and_name


def _places(results: Sequence[ToolResult], step: _StepIndex) -> list[int] | None:
    """Per result, the place in the step of the call it answers; None when one cannot be placed."""
    by_id, by_id_and_name = step
    # How many results of each group are placed so far: the next fills the
    # group's next call.
    filled: dict[str | tuple[str, str], int] = {}
    places: list[int] = []
    for result in results:
        same = by_id.get(result.tool_call_id, [])
        if not same:
            return None
        key: str | tuple[str, str] = result.tool_call_id
        if len(same) > 1:
            name = result.tool_name
            if not (isinstance(name, str) and name):
                return None
            key = (result.tool_call_id, name)
            same = by_id_and_name.get(key, [])
        at = filled.get(key, 0)
        if at >= len(same):
            return None
        filled[key] = at + 1
        places.append(same[at])
    return places
