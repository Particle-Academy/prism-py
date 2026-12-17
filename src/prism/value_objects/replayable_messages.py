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
            answered.update(result.tool_call_id for result in message.tool_results)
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

    A step is one assistant message's calls; it is answered by the tool-result
    messages after it, until the next assistant message carrying calls, and a
    result never leaves its message. A result goes to the step's only call
    with its id. Where the id repeats in the step, results and calls are
    grouped by id and tool name as stored, and the results of a group fill its
    calls in row order. A result cannot be placed when its id repeats and it
    has no name, when no call has its id, or when its group has more results
    than calls; then the whole message keeps its order. A step whose call ids
    are all distinct is never reordered. The sort is stable, and arguments
    never place a result. Results are then paired in order when ids are
    assigned, and a contradiction is refused there. The stored messages are
    not changed.
    """
    ordered = list(messages)
    step: _StepIndex | None = None

    for index, message in enumerate(ordered):
        if isinstance(message, AssistantMessage):
            if message.tool_calls:
                step = _index(message.tool_calls)
            continue
        if not isinstance(message, ToolResultMessage) or len(message.tool_results) < 2:
            continue
        places = None if step is None else _places(message.tool_results, step)
        if places is None or places == sorted(places):
            continue
        in_order = sorted(zip(places, message.tool_results, strict=True), key=lambda pair: pair[0])
        ordered[index] = replace(message, tool_results=[result for _place, result in in_order])

    return ordered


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
