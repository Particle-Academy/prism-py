"""What to do with a stored conversation that is refused, as the notes say it.

A call whose arguments cannot be read needs a result, or is taken out. A turn
whose stored provider content holds a call that is not one of the turn's calls
is taken out with its results. After that the conversation is sent.

Assertions read only the refusal and the calls and results of the body sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send
from tests.test_an_id_used_again_in_a_later_step import (
    ASK,
    CASES,
    NEXT,
    pairs,
    read_back,
    step,
    use,
)

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage
from prism.value_objects.messages import Message

UNREADABLE = ToolCall("b", "pay", '{"n":')
READABLE = ToolCall("a", "pay", {"n": 1})


def turn(*calls: ToolCall) -> AssistantMessage:
    return AssistantMessage("One moment.", list(calls))


def results(*given: tuple[str, str]) -> ToolResultMessage:
    return ToolResultMessage([ToolResult(call_id, "pay", {}, text) for call_id, text in given])


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("kept", [False, True], ids=["new", "stored"])
def test_a_call_that_cannot_be_read_goes_on_with_a_result_or_without_the_call(
    kept: bool, route: str, entry: str
) -> None:
    def outcome(*held: Message) -> Any:
        chat = [ASK, *held, NEXT]
        return send(route, read_back(chat) if kept else chat, entry=entry)

    refused = outcome(turn(UNREADABLE))
    assert (refused.refused, refused.requests) == ("malformed_tool_call_arguments", 0)
    with_a_result = outcome(turn(UNREADABLE), results(("b", "not run")))
    assert pairs(route, with_a_result) == [("call", "b", {}), ("result", "b", "not run")]
    assert pairs(route, outcome(turn())) == []


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_so_does_one_beside_a_call_with_its_result(route: str, entry: str) -> None:
    held: list[Message] = [turn(READABLE, UNREADABLE), results(("a", "paid 1"))]
    refused = send(route, [ASK, *held, NEXT], entry=entry)
    assert (refused.refused, refused.requests) == ("malformed_tool_call_arguments", 0)
    held[1] = results(("a", "paid 1"), ("b", "not run"))
    assert pairs(route, send(route, [ASK, *held, NEXT], entry=entry)) == [
        ("call", "a", {"n": 1}),
        ("call", "b", {}),
        ("result", "a", "paid 1"),
        ("result", "b", "not run"),
    ]
    held = [turn(READABLE), results(("a", "paid 1"))]
    assert pairs(route, send(route, [ASK, *held, NEXT], entry=entry)) == use("a", 1)


#: The provider's own content holds a call with other arguments than the turn's call.
ANOTHER_CALL: dict[str, tuple[dict[str, Any], str]] = {
    "anthropic": (
        {"content_blocks": [{"type": "tool_use", "id": "b", "name": "pay", "input": {"n": 9}}]},
        "duplicate_tool_call_id",
    ),
    "openai": (
        {
            "output_items": [
                {"type": "function_call", "call_id": "b", "name": "pay", "arguments": '{"n":9}'}
            ]
        },
        "unreplayable_stored_content",
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ANOTHER_CALL)
def test_a_turn_holding_another_call_goes_on_without_the_turn_and_its_results(
    route: str, entry: str
) -> None:
    stored, code = ANOTHER_CALL[route]
    before, after = step("a", 1), step("c", 3)
    refused = send(route, [ASK, *before, *step("b", 2, **stored), *after, NEXT], entry=entry)
    assert (refused.refused, refused.requests) == (code, 0)
    outcome = send(route, [ASK, *before, *after, NEXT], entry=entry)
    assert pairs(route, outcome) == [*use("a", 1), *use("c", 3)]
