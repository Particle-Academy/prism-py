"""A conversation whose messages an application built itself.

Tool calls given as plain dicts are refused with a code before anything is sent.
``None`` in place of the approval questions or answers is read as none. Two calls of
one turn, or two results for one call, may not go out under one id on Anthropic and
OpenAI Responses.

Assertions read only the refusal code, the request count, the request sent and the
ids of the calls a reply hands over.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ROUTES, send
from tests.responses_stream import calls_handed_over, function_call
from tests.test_an_approved_call_without_a_result_goes_on import (
    MAY_HAVE_RUN,
    MORE,
    asked,
    read_for,
    result,
    said,
)

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

NONE: Any = None
WORDS = {
    "type": "message",
    "id": "m_1",
    "status": "completed",
    "content": [{"type": "output_text", "text": "ok"}],
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("approved", [False, True], ids=["alone", "approved"])
def test_calls_given_as_plain_dicts_are_refused_before_a_request(
    route: str, approved: bool
) -> None:
    plain: Any = [{"id": "c_1", "name": "lookup", "arguments": {"n": 0}}]
    turn = asked("c_1") if approved else AssistantMessage("", [])
    turn.tool_calls = plain
    messages: list[Message] = [UserMessage("q"), turn, *([said(True)] if approved else []), MORE]
    outcome = send(route, messages)
    assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("field", ["tool_approval_requests", "tool_approval_responses"])
def test_none_in_place_of_the_approvals_is_read_as_none(route: str, field: str) -> None:
    def chat(approvals: Any) -> list[Message]:
        turn = AssistantMessage("", [ToolCall("c_1", "lookup", {"n": 0}, "c_1")])
        done = result("c_1")
        setattr(turn if field == "tool_approval_requests" else done, field, approvals)
        return [UserMessage("q"), turn, done, MORE]

    empty, none = send(route, chat([])), send(route, chat(NONE))
    assert none.refused is None
    assert none.raw == empty.raw != ""


@pytest.mark.parametrize("route", ROUTES)
def test_none_beside_an_approved_call_changes_nothing_for_that_call(route: str) -> None:
    after = AssistantMessage("so", tool_approval_requests=NONE)
    ((call, words),) = read_for(route, [asked("c_1"), said(True), after, MORE])
    assert call == "c_1" and MAY_HAVE_RUN in words


@pytest.mark.parametrize("route", ["anthropic", "openai"])
@pytest.mark.parametrize("turns", [1, 2], ids=["one-turn", "two-turns"])
def test_two_calls_with_the_same_invisible_id_need_a_turn_each(route: str, turns: int) -> None:
    def pair(n: int) -> tuple[ToolCall, ToolResult]:
        own, second = (f"fc_{n}", "\u200b") if route == "openai" else ("\u200b", None)
        return (
            ToolCall(own, "lookup", {"n": n}, second),
            ToolResult(own, "lookup", {}, f"r{n}", second),
        )

    pairs = [pair(1), pair(2)]
    messages: list[Message] = [UserMessage("q")]
    for step in [pairs] if turns == 1 else [pairs[:1], pairs[1:]]:
        messages += [
            AssistantMessage("", [call for call, _ in step]),
            ToolResultMessage([answer for _, answer in step]),
        ]
    outcome = send(route, [*messages, MORE])
    assert outcome.refused == ("duplicate_tool_call_id" if turns == 1 else None)


def test_a_second_result_in_a_later_turn_is_refused_on_responses() -> None:
    messages: list[Message] = [UserMessage("q")]
    for call in ("c_1", "c_2"):
        messages += [AssistantMessage("", [ToolCall(call, "lookup", {}, call)]), result(call)]
    assert send("openai", [*messages, MORE]).refused is None
    outcome = send("openai", [*messages, result("c_1"), MORE])
    assert (outcome.refused, outcome.requests) == ("duplicate_tool_call_id", 0)


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("item_id", [None, "", "\u200b"], ids=["missing", "empty", "invisible"])
def test_two_calls_without_an_item_id_have_their_call_ids(form: str, item_id: str | None) -> None:
    items = [function_call(item_id, "call_1"), function_call(item_id, "call_2"), WORDS]
    calls, _ = calls_handed_over(form, items, status="completed")
    assert [call_id for call_id, _ in calls] == ["call_1", "call_2"]
