"""A whole number and a float are the same value only up to 9007199254740991.

Above it one float stands for more than one whole number. So a stored call with the
one does not hold a call with the other, and a result with the one is not the answer
to a call with the other. What is sent does not change.

Assertions read only the refusal, what was handed over, and the body sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import send
from tests.two_replies import converse

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message, message_from_dict

LARGEST = 9007199254740991
ROUTES = {"anthropic": "duplicate_tool_call_id", "openai": "unreplayable_stored_content"}
APART: dict[str, tuple[Any, Any]] = {
    "one-above": (float(LARGEST + 1), LARGEST + 1),
    "one-above-below-zero": (-LARGEST - 1, float(-LARGEST - 1)),
    "2^54": (2**54, 2.0**54),
    "2^54-in-a-list": ([{"m": 2.0**54}], [{"m": 2**54}]),
    "two-whole-numbers": (9007199254740992, 9007199254740993),
}
THE_SAME: dict[str, tuple[Any, Any]] = {
    "the-largest": (float(LARGEST), LARGEST),
    "the-largest-below-zero": (-LARGEST, float(-LARGEST)),
    "1e2": (json.loads("1e2"), 100),
    "one-float": (2.0**54, 2.0**54),
    "one-whole-number": (2**54, 2**54),
}


def turn(route: str, stored: Any, given: Any) -> list[Message]:
    """A step whose stored copy of the call has ``stored``, and the call ``given``."""
    if route == "anthropic":
        call = ToolCall("toolu_1", "look", {"n": given})
        block = {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {"n": stored}}
        content: dict[str, Any] = {"content_blocks": [block]}
    else:
        call = ToolCall("fc_1", "look", {"n": given}, "call_1")
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "look"}
        content = {"output_items": [{**item, "arguments": json.dumps({"n": stored})}]}
    result = ToolResult(call.id, "look", {}, "ok", call.result_id)
    step = [AssistantMessage("", [call], content), ToolResultMessage([result])]
    kept = [message_from_dict(json.loads(json.dumps(each.to_dict()))) for each in step]
    return [UserMessage("q"), *kept, UserMessage("e")]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("stored", "given"), APART.values(), ids=APART)
def test_a_stored_call_with_another_number_is_not_the_turns_call(
    stored: Any, given: Any, route: str
) -> None:
    outcome = send(route, turn(route, stored, given))
    assert (outcome.refused, outcome.requests) == (ROUTES[route], 0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("stored", "given"), THE_SAME.values(), ids=THE_SAME)
def test_control_a_stored_call_with_the_same_number_is_sent_once_as_before(
    stored: Any, given: Any, route: str
) -> None:
    outcome = send(route, turn(route, stored, given))
    assert outcome.refused is None
    written = int(stored) if route == "anthropic" else stored
    text = json.dumps({"n": written}, separators=((",", ":") if route == "anthropic" else None))
    assert outcome.raw.count(text if route == "anthropic" else json.dumps(text)) == 1


def replies(form: str, first: Any, second: Any, answered: Any) -> list[str]:
    """Two calls under one id, two results with ``answered``, then a reply with that id:
    refused while a call waits, or what it hands over."""

    def call(n: Any) -> AssistantMessage:
        return AssistantMessage("", [ToolCall("call00001", "look", {"n": n})])

    def result(n: Any) -> ToolResultMessage:
        return ToolResultMessage([ToolResult("call00001", "look", {"n": n}, "ok")])

    history = [UserMessage("q"), call(first), call(second), result(second), result(answered)]
    seen = converse("chat", form, [*history, UserMessage("e")], "", "call00001")
    return seen.refused or seen.ran


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize(("first", "second"), APART.values(), ids=APART)
def test_a_result_with_another_number_is_not_the_calls_answer(
    first: Any, second: Any, form: str
) -> None:
    assert replies(form, first, second, second) == ["reply duplicate_tool_call_id"]


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize(("first", "second"), APART.values(), ids=APART)
def test_control_with_its_own_result_each_call_is_answered(
    first: Any, second: Any, form: str
) -> None:
    assert replies(form, first, second, first) == ["second"]


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize(("first", "second"), THE_SAME.values(), ids=THE_SAME)
def test_control_a_result_with_the_same_number_is_an_answer(
    first: Any, second: Any, form: str
) -> None:
    assert replies(form, first, second, second) == ["second"]
