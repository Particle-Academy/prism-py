"""A second answer to a call anywhere in its step is refused.

A step is the assistant turns up to the next tool result, and the results
after them up to the next assistant turn that calls a tool. An assistant turn
that only speaks starts no step, so a result after it still belongs to the
step of the calls before it: a second result for one of those calls is
refused with ``duplicate_tool_call_id`` before anything is sent, on Anthropic
and OpenAI Responses. An assistant turn that calls a tool starts a new step,
and may use an id again whose earlier use was answered: it is sent unchanged.
Chat Completions and Mistral are sent the conversation as it is stored.

Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

import json

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send, wire_messages
from tests.test_an_id_used_again_in_a_later_step import pairs, refused_or_as_stored

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

CASES = [(route, entry) for route in ROUTES for entry in ENTRIES]


def call(call_id: str, query: str) -> AssistantMessage:
    return AssistantMessage("", [ToolCall(call_id, "lookup", {"q": query})])


def result(call_id: str, output: str) -> ToolResultMessage:
    return ToolResultMessage([ToolResult(call_id, "lookup", {}, output)])


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_second_answer_after_a_text_only_assistant_turn_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        result("c1", "r1"),
        AssistantMessage("t"),
        result("c1", "r2"),
        UserMessage("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_second_answer_after_two_text_only_turns_and_a_user_turn_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        result("c1", "r1"),
        AssistantMessage("t"),
        UserMessage("n"),
        AssistantMessage("u"),
        result("c1", "r2"),
        UserMessage("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_control_an_id_called_again_after_a_result_starts_a_new_step(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        result("c1", "r1"),
        AssistantMessage("t"),
        UserMessage("n"),
        call("c1", "b"),
        result("c1", "r2"),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert pairs(route, outcome) == [
        ("call", "c1", {"q": "a"}),
        ("result", "c1", "r1"),
        ("call", "c1", {"q": "b"}),
        ("result", "c1", "r2"),
    ]
    assert outcome.body is not None
    if route in ("anthropic", "openai"):
        return
    sent = wire_messages(route, outcome.body)
    calls = [m["tool_calls"][0]["id"] for m in sent if m.get("tool_calls")]
    answers = [(m["tool_call_id"], m["content"]) for m in sent if m.get("role") == "tool"]
    assert calls == ["c1", "c1"]
    assert [a[0] for a in answers] == ["c1", "c1"]
    assert "r1" in json.dumps(answers[0]) and "r2" in json.dumps(answers[1])
    assert [
        json.loads(m["tool_calls"][0]["function"]["arguments"]) for m in sent if m.get("tool_calls")
    ] == [{"q": "a"}, {"q": "b"}]
