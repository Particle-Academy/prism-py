"""On Anthropic only the serving model's client calls are tool calls.

A server-side fallback hands a turn from a model that declined it to the
model that serves it. The turn's tool calls are the tool_use blocks after the
last ``fallback`` block; a call made before it is never reported and never
sent back. A stored block the fallback rules drop is never sent and is not
refused for its kind, but it must be well formed and must not reuse a call id
of its step. Assertions read only the calls a response reports, the refusal
code, the request count and the bytes sent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.fallback_shapes import DECLINED, SHAPES, T1, T2, answered, parse, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "fallback-replay-base.json").read_text("utf-8")
)


def assistant_turn(raw: str) -> Any:
    return next(m["content"] for m in json.loads(raw)["messages"] if m["role"] == "assistant")


def test_a_response_reports_only_the_calls_after_the_last_fallback_block() -> None:
    response = parse(DECLINED)
    assert [call.id for call in response.tool_calls] == ["toolu_2"]
    assert [call.id for call in response.messages[-1].tool_calls] == ["toolu_2"]
    assert [call.id for step in response.steps for call in step.tool_calls] == ["toolu_2"]


def test_a_parsed_turn_stored_and_answered_sends_only_the_serving_models_call() -> None:
    code, requests, raw = send(answered(parse(DECLINED).messages[-1]))
    assert (code, requests) == (None, 1)
    assert assistant_turn(raw) == [{"type": "fallback"}, {"type": "text", "text": "again"}, T2]


def test_a_turn_stored_as_received_sends_the_serving_call_and_drops_the_declined_one() -> None:
    message = parse(DECLINED).messages[-1]
    stored = AssistantMessage(
        message.content,
        message.tool_calls,
        {**message.additional_content, "content_blocks": DECLINED},
    )
    code, requests, raw = send(answered(stored))
    assert (code, requests) == (None, 1)
    assert assistant_turn(raw) == [{"type": "fallback"}, {"type": "text", "text": "again"}, T2]


def test_a_stored_turn_claiming_a_call_whose_tool_use_sits_before_the_fallback_is_refused() -> None:
    message = parse(DECLINED).messages[-1]
    calls = [ToolCall("toolu_1", "lookup", {"q": "a"}), *message.tool_calls]
    stored = AssistantMessage(
        message.content, calls, {**message.additional_content, "content_blocks": DECLINED}
    )
    assert send(answered(stored))[:2] == ("unreplayable_stored_content", 0)


STORED_BY_EARLIER_VERSIONS: list[dict[str, Any]] = [
    {"type": "thinking", "thinking": "a", "signature": "s1"},
    {"type": "fallback"},
    {"type": "text", "text": "again"},
]


def _stored_by_earlier_versions(calls: list[str], results: list[str]) -> list[Message]:
    held = [ToolCall(i, "lookup", {"q": "b"}) for i in calls]
    return [
        UserMessage("q"),
        AssistantMessage("again", held, {"content_blocks": STORED_BY_EARLIER_VERSIONS}),
        ToolResultMessage([ToolResult(i, "lookup", {}, f"r {i}") for i in results]),
        UserMessage("e"),
    ]


@pytest.mark.parametrize(
    ("calls", "results"),
    [
        pytest.param(["toolu_2"], ["toolu_1", "toolu_2"], id="beside-the-serving-result"),
        pytest.param(["toolu_2"], ["toolu_1"], id="alone-serving-call-kept"),
    ],
)
def test_a_stored_turn_that_switched_models_is_refused_whatever_answers_it(
    calls: list[str], results: list[str]
) -> None:
    messages = _stored_by_earlier_versions(calls, results)
    assert send(messages)[:2] == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize(
    ("calls", "results"),
    [pytest.param([], ["toolu_1"], id="alone-no-call-kept")],
)
def test_a_result_for_the_declined_call_is_refused_and_never_sent(
    calls: list[str], results: list[str]
) -> None:
    messages = _stored_by_earlier_versions(calls, results)
    assert send(messages)[:2] == ("unresolved_tool_result", 0)


def _turn_with(blocks: list[dict[str, Any]], call: ToolCall) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("again", [call], {"content_blocks": blocks}),
        ToolResultMessage([ToolResult(call.id, call.name, {}, "found")]),
        UserMessage("e"),
    ]


def test_a_dropped_tool_use_reusing_a_call_id_of_the_step_is_refused() -> None:
    call = ToolCall("toolu_2", "lookup", {"q": "b"})
    blocks = [
        {"type": "tool_use", "id": "toolu_2", "name": "other", "input": {}},
        {"type": "fallback"},
        {"type": "text", "text": "again"},
        T2,
    ]
    assert send(_turn_with(blocks, call))[:2] == ("unreplayable_stored_content", 0)


def test_a_dropped_provider_run_call_reusing_a_call_id_of_the_step_is_refused() -> None:
    call = ToolCall("toolu_2", "lookup", {"q": "b"})
    blocks = [
        {"type": "server_tool_use", "id": "toolu_2", "name": "web_search", "input": {}},
        {"type": "fallback"},
        {"type": "text", "text": "again"},
        T2,
    ]
    assert send(_turn_with(blocks, call))[:2] == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize(
    "block_id",
    [
        pytest.param("", id="empty"),
        pytest.param("\u200b", id="U+200B"),
        pytest.param(5, id="number"),
    ],
)
def test_a_dropped_tool_use_must_carry_a_usable_id(block_id: Any) -> None:
    call = ToolCall("toolu_2", "lookup", {"q": "b"})
    blocks = [
        {"type": "tool_use", "id": block_id, "name": "lookup", "input": {}},
        {"type": "fallback"},
        {"type": "text", "text": "again"},
        T2,
    ]
    assert send(_turn_with(blocks, call))[:2] == ("invalid_tool_call_id", 0)


def test_control_a_dropped_block_of_a_later_kind_is_not_refused_for_its_kind() -> None:
    call = ToolCall("toolu_2", "lookup", {"q": "b"})
    blocks = [
        {"type": "connector_text", "text": "x"},
        {"type": "redacted_thinking", "data": "d"},
        T1,
        {"type": "fallback"},
        {"type": "text", "text": "again"},
        T2,
    ]
    code, requests, raw = send(_turn_with(blocks, call))
    assert (code, requests) == (None, 1)
    assert assistant_turn(raw) == [{"type": "fallback"}, {"type": "text", "text": "again"}, T2]


@pytest.mark.parametrize("key", sorted(SHAPES))
def test_never_weaker_a_fallback_turn_with_no_call_before_it_is_sent_as_before(key: str) -> None:
    message = parse(SHAPES[key]).messages[-1]
    assert [call.id for call in message.tool_calls] == RECORDED[key]["calls"]
    code, _, raw = send(answered(message))
    assert code is None
    assert raw == RECORDED[key]["body"]
