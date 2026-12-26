"""On the OpenAI Responses API a tool result answers the call its call id names.

A result's own id must equal the id of the call that its call id identifies. One
that is empty or invisible names no call with an id, and any other names a different
call than its call id. The request is then refused before anything is sent.

Assertions read only the function_call_output items sent, or the refusal code
and how many requests went out.
"""

from __future__ import annotations

import pytest
from tests.replay_wire import ENTRIES, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message


def _turn(result_id: str) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", [ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")]),
        ToolResultMessage([ToolResult(result_id, "lookup", {}, "ok", "call_1")]),
        UserMessage("e"),
    ]


REFUSED = [
    pytest.param("", id="empty"),
    pytest.param("​", id="U+200B"),
    pytest.param("zz", id="names-no-call"),
    pytest.param("fc_2", id="names-another-id"),
    pytest.param("call_1", id="the-call-id-not-the-id"),
]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_result_naming_its_own_call_is_sent(entry: str) -> None:
    outcome = send("openai", _turn("fc_1"), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    outputs = [item for item in outcome.body["input"] if item.get("type") == "function_call_output"]
    assert outputs == [{"type": "function_call_output", "call_id": "call_1", "output": "ok"}]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("result_id", REFUSED)
def test_a_result_naming_a_different_call_than_its_call_id_is_refused(
    entry: str, result_id: str
) -> None:
    outcome = send("openai", _turn(result_id), entry=entry)
    assert (outcome.refused, outcome.requests) == ("unresolved_tool_result", 0)


def _turn_with_no_result_id(result_id: str) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", [ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")]),
        ToolResultMessage([ToolResult(result_id, "lookup", {}, "ok")]),
        UserMessage("e"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_result_with_no_call_id_naming_its_call_is_sent_under_that_calls_call_id(
    entry: str,
) -> None:
    outcome = send("openai", _turn_with_no_result_id("fc_1"), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    outputs = [item for item in outcome.body["input"] if item.get("type") == "function_call_output"]
    assert outputs == [{"type": "function_call_output", "call_id": "call_1", "output": "ok"}]


NO_CALL_ID_REFUSED = [
    pytest.param("call_1", "unresolved_tool_result", id="the-call-id-not-the-id"),
    pytest.param("zz", "unresolved_tool_result", id="names-no-call"),
    pytest.param("", "invalid_tool_call_id", id="empty"),
    pytest.param("\u200b", "invalid_tool_call_id", id="U+200B"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("result_id", "code"), NO_CALL_ID_REFUSED)
def test_a_result_with_no_call_id_naming_no_call_is_refused(
    entry: str, result_id: str, code: str
) -> None:
    outcome = send("openai", _turn_with_no_result_id(result_id), entry=entry)
    assert (outcome.refused, outcome.requests) == (code, 0)
