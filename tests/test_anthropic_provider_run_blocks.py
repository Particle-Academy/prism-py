"""On Anthropic only a tool_use block is a client tool call.

In a response, thinking, redacted thinking, a tool the provider runs, its
result and the fallback marker create no tool call. On replay, a stored
block of a tool the provider runs is sent as itself, never as a client
tool_use, and a client tool result naming its id answers no call.

Assertions read only the calls a caller receives, the blocks sent, and the
refusal code with how many requests went out.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import _SCHEMA, ENTRIES, send

from prism import AssistantMessage, Prism, ToolResult, ToolResultMessage, UserMessage
from prism.http import HttpRequest, HttpResponse
from prism.value_objects.messages import Message

NOT_CALLS = {
    "thinking": {"type": "thinking", "thinking": "t", "signature": "s"},
    "redacted_thinking": {"type": "redacted_thinking", "data": "x"},
    "server_tool_use": {
        "type": "server_tool_use",
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": {"query": "x"},
    },
    "web_search_tool_result": {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [],
    },
    "mcp_tool_use": {
        "type": "mcp_tool_use",
        "id": "mcptoolu_1",
        "name": "m",
        "server_name": "s",
        "input": {},
    },
    "mcp_tool_result": {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": []},
    "fallback": {"type": "fallback"},
}


class _Reply:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=json.dumps(self.body).encode())


@pytest.mark.parametrize("entry", ["text", "structured"])
@pytest.mark.parametrize("block", NOT_CALLS.values(), ids=NOT_CALLS.keys())
def test_a_response_block_that_is_not_a_tool_use_creates_no_call(
    entry: str, block: dict[str, Any]
) -> None:
    body = {
        "id": "msg_1",
        "model": "m",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [block, {"type": "text", "text": '{"answer":"a"}'}],
    }
    pending: Any = Prism.structured() if entry == "structured" else Prism.text()
    if entry == "structured":
        pending.with_schema(_SCHEMA)
    pending.using("anthropic", "claude-sonnet-5-5", {"api_key": "k", "transport": _Reply(body)})
    pending.with_prompt("p")
    response = pending.as_structured() if entry == "structured" else pending.as_text()
    assert [call for step in response.steps for call in step.tool_calls] == []
    texts = [step.text for step in response.steps]
    if entry == "structured":
        # On Anthropic the JSON of a structured reply is read, and is not the step's text.
        assert texts == [""]
        assert response.structured == {"answer": "a"}
    else:
        assert texts == ['{"answer":"a"}']


STORED_RUN = [
    NOT_CALLS["server_tool_use"],
    NOT_CALLS["web_search_tool_result"],
    {"type": "text", "text": "t"},
]


def _kinds_sent(body: dict[str, Any]) -> list[str]:
    return [
        block["type"]
        for message in body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_stored_provider_run_block_is_sent_as_itself(entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("t", [], {"content_blocks": STORED_RUN}),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    kinds = _kinds_sent(outcome.body)
    assert "tool_use" not in kinds
    assert kinds.count("server_tool_use") == 1


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_client_result_naming_a_provider_run_block_answers_no_call(entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("t", [], {"content_blocks": STORED_RUN}),
        ToolResultMessage([ToolResult("srvtoolu_1", "web_search", {}, "ok")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("unresolved_tool_result", 0)


NOT_OBJECT_INPUTS = [
    pytest.param(None, id="null"),
    pytest.param("x", id="text"),
    pytest.param("{bad", id="unparseable-text"),
    pytest.param(5, id="a-number"),
    pytest.param(0, id="zero"),
    pytest.param(True, id="a-bool"),
    pytest.param([1], id="a-non-empty-list"),
]
PROVIDER_RUN = [
    pytest.param("server_tool_use", "web_search_tool_result", id="server_tool_use"),
    pytest.param("mcp_tool_use", "mcp_tool_result", id="mcp_tool_use"),
]


def _stored_run(kind: str, result_kind: str, stored_input: Any) -> list[Message]:
    use: dict[str, Any] = {"type": kind, "id": "srvtoolu_1", "name": "web_search"}
    if kind == "mcp_tool_use":
        use["server_name"] = "s"
    use["input"] = stored_input
    blocks = [use, {"type": result_kind, "tool_use_id": "srvtoolu_1", "content": []}]
    return [
        UserMessage("q"),
        AssistantMessage("t", [], {"content_blocks": [*blocks, {"type": "text", "text": "t"}]}),
        UserMessage("e"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("kind", "result_kind"), PROVIDER_RUN)
@pytest.mark.parametrize("stored_input", NOT_OBJECT_INPUTS)
def test_a_stored_provider_run_block_whose_input_is_not_an_object_is_refused(
    entry: str, kind: str, result_kind: str, stored_input: Any
) -> None:
    outcome = send("anthropic", _stored_run(kind, result_kind, stored_input), entry=entry)
    assert (outcome.refused, outcome.requests) == ("malformed_tool_call_arguments", 0)


def _inputs_sent(body: dict[str, Any], kind: str) -> list[Any]:
    return [
        block["input"]
        for message in body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == kind
    ]


OBJECT_INPUTS = [
    pytest.param({}, {}, id="empty-object"),
    pytest.param([], {}, id="empty-list"),
    pytest.param({"query": "x"}, {"query": "x"}, id="object"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("kind", "result_kind"), PROVIDER_RUN)
@pytest.mark.parametrize(("stored_input", "sent"), OBJECT_INPUTS)
def test_control_a_stored_provider_run_block_with_an_object_input_is_sent_with_it(
    entry: str, kind: str, result_kind: str, stored_input: Any, sent: dict[str, Any]
) -> None:
    outcome = send("anthropic", _stored_run(kind, result_kind, stored_input), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert _inputs_sent(outcome.body, kind) == [sent]
