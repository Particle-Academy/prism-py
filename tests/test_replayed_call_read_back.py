"""A call with unusable arguments reads back as it was given, wherever a caller reads it.

Answered, it is sent with no arguments; that copy is the request body's alone.
The response's messages and steps hand back the call as given, still
malformed, and its stored record holds the fixed unusable text with
``arguments_malformed``, never ``{}``, ``[]`` or the text it was given.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Prism,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.value_objects import Message

_CHAT_OK = {
    "id": "c",
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}

ROUTES: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {
    "anthropic": (
        "anthropic",
        {},
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    ),
    "openai-chat": ("openai", {"api_format": "chat_completions"}, _CHAT_OK),
    "mistral": ("mistral", {}, _CHAT_OK),
    "openai-responses": (
        "openai",
        {},
        {
            "id": "r",
            "model": "m",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    ),
}

UNUSABLE = ["]", "RAW not json {", "0", "[]", "null", '"x"']


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    yield


class Transport:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.requests: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        return HttpResponse(status=200, body=canonical.encode(self.body).encode("utf-8"))


def _answered(route: str, arguments: str) -> tuple[ToolCall, list[Message]]:
    call = ToolCall(
        "abcDEF123" if route == "mistral" else "c1",
        "p",
        arguments,
        "k1" if route == "openai-responses" else None,
    )
    return call, [
        UserMessage("go"),
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult(call.id, "p", {}, "ok", tool_call_result_id=call.result_id)]),
    ]


def _calls_in(messages: Any) -> list[ToolCall]:
    return [
        call
        for message in messages
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls
    ]


@pytest.mark.parametrize("arguments", UNUSABLE)
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_an_answered_unusable_call_reads_back_as_given_and_malformed(
    route: str, arguments: str
) -> None:
    provider, config, reply = ROUTES[route]
    _call, messages = _answered(route, arguments)
    transport = Transport(reply)
    response = (
        Prism.text()
        .using(provider, "m", {**config, "transport": transport})
        .with_messages(messages)
        .as_text()
    )
    assert len(transport.requests) == 1

    for read in (response.messages, *(step.messages for step in response.steps)):
        (back,) = _calls_in(read)
        assert back.arguments == arguments
        assert back.has_malformed_arguments()

    record = response.to_dict()
    stored = [
        call_record
        for step in record["steps"]
        for message in step["messages"]
        if message.get("type") == "assistant"
        for call_record in message["tool_calls"]
    ] + [
        call_record
        for message in record["messages"]
        if message.get("type") == "assistant"
        for call_record in message["tool_calls"]
    ]
    assert stored
    for call_record in stored:
        assert call_record["arguments"] == "]"
        assert call_record["arguments_malformed"] is True
        assert ToolCall.from_dict(call_record).has_malformed_arguments()
    if arguments == "RAW not json {":
        assert arguments not in json.dumps(
            {key: value for key, value in record.items() if key != "raw"}
        )
