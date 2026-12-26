"""Anthropic responses with a server-side fallback, and how a host replays them."""

from __future__ import annotations

import json
from typing import Any

from prism import AssistantMessage, Prism, ToolResult, ToolResultMessage, UserMessage
from prism.http import HttpRequest, HttpResponse
from prism.value_objects.messages import Message

T1 = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "a"}}
T2 = {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {"q": "b"}}
DECLINED: list[dict[str, Any]] = [
    {"type": "thinking", "thinking": "a", "signature": "s1"},
    T1,
    {"type": "fallback"},
    {"type": "text", "text": "again"},
    T2,
]
SHAPES: dict[str, list[dict[str, Any]]] = {
    "N1": [
        {"type": "thinking", "thinking": "a", "signature": "s1"},
        {"type": "fallback"},
        {"type": "text", "text": "again"},
        T2,
    ],
    "N2": [{"type": "fallback"}, {"type": "text", "text": "again"}],
    "N3": [{"type": "text", "text": "hi"}, T2],
    "N4": [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "web_search",
            "input": {"query": "x"},
        },
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
        {"type": "fallback"},
        {"type": "thinking", "thinking": "b", "signature": "s2"},
        {"type": "text", "text": "again"},
        T2,
    ],
    "N5": [
        {"type": "text", "text": "partial "},
        {"type": "fallback"},
        {"type": "text", "text": "again"},
        T2,
    ],
}
OK = {
    "id": "msg_2",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


class Reply:
    def __init__(self, content: list[Any]) -> None:
        self.body = {
            "id": "msg_1",
            "model": "m",
            "content": content,
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=json.dumps(self.body).encode("utf-8"))


class Recorder:
    def __init__(self) -> None:
        self.sent: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        return HttpResponse(status=200, headers={}, body=json.dumps(OK).encode("utf-8"))


def parse(content: list[Any]) -> Any:
    return (
        Prism.text()
        .using("anthropic", "m", {"api_key": "k", "transport": Reply(content)})
        .with_messages([UserMessage("q")])
        .as_text()
    )


def answered(message: AssistantMessage) -> list[Message]:
    out: list[Message] = [UserMessage("q"), message]
    if message.tool_calls:
        out.append(
            ToolResultMessage(
                [ToolResult(c.id, c.name, {}, f"r {c.id}") for c in message.tool_calls]
            )
        )
    out.append(UserMessage("e"))
    return out


def send(messages: list[Message]) -> tuple[str | None, int, str]:
    from prism.errors import PrismError

    recorder = Recorder()
    try:
        (
            Prism.text()
            .using("anthropic", "m", {"api_key": "k", "transport": recorder})
            .with_messages(messages)
            .as_text()
        )
    except PrismError as error:
        if not recorder.sent:
            return error.code, 0, ""
    body = recorder.sent[0].body
    return None, len(recorder.sent), body.decode("utf-8") if body else ""
