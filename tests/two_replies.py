"""A conversation that holds a call, and a reply that brings another one.

The app runs what it is handed and sends the turn on. Nothing here knows which
ids may repeat: it records what was handed over, run and sent.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    register_provider,
)
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.providers.openai.provider import OpenAI
from prism.streaming.events import ErrorEvent, ToolCallEvent
from prism.value_objects.messages import Message

__all__ = ["Seen", "converse", "first_call", "result_of"]

URL = "https://llm.example.test/v1"
ARGUMENTS = {"q": "b"}
TEXT = json.dumps(ARGUMENTS)


@dataclass
class Seen:
    """What one conversation showed, in plain values."""

    refused: list[str] = field(default_factory=list)
    ran: list[str] = field(default_factory=list)
    #: The calls and results of the request after the reply, in order. None if none was sent.
    sent: list[tuple[str, str]] | None = None


def first_call(
    route: str, form: str, call_id: str = "call00001", item: str = "fc_00001"
) -> ToolCall:
    """An earlier call as an app holds it: a whole Responses reply gives it an item id too."""
    if (route, form) == ("responses", "whole"):
        return ToolCall(item, "first", {"q": "a"}, call_id)
    return ToolCall(call_id, "first", {"q": "a"})


def result_of(call: ToolCall) -> ToolResultMessage:
    return ToolResultMessage(
        [ToolResult(call.id, call.name, {}, f"{call.name} done", call.result_id)]
    )


def converse(
    route: str,
    form: str,
    history: list[Message],
    item_id: str,
    call_id: str,
    options: dict[str, Any] | None = None,
) -> Seen:
    """``call_id`` is the only id of the new call, but on Responses it has ``item_id`` too."""
    seen = Seen()
    server = _Server(_whole(route, item_id, call_id), _stream(route, item_id, call_id))
    try:
        turn = _ask(route, form, server, history, options)
    except PrismError as error:
        seen.refused.append(f"reply {error.code}")
        return seen
    seen.ran = [call.name for call in turn.tool_calls]
    results = [result for call in turn.tool_calls for result in result_of(call).tool_results]
    try:
        _ask(route, form, server, [*history, turn, ToolResultMessage(results)], options)
    except PrismError as error:
        if len(server.bodies) == 1:
            seen.refused.append(f"next request {error.code}")
            return seen
    seen.sent = _calls_and_results(server.bodies[1])
    return seen


class _Server:
    def __init__(self, whole: dict[str, Any], stream: list[dict[str, Any]]) -> None:
        self.whole, self.payloads = whole, stream
        self.bodies: list[dict[str, Any]] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.bodies.append(json.loads(request.body or b"{}"))
        return HttpResponse(status=200, headers={}, body=json.dumps(self.whole).encode())

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.bodies.append(json.loads(request.body or b"{}"))
        return HttpStreamResponse(status=200, headers={}, chunks=self._chunks())

    def _chunks(self) -> Iterator[str]:
        yield from (f"data: {json.dumps(payload)}\n\n" for payload in self.payloads)
        if "choices" in self.whole:
            yield "data: [DONE]\n\n"


def _ask(
    route: str,
    form: str,
    server: _Server,
    messages: list[Message],
    options: dict[str, Any] | None,
) -> AssistantMessage:
    config: dict[str, Any] = {"transport": server, "stream_transport": server}
    if route == "chat-restart":
        provider, model = "numbers-each-reply-afresh", "m"
        register_provider(
            provider,
            lambda **given: OpenAI(
                api_key="k",
                url=URL,
                api_format="chat_completions",
                call_ids_restart_per_reply=True,
                **given,
            ),
            replace=True,
        )
    else:
        provider, model = {"chat": "openai", "responses": "openai"}.get(route, route), "m"
        config["api_key"] = "k"
        if route == "chat":
            config |= {"api_format": "chat_completions", "url": URL}
    pending = Prism.text().using(provider, model, config).with_messages(messages)
    if options is not None:
        pending.with_provider_options(options)
    if form == "whole":
        response = pending.as_text()
        return AssistantMessage(
            response.text, list(response.tool_calls), dict(response.additional_content)
        )
    calls = []
    for event in pending.as_stream():
        if isinstance(event, ErrorEvent):
            raise PrismError(event.code, event.message)
        if isinstance(event, ToolCallEvent) and event.tool_call is not None:
            calls.append(event.tool_call)
    return AssistantMessage("", calls)


def _whole(route: str, item_id: str, call_id: str) -> dict[str, Any]:
    """A reply with a call that ends by itself, so its calls reach the app."""
    if route == "anthropic":
        use = {"type": "tool_use", "id": call_id, "name": "second", "input": ARGUMENTS}
        usage = {"input_tokens": 3, "output_tokens": 4}
        return {
            "id": "r",
            "model": "m",
            "content": [use],
            "stop_reason": "end_turn",
            "usage": usage,
        }
    if route == "responses":
        words = {"type": "output_text", "text": "a", "annotations": []}
        said = {"type": "message", "id": "msg_1", "role": "assistant", "content": [words]}
        return {
            "id": "r",
            "model": "m",
            "status": "completed",
            "output": [_item(item_id, call_id), {**said, "status": "completed"}],
        }
    message = {"role": "assistant", "content": "a", "tool_calls": [_chat_call(call_id)]}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return {"id": "r", "model": "m", "choices": [choice]}


def _stream(route: str, item_id: str, call_id: str) -> list[dict[str, Any]]:
    if route == "anthropic":
        use = {"type": "tool_use", "id": call_id, "name": "second", "input": {}}
        piece = {"type": "input_json_delta", "partial_json": TEXT}
        return [
            {"type": "message_start", "message": {"id": "r", "model": "m", "usage": {}}},
            {"type": "content_block_start", "index": 0, "content_block": use},
            {"type": "content_block_delta", "index": 0, "delta": piece},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
            {"type": "message_stop"},
        ]
    if route == "responses":
        item = _item(item_id, call_id)
        return [
            {"type": "response.created", "response": {"id": "r", "model": "m"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {
                "type": "response.completed",
                "response": {"id": "r", "status": "completed", "output": [item]},
            },
        ]
    delta = {"tool_calls": [{"index": 0, **_chat_call(call_id)}]}
    return [
        {"id": "r", "model": "m", "choices": [{"index": 0, "delta": delta}]},
        {
            "id": "r",
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    ]


def _item(item_id: str, call_id: str) -> dict[str, Any]:
    names = {"id": item_id, "call_id": call_id, "name": "second"}
    return {"type": "function_call", **names, "arguments": TEXT, "status": "completed"}


def _chat_call(call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "second", "arguments": TEXT},
    }


def _calls_and_results(body: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in body.get("input") or body["messages"]:
        blocks = item["content"] if isinstance(item.get("content"), list) else []
        for entry in [item, *(item.get("tool_calls") or []), *blocks]:
            kind = entry.get("type")
            if kind in ("function_call", "tool_use"):
                out.append((entry["name"], entry.get("call_id") or entry["id"]))
            elif kind == "function":
                out.append((entry["function"]["name"], entry["id"]))
            elif kind == "function_call_output":
                out.append((entry["output"], entry["call_id"]))
            elif kind == "tool_result":
                out.append((_words(entry["content"]), entry["tool_use_id"]))
            elif entry.get("role") == "tool":
                out.append((entry["content"], entry["tool_call_id"]))
    return out


def _words(content: Any) -> str:
    return content if isinstance(content, str) else str(content[0]["text"])
