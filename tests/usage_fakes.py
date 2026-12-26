"""Provider replies carrying no, partial, zero or full usage, for every response type."""

from __future__ import annotations

import json
from typing import Any

from prism.http import HttpRequest, HttpResponse, HttpStreamResponse

VARIANTS = ("none", "partial", "zero", "full")
KEYS = {
    "anthropic": ("input_tokens", "output_tokens"),
    "openai": ("input_tokens", "output_tokens"),
    "chat_completions": ("prompt_tokens", "completion_tokens"),
    "mistral": ("prompt_tokens", "completion_tokens"),
}


def usage(route: str, variant: str) -> dict[str, Any] | None:
    i, o = KEYS[route]
    return {"none": None, "partial": {i: 7}, "zero": {i: 0, o: 0}, "full": {i: 7, o: 3}}[variant]


def body(route: str, variant: str, text: str) -> dict[str, Any]:
    u = usage(route, variant)
    b: dict[str, Any]
    if route == "anthropic":
        b = {
            "id": "msg_1",
            "model": "m",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
        }
    elif route == "openai":
        b = {
            "id": "r",
            "model": "m",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        }
    else:
        b = {
            "id": "c",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }
    if u is not None:
        b["usage"] = u
    return b


def frames(route: str, variant: str) -> str:
    u = usage(route, variant)
    events: list[dict[str, Any]]
    if route == "anthropic":
        start: dict[str, Any] = {"type": "message_start", "message": {"id": "msg_1", "model": "m"}}
        if u is not None and "input_tokens" in u:
            start["message"]["usage"] = {"input_tokens": u["input_tokens"]}
        delta: dict[str, Any] = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
        if u is not None and "output_tokens" in u:
            delta["usage"] = {"output_tokens": u["output_tokens"]}
        events = [
            start,
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
            {"type": "content_block_stop", "index": 0},
            delta,
            {"type": "message_stop"},
        ]
        return "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    if route == "openai":
        response: dict[str, Any] = {"status": "completed"}
        if u is not None:
            response["usage"] = u
        events = [
            {"type": "response.created", "response": {"model": "m"}},
            {"type": "response.output_text.delta", "item_id": "m1", "delta": "ok"},
            {"type": "response.completed", "response": response},
        ]
        return "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    finish: dict[str, Any] = {
        "id": "c",
        "model": "m",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    events = [
        {
            "id": "c",
            "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}],
        },
        finish,
    ]
    if u is not None:
        if route == "mistral":
            # Mistral reports usage on the chunk that carries the finish reason.
            finish["usage"] = u
        else:
            events.append({"id": "c", "model": "m", "choices": [], "usage": u})
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


class Reply:
    def __init__(self, route: str, variant: str, text: str = "ok") -> None:
        self.route, self.variant, self.text = route, variant, text

    def send(self, request: HttpRequest) -> HttpResponse:
        payload = json.dumps(body(self.route, self.variant, self.text)).encode("utf-8")
        return HttpResponse(status=200, headers={}, body=payload)

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(
            status=200, headers={}, chunks=iter([frames(self.route, self.variant)])
        )


EMBEDDING_USAGE: dict[str, dict[str, Any] | None] = {
    "none": None,
    "partial": {"prompt_tokens": 2},
    "zero": {"prompt_tokens": 0, "total_tokens": 0},
    "full": {"prompt_tokens": 2, "total_tokens": 2},
}


class EmbeddingsReply:
    def __init__(self, variant: str) -> None:
        self.variant = variant

    def send(self, request: HttpRequest) -> HttpResponse:
        b: dict[str, Any] = {"data": [{"index": 0, "embedding": [0.1]}], "model": "m"}
        u = EMBEDDING_USAGE[self.variant]
        if u is not None:
            b["usage"] = u
        return HttpResponse(status=200, headers={}, body=json.dumps(b).encode("utf-8"))
