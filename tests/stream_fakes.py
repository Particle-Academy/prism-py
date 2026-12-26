"""Stream payloads, and what a caller receives from them."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from prism import Prism
from prism.errors import PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ErrorEvent, StreamEndEvent, TextDeltaEvent, ToolCallEvent


def ev(payload: dict[str, Any]) -> str:
    return "data: " + json.dumps(payload) + "\n\n"


START = ev(
    {
        "type": "message_start",
        "message": {"id": "msg_1", "model": "m", "usage": {"input_tokens": 3}},
    }
)
DELTA = ev(
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 4}}
)
STOP = ev({"type": "message_stop"})
ERROR = ev({"type": "error", "error": {"type": "overloaded_error", "message": "m"}})
NOT_JSON = "data: {not json\n\n"
TOOL: dict[str, Any] = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}


def block_start(index: Any, block: dict[str, Any]) -> str:
    return ev({"type": "content_block_start", "index": index, "content_block": block})


def block_json(index: Any, partial: str) -> str:
    return ev(
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial},
        }
    )


def block_text(index: Any, text: str) -> str:
    return ev(
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        }
    )


def block_stop(index: Any) -> str:
    return ev({"type": "content_block_stop", "index": index})


def call(index: Any, call_id: str = "toolu_1") -> list[str]:
    return [
        block_start(index, {**TOOL, "id": call_id}),
        block_json(index, '{"q":"a"}'),
        block_stop(index),
    ]


class Transport:
    """Hands over one payload per chunk and counts how many were read."""

    def __init__(self, chunks: list[str], fail: bool = False) -> None:
        self.chunks = chunks
        self.fail = fail
        self.pulled = 0

    def _chunks(self) -> Iterator[str]:
        for chunk in self.chunks:
            self.pulled += 1
            yield chunk
        if self.fail:
            raise ConnectionError("transport")

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=self._chunks())


ROUTES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "anthropic": ("anthropic", "claude-sonnet-5-5", {}),
    "openai": ("openai", "gpt-5", {}),
    "chat_completions": (
        "openai",
        "gpt-5",
        {"api_format": "chat_completions", "url": "https://llm.example.test/v1"},
    ),
    "mistral": ("mistral", "mistral-large-latest", {}),
}


def received(
    chunks: list[str], fail: bool = False, route: str = "anthropic"
) -> tuple[list[Any], int]:
    """The events a caller receives, as plain values, and how many chunks were read."""
    transport = Transport(chunks, fail)
    provider, model, extra = ROUTES[route]
    out: list[Any] = []
    try:
        for event in (
            Prism.text()
            .using(provider, model, {"api_key": "k", "stream_transport": transport, **extra})
            .with_prompt("p")
            .as_stream()
        ):
            if isinstance(event, ToolCallEvent):
                assert event.tool_call is not None
                out.append(("call", event.tool_call.id, event.tool_call.name))
            elif isinstance(event, ErrorEvent):
                out.append(("error", event.code))
            elif isinstance(event, StreamEndEvent):
                usage = event.usage
                out.append(
                    (
                        "end",
                        event.finish_reason.value,
                        None if usage is None else (usage.prompt_tokens, usage.completion_tokens),
                        getattr(event, "usage_missing", None),
                    )
                )
            elif isinstance(event, TextDeltaEvent):
                out.append(("text", event.delta))
    except PrismError as error:
        out.append(("raised", error.code))
    except ConnectionError:
        out.append(("raised", "transport"))
    return out, transport.pulled
