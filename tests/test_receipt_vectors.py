"""One provider response as core receives it, before any tool runs.

Driven by the receipt section of the shared wire-id vectors
(tests/fixtures/wire-id-vectors.json, pinned by hash in test_unique_wire_ids),
entered where a provider's reply enters: the text path for a complete reply,
the stream for a streamed one. A refusal is the code core raises; recorded calls
are the calls core hands on.

This port runs no tool loop, so a complete reply that finished on tool calls
ends in ``tool_loop_not_supported`` once it is received; its recorded calls are
read from the provider's own reading of the reply, the one the text path uses.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from prism import HttpRequest, HttpResponse, Prism, PrismError, ToolCall, canonical
from prism.http import HttpStreamResponse
from prism.providers.anthropic.maps import map_tool_calls as anthropic_calls
from prism.providers.mistral.response import _map_tool_calls as mistral_calls
from prism.providers.openai.chat_completions import map_chat_tool_calls
from prism.providers.openai.maps import map_tool_calls as responses_calls
from prism.streaming.events import ToolCallEvent

VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "wire-id-vectors.json").read_bytes().decode("utf-8")
)
RECEIPTS = VECTORS["core"]["receipt"]["vectors"]

ROUTES: dict[str, tuple[str, dict[str, Any]]] = {
    "anthropic": ("anthropic", {}),
    "openai-responses": ("openai", {}),
    "openai-chat": ("openai", {"api_format": "chat_completions"}),
    "mistral": ("mistral", {}),
}


class _Transport:
    def __init__(self, body: Any = None, frames: str = "") -> None:
        self.body = body
        self.frames = frames
        self.requests = 0

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests += 1
        return HttpResponse(status=200, body=canonical.encode(self.body).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.requests += 1
        return HttpStreamResponse(status=200, headers={}, chunks=iter([self.frames]))


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    yield


def _pending(provider: str, transport: _Transport) -> Any:
    name, config = ROUTES[provider]
    return (
        Prism.text()
        .using(name, "m", {**config, "transport": transport, "stream_transport": transport})
        .with_prompt("go")
    )


def _sse(events: list[Mapping[str, Any]]) -> str:
    return "".join(
        f"event: {event['event']}\ndata: {canonical.encode(event['data'])}\n\n" for event in events
    )


def _as_vector(provider: str, call: ToolCall) -> dict[str, Any]:
    shown: dict[str, Any] = {
        "id": call.id,
        "name": call.name,
        "arguments": call.decoded_arguments(),
    }
    if provider == "openai-responses":
        shown["call_id"] = call.result_id
    return shown


def _read_calls(provider: str, response: Mapping[str, Any]) -> list[ToolCall]:
    """The calls the provider's reading of a complete reply records."""
    if provider == "anthropic":
        return anthropic_calls([b for b in response["content"] if b.get("type") == "tool_use"])
    if provider == "openai-responses":
        return responses_calls([i for i in response["output"] if i.get("type") == "function_call"])
    message = response["choices"][0]["message"]
    if provider == "openai-chat":
        return map_chat_tool_calls(message.get("tool_calls"))
    return mistral_calls(message)


def _streamed(vector: Mapping[str, Any]) -> tuple[list[ToolCall], PrismError | None, int]:
    transport = _Transport(frames=_sse(vector["sse"]))
    calls: list[ToolCall] = []
    try:
        for event in _pending(vector["provider"], transport).as_stream():
            if isinstance(event, ToolCallEvent) and event.tool_call is not None:
                calls.append(event.tool_call)
    except PrismError as error:
        return calls, error, transport.requests
    return calls, None, transport.requests


@pytest.mark.parametrize("vector", RECEIPTS, ids=[vector["id"] for vector in RECEIPTS])
def test_every_receipt_vector_is_recorded_or_refused_as_pinned(vector: dict[str, Any]) -> None:
    provider = vector["provider"]
    expected = vector["expected"]

    if vector["delivery"] == "streamed":
        calls, error, requests = _streamed(vector)
        assert requests == 1
        if "refused" in expected:
            assert error is not None
            assert error.code == expected["refused"]
            return
        assert error is None
        assert [_as_vector(provider, call) for call in calls] == expected["calls"]
        return

    transport = _Transport(body=vector["response"])
    with pytest.raises(PrismError) as raised:
        _pending(provider, transport).as_text()
    assert transport.requests == 1

    if "refused" in expected:
        assert raised.value.code == expected["refused"]
        return
    assert raised.value.code == "tool_loop_not_supported"
    recorded = _read_calls(provider, vector["response"])
    assert [_as_vector(provider, call) for call in recorded] == expected["calls"]
