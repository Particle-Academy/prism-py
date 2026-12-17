"""A declared provider tool is sent as declared, or nothing is sent.

Anthropic carries a provider tool as ``{type, name, ...options}``, as the
reference sends it. A map with no provider-tools mapping refuses the request
rather than drop the tool. Every assertion reads the request SENT.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from prism import (
    HttpRequest,
    HttpResponse,
    Prism,
    PrismError,
    ProviderTool,
    canonical,
)
from prism.http import HttpStreamResponse, UrllibStreamTransport, UrllibTransport
from prism.schema import ObjectSchema, StringSchema

ANTHROPIC_OK: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "{}"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
CHAT_OK: dict[str, Any] = {
    "id": "c",
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}
SCHEMA = ObjectSchema("person", "A person", (StringSchema("name", "Their name"),), ())

#: The map has no provider-tools mapping: (name, provider, model, config).
UNSUPPORTED = [
    ("mistral", "mistral", "mistral-large-latest", {}),
    ("openai-chat", "openai", "gpt-test", {"api_format": "chat_completions"}),
]


class Recorder:
    def __init__(self) -> None:
        self.requests: list[HttpRequest] = []
        self.reply: dict[str, Any] = ANTHROPIC_OK


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    recording = Recorder()

    def send(self: UrllibTransport, request: HttpRequest) -> HttpResponse:
        recording.requests.append(request)
        return HttpResponse(status=200, body=canonical.encode(recording.reply).encode("utf-8"))

    def stream(self: UrllibStreamTransport, request: HttpRequest) -> HttpStreamResponse:
        recording.requests.append(request)
        return HttpStreamResponse(status=200, headers={}, chunks=iter([]))

    monkeypatch.setattr(UrllibTransport, "send", send)
    monkeypatch.setattr(UrllibStreamTransport, "stream", stream)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    yield recording


def _anthropic_tools(recorder: Recorder, tools: list[ProviderTool]) -> list[Any]:
    recorder.reply = ANTHROPIC_OK
    (
        Prism.text()
        .using("anthropic", "claude-sonnet-5-5")
        .with_prompt("q")
        .with_provider_tools(tools)
        .as_text()
    )
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    sent: list[Any] = json.loads(body.decode("utf-8"))["tools"]
    return sent


@pytest.mark.parametrize("version", ["web_fetch_20250910", "web_fetch_20260209"])
def test_anthropic_sends_a_provider_tool_as_declared(recorder: Recorder, version: str) -> None:
    tool = ProviderTool(
        version,
        "web_fetch",
        {"max_uses": 5, "allowed_domains": ["example.com"], "citations": {"enabled": True}},
    )

    assert _anthropic_tools(recorder, [tool]) == [
        {
            "type": version,
            "name": "web_fetch",
            "max_uses": 5,
            "allowed_domains": ["example.com"],
            "citations": {"enabled": True},
        }
    ]


def test_anthropic_sends_provider_tools_before_the_callers_tools(recorder: Recorder) -> None:
    from prism import Tool

    tool = Tool("lookup", "Look up")
    recorder.reply = ANTHROPIC_OK
    (
        Prism.text()
        .using("anthropic", "claude-sonnet-5-5")
        .with_prompt("q")
        .with_tools([tool])
        .with_provider_tools([ProviderTool("web_search_20250305", "web_search")])
        .as_text()
    )
    body = recorder.requests[0].body
    assert body is not None
    names = [each["name"] for each in json.loads(body.decode("utf-8"))["tools"]]

    assert names == ["web_search", "lookup"]


@pytest.mark.parametrize("key", ["type", "name", "Type", "NAME"])
def test_an_option_naming_a_declared_key_is_refused_and_nothing_is_sent(
    recorder: Recorder, key: str
) -> None:
    tool = ProviderTool("web_fetch_20250910", "web_fetch", {key: "bash_20250124"})
    with pytest.raises(PrismError) as raised:
        _anthropic_tools(recorder, [tool])

    assert raised.value.code == "provider_tool_reserved_option"
    assert recorder.requests == []
    assert "bash" not in str(raised.value)


def _send_unsupported(route: Any, mode: str, tools: list[ProviderTool]) -> None:
    _name, provider, model, config = route
    if mode == "structured":
        (
            Prism.structured()
            .using(provider, model, dict(config))
            .with_schema(SCHEMA)
            .with_prompt("q")
            .with_provider_tools(tools)
            .as_structured()
        )
        return
    pending = Prism.text().using(provider, model, dict(config)).with_prompt("q")
    pending = pending.with_provider_tools(tools)
    if mode == "stream":
        for _event in pending.as_stream():
            pass
    else:
        pending.as_text()


@pytest.mark.parametrize("mode", ["text", "stream", "structured"])
@pytest.mark.parametrize("route", UNSUPPORTED, ids=[route[0] for route in UNSUPPORTED])
def test_a_map_with_no_provider_tools_refuses_and_sends_nothing(
    recorder: Recorder, route: Any, mode: str
) -> None:
    recorder.reply = CHAT_OK
    with pytest.raises(PrismError) as raised:
        _send_unsupported(route, mode, [ProviderTool("web_search_preview")])

    assert raised.value.code == "provider_tools_unsupported"
    assert recorder.requests == []


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("web" + chr(0x0A) + "search", "web" + chr(0x5C) + "u000asearch"),
        ("web" + chr(0x202E) + "hcraes", "web" + chr(0x5C) + "u202ehcraes"),
        ("w" + chr(0x2028) + chr(0xFEFF) + chr(0x7F) + chr(0x85), None),
    ],
    ids=["newline", "bidi", "separators"],
)
def test_the_refusal_shows_the_tool_escaped(recorder: Recorder, name: str, shown: str) -> None:
    with pytest.raises(PrismError) as raised:
        _send_unsupported(UNSUPPORTED[0], "text", [ProviderTool(name)])

    message = raised.value.message
    if shown is not None:
        assert shown in message
    for code_point in (0x0A, 0x202E, 0x2028, 0xFEFF, 0x7F, 0x85):
        assert chr(code_point) not in message
    assert recorder.requests == []


def test_the_refusal_shows_at_most_128_characters_of_the_tool(recorder: Recorder) -> None:
    name = "a" * 129 + "b" * 10_240
    with pytest.raises(PrismError) as raised:
        _send_unsupported(UNSUPPORTED[0], "text", [ProviderTool(name)])

    message = raised.value.message
    assert "a" * 128 in message
    assert "a" * 129 not in message
    assert "ab" not in message
    assert "bb" not in message
    assert len(message) < 400
