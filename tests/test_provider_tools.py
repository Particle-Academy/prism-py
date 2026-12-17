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
OPENAI_OK: dict[str, Any] = {
    "id": "resp_1",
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
}
SCHEMA = ObjectSchema("person", "A person", (StringSchema("name", "Their name"),), ())

#: The map has no provider-tools mapping: (name, provider, model, config).
UNSUPPORTED = [
    ("mistral", "mistral", "mistral-large-latest", {}),
    ("openai-chat", "openai", "gpt-test", {"api_format": "chat_completions"}),
]
LABELS = {"mistral": "Mistral", "openai-chat": "OpenAI Chat Completions"}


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


def _reserved(key: str) -> str:
    return f"A provider tool option may not set `{key}`; set it on the provider tool itself."


@pytest.mark.parametrize(
    ("options", "key"),
    [
        ({"type": "bash_20250124"}, "type"),
        ({"name": "bash"}, "name"),
        ({"max_uses": 1, "name": "bash", "type": "bash_20250124"}, "type"),
    ],
)
def test_anthropic_refuses_an_option_setting_a_declared_key(
    recorder: Recorder, options: dict[str, Any], key: str
) -> None:
    tool = ProviderTool("web_fetch_20250910", "web_fetch", options)
    with pytest.raises(PrismError) as raised:
        _anthropic_tools(recorder, [tool])

    assert raised.value.code == "reserved_provider_tool_option"
    assert raised.value.message == _reserved(key)
    assert recorder.requests == []


def _responses_tools(recorder: Recorder, tools: list[ProviderTool]) -> list[Any]:
    recorder.reply = OPENAI_OK
    Prism.text().using("openai", "gpt-test").with_prompt("q").with_provider_tools(tools).as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    sent: list[Any] = json.loads(body.decode("utf-8"))["tools"]
    return sent


def test_openai_responses_refuses_an_option_setting_the_type(recorder: Recorder) -> None:
    tool = ProviderTool("web_search_preview", options={"type": "code_interpreter"})
    with pytest.raises(PrismError) as raised:
        _responses_tools(recorder, [tool])

    assert raised.value.code == "reserved_provider_tool_option"
    assert raised.value.message == _reserved("type")
    assert recorder.requests == []


def test_only_the_declared_keys_themselves_are_reserved(recorder: Recorder) -> None:
    """As the reference: keys are case-sensitive on the wire, so `Type` sets nothing declared."""
    tool = ProviderTool("web_fetch_20250910", "web_fetch", {"Type": "x", "NAME": "y"})

    assert _anthropic_tools(recorder, [tool]) == [
        {"type": "web_fetch_20250910", "name": "web_fetch", "Type": "x", "NAME": "y"}
    ]
    recorder.requests.clear()
    assert _responses_tools(recorder, [ProviderTool("web_search_preview", "n", {"name": 1})]) == [
        {"type": "web_search_preview", "name": 1}
    ]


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
    assert raised.value.message == (
        f"{LABELS[route[0]]} has no mapping for provider tools, so the request was not sent."
    )
    assert recorder.requests == []


@pytest.mark.parametrize(
    "declared",
    [
        "web" + chr(0x0A) + "search",
        "web" + chr(0x202E) + "hcraes",
        "w" + chr(0x2028) + chr(0xFEFF) + chr(0x7F) + chr(0x85),
        "a" * 10_240,
    ],
    ids=["newline", "bidi", "separators", "10kb"],
)
def test_a_refusal_shows_nothing_the_host_declared(recorder: Recorder, declared: str) -> None:
    with pytest.raises(PrismError) as unsupported:
        _send_unsupported(UNSUPPORTED[0], "text", [ProviderTool(declared, declared)])
    with pytest.raises(PrismError) as reserved:
        _anthropic_tools(recorder, [ProviderTool(declared, declared, {"name": declared})])

    assert unsupported.value.message == (
        "Mistral has no mapping for provider tools, so the request was not sent."
    )
    assert reserved.value.message == _reserved("name")
    assert recorder.requests == []
