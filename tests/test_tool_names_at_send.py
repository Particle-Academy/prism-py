"""A request whose tools include an empty or invisible name is refused before it is sent.

A tool name that is not a string, is empty, or is made only of the invisible
codepoints an empty id is read by is refused with ``invalid_tool_name``: when
the tool is registered, and again when the request body is built, so a name
changed after registration, or a request built without the builder, is
refused too. Nothing is sent. Chat Completions and Mistral structured output
send no tools at all, so there the request is sent with no tools key and the
name never reaches the wire. A visible name, U+180E included, is sent exactly
as given.

Assertions read only the refusal code, the number of requests that went out,
and the tools key and tool names in the body sent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from prism import HttpRequest, HttpResponse, Prism, PrismError
from prism.registry import resolve_provider
from prism.schema import ObjectSchema, StringSchema
from prism.structured.request import StructuredRequest
from prism.text.request import Request
from prism.tool import Tool
from prism.value_objects.messages import UserMessage

#: OpenAI Responses, OpenAI Chat Completions, Anthropic and Mistral.
ROUTES = {
    "openai": ("openai", "gpt-5", {}),
    "chat_completions": (
        "openai",
        "gpt-5",
        {"api_format": "chat_completions", "url": "https://llm.example.test/v1"},
    ),
    "anthropic": ("anthropic", "claude-sonnet-5-5", {}),
    "mistral": ("mistral", "mistral-large-latest", {}),
}
ENTRIES = ("text", "structured", "stream")
SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("answer", "The answer"),), ("answer",))

UNNAMED: list[Any] = [
    pytest.param("", id="empty"),
    pytest.param("​", id="U+200B"),
    pytest.param(" 　", id="U+0020-U+3000"),
    pytest.param("﻿", id="U+FEFF"),
    pytest.param(5, id="int"),
    pytest.param(None, id="None"),
]


class _Stop(BaseException):
    """Raised by the transport once a request is recorded."""


@dataclass
class _Recorder:
    sent: list[HttpRequest] = field(default_factory=list)

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        raise _Stop

    def stream(self, request: HttpRequest) -> Any:
        self.sent.append(request)
        raise _Stop


@dataclass
class _Outcome:
    refused: str | None
    requests: int
    names: list[Any] | None = None
    has_tools: bool = False
    raw: str = ""


def _config(route: str, recorder: _Recorder) -> dict[str, Any]:
    return {"api_key": "k", "transport": recorder, "stream_transport": recorder, **ROUTES[route][2]}


def _names(route: str, body: dict[str, Any]) -> list[Any]:
    tools = body.get("tools") or []
    if route in ("chat_completions", "mistral"):
        return [tool.get("function", {}).get("name") for tool in tools]
    return [tool.get("name") for tool in tools]


def _outcome(route: str, recorder: _Recorder, run: Any) -> _Outcome:
    try:
        run()
    except _Stop:
        pass
    except PrismError as error:
        return _Outcome(error.code, len(recorder.sent))
    raw = (recorder.sent[0].body or b"{}").decode("utf-8") if recorder.sent else "{}"
    body = json.loads(raw)
    return _Outcome(None, len(recorder.sent), _names(route, body), "tools" in body, raw)


#: Structured output on these routes sends no tools, so nothing reaches the wire.
TOOLLESS_STRUCTURED = {("chat_completions", "structured"), ("mistral", "structured")}


def _assert_not_on_the_wire(route: str, entry: str, name: Any, outcome: _Outcome) -> None:
    if (route, entry) in TOOLLESS_STRUCTURED:
        assert (outcome.refused, outcome.requests, outcome.has_tools) == (None, 1, False)
        if isinstance(name, str) and name:
            assert name not in outcome.raw
            assert json.dumps(name)[1:-1] not in outcome.raw
        return
    assert (outcome.refused, outcome.requests) == ("invalid_tool_name", 0)


def _send_after_rename(route: str, entry: str, name: Any) -> _Outcome:
    """Register a well-named tool, then rename it before the request is sent."""
    provider, model, _ = ROUTES[route]
    recorder = _Recorder()
    tool = Tool("lookup", "Looks things up")
    pending: Any = Prism.structured().with_schema(SCHEMA) if entry == "structured" else Prism.text()
    pending.using(provider, model, _config(route, recorder)).with_prompt("p").with_tools([tool])
    tool.name = name

    def run() -> None:
        if entry == "structured":
            pending.as_structured()
        elif entry == "stream":
            list(pending.as_stream())
        else:
            pending.as_text()

    return _outcome(route, recorder, run)


def _send_built_directly(route: str, entry: str, name: Any) -> _Outcome:
    """A request constructed without the builder, handed straight to the provider."""
    provider_key, model, _ = ROUTES[route]
    recorder = _Recorder()
    provider: Any = resolve_provider(provider_key, _config(route, recorder))
    tools = [Tool(name, "Looks things up")]
    messages: list[Any] = [UserMessage("p")]

    def run() -> None:
        if entry == "structured":
            provider.structured(
                StructuredRequest(model=model, messages=messages, tools=tools, schema=SCHEMA)
            )
        elif entry == "stream":
            list(provider.stream(Request(model=model, messages=messages, tools=tools)))
        else:
            provider.text(Request(model=model, messages=messages, tools=tools))

    return _outcome(route, recorder, run)


@pytest.mark.parametrize("entry", ("text", "structured"))
@pytest.mark.parametrize("name", UNNAMED)
def test_a_tool_with_an_empty_or_invisible_name_is_refused_when_registered(
    entry: str, name: Any
) -> None:
    pending: Any = Prism.structured() if entry == "structured" else Prism.text()
    with pytest.raises(PrismError) as raised:
        pending.with_tools([Tool(name, "Looks things up")])
    assert raised.value.code == "invalid_tool_name"


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", UNNAMED)
def test_a_tool_renamed_after_registration_to_an_empty_or_invisible_name_is_not_sent(
    route: str, entry: str, name: Any
) -> None:
    _assert_not_on_the_wire(route, entry, name, _send_after_rename(route, entry, name))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", UNNAMED)
def test_a_request_built_directly_with_an_empty_or_invisible_tool_name_is_not_sent(
    route: str, entry: str, name: Any
) -> None:
    _assert_not_on_the_wire(route, entry, name, _send_built_directly(route, entry, name))


KEPT = [
    pytest.param("lookup", id="visible"),
    pytest.param("᠎", id="U+180E"),
    pytest.param("look᠎up", id="U+180E-inside"),
]


@pytest.mark.parametrize("entry", ("text", "stream"))
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", KEPT)
def test_control_a_visible_name_is_sent_exactly(route: str, entry: str, name: str) -> None:
    for outcome in (
        _send_after_rename(route, entry, name),
        _send_built_directly(route, entry, name),
    ):
        assert (outcome.refused, outcome.requests, outcome.names) == (None, 1, [name])
