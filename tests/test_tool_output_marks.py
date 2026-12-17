"""Tool output carries no cache marks on ANY provider (G-391.2).

A gateway that speaks OpenAI's wire format (OpenRouter, Requesty) honours a
``cache_control`` on a content part for an Anthropic model, and a Chat
Completions or Mistral tool message carries the tool's result as returned. So
a tool returning content parts that hold marks would place breakpoints the
caller never asked for. Every assertion reads the request SENT.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from typing import Any

import pytest

import prism.registry
from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
    configure_providers,
)
from prism.http import UrllibTransport
from prism.value_objects import Message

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
CHAT_OK: dict[str, Any] = {
    "id": "c",
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}
ANTHROPIC_OK: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}

#: (name, provider key, model, per-call config, reply)
ROUTES: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = [
    ("openrouter", "openrouter-test", "anthropic/claude-sonnet-5-5", {}, CHAT_OK),
    ("requesty", "requesty-test", "anthropic/claude-sonnet-5-5", {}, CHAT_OK),
    ("responses-gateway", "responses-gateway-test", "anthropic/claude-sonnet-5-5", {}, OPENAI_OK),
    ("openai-chat", "openai", "gpt-test", {"api_format": "chat_completions"}, CHAT_OK),
    ("openai-responses", "openai", "gpt-test", {}, OPENAI_OK),
    ("mistral", "mistral", "mistral-large-latest", {}, CHAT_OK),
    ("anthropic", "anthropic", "claude-sonnet-5-5", {}, ANTHROPIC_OK),
]


class Recorder:
    def __init__(self) -> None:
        self.requests: list[HttpRequest] = []
        self.reply: dict[str, Any] = CHAT_OK

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        return HttpResponse(status=200, body=canonical.encode(self.reply).encode("utf-8"))


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    recording = Recorder()

    def send(self: UrllibTransport, request: HttpRequest) -> HttpResponse:
        return recording.send(request)

    monkeypatch.setattr(UrllibTransport, "send", send)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    saved = dict(prism.registry._FACTORIES)
    configure_providers(
        {
            "openrouter-test": {
                "driver": "openai-compatible",
                "url": "https://openrouter.example.test/api/v1",
                "api_key": "k",
            },
            "requesty-test": {
                "driver": "openai-compatible",
                "url": "https://requesty.example.test/v1",
                "api_key": "k",
            },
            "responses-gateway-test": {
                "driver": "openai-compatible",
                "url": "https://gateway.example.test/v1",
                "api_key": "k",
                "api_format": "responses",
            },
        },
        replace=True,
    )
    yield recording
    prism.registry._FACTORIES.clear()
    prism.registry._FACTORIES.update(saved)


def _marked_parts() -> list[dict[str, Any]]:
    return [
        {"type": "text", "text": f"part {index}", "cache_control": {"type": "ephemeral"}}
        for index in range(5)
    ]


def _answered(result: Any) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, result)]),
    ]


def _send(
    recorder: Recorder,
    route: tuple[str, str, str, dict[str, Any], dict[str, Any]],
    messages: list[Message],
) -> str:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    Prism.text().using(provider, model, dict(config)).with_messages(messages).as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    return body.decode("utf-8")


def _marks(body: str) -> int:
    """Marks in the body as JSON keys (an escaped one inside a string is text)."""
    count = 0
    stack: list[Any] = [json.loads(body)]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            count += "cache_control" in current
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return count


def _stripped_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "tool output" in record.getMessage() and "stripped" in record.getMessage()
    ]


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_five_marks_nested_in_a_tool_result_never_reach_the_wire(
    recorder: Recorder,
    route: tuple[str, str, str, dict[str, Any], dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = _marked_parts()
    before = copy.deepcopy(result)

    with caplog.at_level("WARNING", logger="prism"):
        body = _send(recorder, route, _answered(result))

    assert _marks(body) == 0
    assert "cache_control" not in body
    # The tool's text still goes: only the marks come out.
    assert "part 4" in body
    assert _stripped_lines(caplog) == [
        "Prism cache marks in tool output stripped: location=messages.2.tool_results.0 count=5"
    ]
    assert result == before


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_marks_are_stripped_however_deep_in_an_object_result(
    recorder: Recorder, route: tuple[str, str, str, dict[str, Any], dict[str, Any]]
) -> None:
    result = {
        "rows": [{"nested": {"list": _marked_parts()}}],
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }

    body = _send(recorder, route, _answered(result))

    assert "cache_control" not in body


def test_a_mark_the_caller_put_on_its_own_user_message_stays(recorder: Recorder) -> None:
    route = next(each for each in ROUTES if each[1] == "mistral")
    messages = _answered(_marked_parts())
    messages[0] = UserMessage("q", additional_attributes={"cache_control": {"type": "ephemeral"}})

    body = _send(recorder, route, messages)

    assert json.loads(body)["messages"][0]["cache_control"] == {"type": "ephemeral"}
    assert _marks(body) == 1


def test_a_mark_the_caller_placed_on_a_tool_result_through_the_cache_api_stays(
    recorder: Recorder,
) -> None:
    route = next(each for each in ROUTES if each[1] == "anthropic")
    messages = _answered(_marked_parts())
    messages[2] = messages[2].with_provider_options({"cacheType": "ephemeral"})

    body = _send(recorder, route, messages)

    assert json.loads(body)["messages"][2]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert _marks(body) == 1


def test_the_callers_own_fifth_mark_is_still_refused(recorder: Recorder) -> None:
    def marked(text: str) -> UserMessage:
        return UserMessage(text).with_provider_options({"cacheType": "ephemeral"})

    messages: list[Message] = [
        marked("a"),
        AssistantMessage("b"),
        marked("c"),
        AssistantMessage("d"),
        marked("e"),
        AssistantMessage("f"),
        marked("g"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage(
            [ToolResult("call_1", "lookup", {}, _marked_parts())]
        ).with_provider_options({"cacheType": "ephemeral"}),
    ]
    recorder.reply = ANTHROPIC_OK
    with pytest.raises(PrismError) as raised:
        Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(messages).as_text()

    assert raised.value.code == "cache_breakpoint_conflict"
    assert recorder.requests == []


def test_every_registered_provider_sends_no_mark_from_tool_output(recorder: Recorder) -> None:
    keys = sorted({"anthropic", "mistral", "openai", *prism.registry._FACTORIES})
    assert {"openrouter-test", "requesty-test", "responses-gateway-test"} <= set(keys)
    for key in keys:
        route = next((each for each in ROUTES if each[1] == key), (key, key, "m", {}, CHAT_OK))
        result = {"parts": _marked_parts(), "cache_control": {"type": "ephemeral"}}
        body = _send(recorder, route, _answered(result))
        assert "cache_control" not in body, key


def _marked_result() -> ToolResultMessage:
    return ToolResultMessage([ToolResult("call_1", "lookup", {}, _marked_parts())])


def _start() -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
    ]


def test_appending_to_the_callers_list_after_the_request_was_built_sends_no_mark(
    recorder: Recorder,
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    messages = _start()
    request = Request(model="mistral-large-latest", messages=messages)
    messages.append(_marked_result())

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
    assert len(request.messages) == 2


def test_the_messages_a_request_holds_cannot_be_appended_to() -> None:
    from prism.text.request import Request

    request = Request(model="m", messages=_start())

    with pytest.raises(AttributeError):
        request.messages.append(_marked_result())  # type: ignore[attr-defined]
    assert len(request.messages) == 2


def test_a_tool_result_added_with_add_message_is_stripped(recorder: Recorder) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    request = Request(model="mistral-large-latest", messages=_start())
    request.add_message(_marked_result())

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
    assert len(request.dropped_cache_marks()) == 5
    with pytest.raises(AttributeError):
        request.messages.append(_marked_result())  # type: ignore[attr-defined]


# The tuple is a copy, but the tool output inside it is the caller's object:
# a mark written INTO that output after the build is the same bypass, one
# level down. The strip has to see the output as it is when it is sent.
def _clean_result(output: dict[str, Any]) -> list[Message]:
    return [*_start(), ToolResultMessage([ToolResult("call_1", "lookup", {}, output)])]


def test_a_mark_written_into_tool_output_after_the_build_is_not_sent(
    recorder: Recorder,
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    output: dict[str, Any] = {"text": "clean"}
    request = Request(model="mistral-large-latest", messages=_clean_result(output))
    assert request.messages
    output["cache_control"] = {"type": "ephemeral"}

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
    assert len(request.dropped_cache_marks()) == 1


def test_a_mark_written_into_output_the_request_handed_out_is_not_sent(
    recorder: Recorder,
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    request = Request(model="mistral-large-latest", messages=_clean_result({"text": "clean"}))
    held = request.messages[2]
    assert isinstance(held, ToolResultMessage)
    result = held.tool_results[0].result
    assert isinstance(result, dict)
    result["cache_control"] = {"type": "ephemeral"}

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
