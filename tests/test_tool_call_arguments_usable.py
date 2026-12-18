"""Tool call arguments are usable only as a JSON object, or as empty text.

Empty text compares as ``{}``. Anything else is malformed: no arguments at
all, null, a number, a list, text that decodes to anything but an object,
text that cannot be decoded, and numbers that are not finite. A malformed
call is recorded as such and never runs as ``{}``: unanswered it is refused,
answered it is sent back with no arguments.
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
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.http import HttpStreamResponse
from prism.streaming.events import ToolCallEvent
from prism.value_objects import Message

USABLE: list[Any] = [
    pytest.param({}, {}, id="empty-mapping"),
    pytest.param({"q": 1}, {"q": 1}, id="mapping"),
    pytest.param("", {}, id="empty-text"),
    pytest.param("{}", {}, id="empty-object-text"),
    pytest.param('{"q":1}', {"q": 1}, id="object-text"),
]

MALFORMED: list[Any] = [
    pytest.param(None, id="none"),
    pytest.param("null", id="null-text"),
    pytest.param("0", id="zero-text"),
    pytest.param("1", id="number-text"),
    pytest.param("true", id="true-text"),
    pytest.param("[]", id="empty-list-text"),
    pytest.param([], id="empty-list"),
    pytest.param("[{}]", id="list-text"),
    pytest.param('"x"', id="string-text"),
    pytest.param('"{}"', id="text-of-an-object-text"),
    pytest.param("{bad", id="unparsable"),
    pytest.param('{"a":NaN}', id="nan"),
    pytest.param('{"a":Infinity}', id="infinity"),
    pytest.param('{"a":1e400}', id="overflow"),
]


@pytest.mark.parametrize(("arguments", "decoded"), USABLE)
def test_an_object_or_empty_text_is_usable(arguments: Any, decoded: dict[str, Any]) -> None:
    call = ToolCall("c1", "p", arguments)
    assert not call.has_malformed_arguments()
    assert call.decoded_arguments() == decoded


@pytest.mark.parametrize("arguments", MALFORMED)
def test_anything_else_is_malformed_and_never_read_as_no_arguments(arguments: Any) -> None:
    call = ToolCall("c1", "p", arguments)
    assert call.has_malformed_arguments()
    with pytest.raises(PrismError) as raised:
        call.decoded_arguments()
    assert raised.value.code == "malformed_tool_call_arguments"
    assert call.to_dict().get("arguments_malformed") is True


@pytest.mark.parametrize("value", [None, 0, 1.5, False, [], [1], "x"], ids=repr)
def test_a_value_a_provider_sends_that_is_not_an_object_is_malformed(value: Any) -> None:
    assert ToolCall("c1", "p", ToolCall.storable_arguments(value)).has_malformed_arguments()


# ---------------------------------------------------------------------------
# Received: the arguments field absent, null, or not an object
# ---------------------------------------------------------------------------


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


class StreamTransport:
    def __init__(self, frames: list[str]) -> None:
        self.frames = frames

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=iter(["".join(self.frames)]))


def _data(events: list[dict[str, Any]]) -> list[str]:
    return [f"data: {canonical.encode(event)}\n\n" for event in events]


ABSENT = object()

#: How a field is given: (label, value); ABSENT leaves the field out.
TEXT_FIELDS: list[Any] = [
    pytest.param(ABSENT, True, id="absent"),
    pytest.param(None, True, id="null"),
    pytest.param("null", True, id="null-text"),
    pytest.param("0", True, id="zero-text"),
    pytest.param("[]", True, id="empty-list-text"),
    pytest.param('"x"', True, id="string-text"),
    pytest.param("{bad", True, id="unparsable"),
    pytest.param("", False, id="empty-text"),
    pytest.param('{"q":1}', False, id="object-text"),
]


def _with(field: str, value: Any, base: dict[str, Any]) -> dict[str, Any]:
    return base if value is ABSENT else {**base, field: value}


def _chat_body(arguments: Any) -> dict[str, Any]:
    function = _with("arguments", arguments, {"name": "p"})
    return {
        "id": "c",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "tool_calls": [{"id": "abcDEF123", "type": "function", "function": function}],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _chat_frames(arguments: Any) -> list[str]:
    function = _with("arguments", arguments, {"name": "p"})
    call = {"index": 0, "id": "abcDEF123", "type": "function", "function": function}
    return [
        *_data(
            [
                {
                    "id": "c",
                    "model": "m",
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}
                    ],
                },
                {
                    "id": "c",
                    "model": "m",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
        ),
        "data: [DONE]\n\n",
    ]


def _responses_item(arguments: Any) -> dict[str, Any]:
    return _with(
        "arguments",
        arguments,
        {"type": "function_call", "id": "fc_1", "call_id": "k1", "name": "p"},
    )


def _responses_body(arguments: Any) -> dict[str, Any]:
    return {
        "id": "r",
        "model": "m",
        "status": "completed",
        "output": [
            {**_responses_item(arguments), "status": "completed"},
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok"}],
            },
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _responses_frames(arguments: Any) -> list[str]:
    return _data(
        [
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": _responses_item(arguments),
            },
            {
                "type": "response.completed",
                "response": {"status": "completed", "usage": {"input_tokens": 1}},
            },
        ]
    )


ROUTES = {
    "openai-chat": ("openai", {"api_format": "chat_completions"}, _chat_body, _chat_frames),
    "mistral": ("mistral", {}, _chat_body, _chat_frames),
    "openai-responses": ("openai", {}, _responses_body, _responses_frames),
}


def _received(route: str, delivery: str, arguments: Any) -> ToolCall:
    provider, config, body, frames = ROUTES[route]
    if delivery == "complete":
        response = (
            Prism.text()
            .using(provider, "m", {**config, "transport": Transport(body(arguments))})
            .with_prompt("go")
            .as_text()
        )
        assert len(response.tool_calls) == 1
        return response.tool_calls[0]
    calls = [
        event.tool_call
        for event in Prism.text()
        .using(provider, "m", {**config, "stream_transport": StreamTransport(frames(arguments))})
        .with_prompt("go")
        .as_stream()
        if isinstance(event, ToolCallEvent)
    ]
    assert len(calls) == 1
    return calls[0]


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
@pytest.mark.parametrize(("arguments", "malformed"), TEXT_FIELDS)
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_received_calls_arguments_are_usable_only_as_an_object_or_empty_text(
    route: str, delivery: str, arguments: Any, malformed: bool
) -> None:
    call = _received(route, delivery, arguments)
    assert call.has_malformed_arguments() is malformed
    assert (call.to_dict().get("arguments_malformed") is True) is malformed


#: An Anthropic block's input: (value, malformed); ABSENT leaves it out.
INPUTS: list[Any] = [
    pytest.param(ABSENT, True, id="absent"),
    pytest.param(None, True, id="null"),
    pytest.param([], True, id="empty-list"),
    pytest.param(0, True, id="zero"),
    pytest.param("x", True, id="text"),
    pytest.param({}, False, id="empty-object"),
    pytest.param({"q": 1}, False, id="object"),
]


@pytest.mark.parametrize(("given", "malformed"), INPUTS)
def test_a_received_anthropic_calls_input_is_usable_only_as_an_object(
    given: Any, malformed: bool
) -> None:
    block = _with("input", given, {"type": "tool_use", "id": "toolu_1", "name": "p"})
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [block],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    response = (
        Prism.text()
        .using("anthropic", "m", {"transport": Transport(body)})
        .with_prompt("go")
        .as_text()
    )
    assert response.tool_calls[0].has_malformed_arguments() is malformed


@pytest.mark.parametrize(
    ("start", "malformed"),
    [
        pytest.param(ABSENT, True, id="absent"),
        pytest.param(None, True, id="null"),
        pytest.param({}, False, id="empty-object"),
    ],
)
def test_a_streamed_anthropic_call_with_no_input_streamed_is_usable_only_as_an_object(
    start: Any, malformed: bool
) -> None:
    block = _with("input", start, {"type": "tool_use", "id": "toolu_1", "name": "p"})
    frames = _data(
        [
            {"type": "message_start", "message": {"id": "msg_1", "model": "m", "usage": {}}},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        ]
    )
    calls = [
        event.tool_call
        for event in Prism.text()
        .using("anthropic", "m", {"stream_transport": StreamTransport(frames)})
        .with_prompt("go")
        .as_stream()
        if isinstance(event, ToolCallEvent)
    ]
    assert len(calls) == 1
    assert calls[0].has_malformed_arguments() is malformed


# ---------------------------------------------------------------------------
# Replayed: refused unanswered, sent with no arguments when answered
# ---------------------------------------------------------------------------

REPLAY_ROUTES = {
    "anthropic": ("anthropic", {}),
    "openai-responses": ("openai", {}),
    "openai-chat": ("openai", {"api_format": "chat_completions"}),
    "mistral": ("mistral", {}),
}

_CHAT_OK = {
    "id": "c",
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}
_OK = {
    "anthropic": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "openai-responses": _responses_body("{}") | {"output": _responses_body("{}")["output"][1:]},
    "openai-chat": _CHAT_OK,
    "mistral": _CHAT_OK,
}


def _replay(route: str, messages: list[Message]) -> dict[str, Any]:
    provider, config = REPLAY_ROUTES[route]
    transport = Transport(_OK[route])
    Prism.text().using(provider, "m", {**config, "transport": transport}).with_messages(
        messages
    ).as_text()
    body = transport.requests[0].body
    assert body is not None
    sent: dict[str, Any] = json.loads(body.decode("utf-8"))
    return sent


def _call(route: str, arguments: Any) -> ToolCall:
    return ToolCall(
        "abcDEF123" if route == "mistral" else "c1",
        "p",
        arguments,
        "k1" if route == "openai-responses" else None,
    )


_REPLAYED_MALFORMED = ["null", "0", "[]", '"x"', None, []]


@pytest.mark.parametrize("arguments", _REPLAYED_MALFORMED, ids=repr)
@pytest.mark.parametrize("route", sorted(REPLAY_ROUTES))
def test_an_unanswered_call_with_arguments_that_are_no_object_is_refused(
    route: str, arguments: Any
) -> None:
    messages: list[Message] = [UserMessage("go"), AssistantMessage("", [_call(route, arguments)])]
    with pytest.raises(PrismError) as raised:
        _replay(route, [*messages, UserMessage("z")])
    assert raised.value.code == "malformed_tool_call_arguments"


def _sent_arguments(route: str, body: dict[str, Any]) -> list[Any]:
    if route == "anthropic":
        return [b["input"] for b in body["messages"][1]["content"] if b.get("type") == "tool_use"]
    if route == "openai-responses":
        return [
            json.loads(i["arguments"]) for i in body["input"] if i.get("type") == "function_call"
        ]
    return [json.loads(c["function"]["arguments"]) for c in body["messages"][1]["tool_calls"]]


@pytest.mark.parametrize("arguments", _REPLAYED_MALFORMED, ids=repr)
@pytest.mark.parametrize("route", sorted(REPLAY_ROUTES))
def test_an_answered_call_with_arguments_that_are_no_object_is_sent_with_none(
    route: str, arguments: Any
) -> None:
    call = _call(route, arguments)
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult(call.id, "p", {}, "ok", tool_call_result_id=call.result_id)]),
    ]
    assert _sent_arguments(route, _replay(route, messages)) == [{}]
