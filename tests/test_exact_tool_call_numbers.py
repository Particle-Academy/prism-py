"""A tool call's numbers reach the provider and the tool as the model wrote them.

Where the wire carries arguments as text (OpenAI Responses, Chat Completions,
Mistral) the text is sent byte for byte, every number as written. Where it
carries them as an object (Anthropic), and where a tool is handed them, a number
spelled as a float that stands for an integer past 2^53 no float holds exactly
is refused with ``unsafe_integer`` rather than handed on changed. A fraction is
not such a number, nor is an integer a float holds exactly at any magnitude.

Every assertion reads what was sent, the refusal raised before anything was,
or the stored record.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send, wire_messages

from prism import (
    AssistantMessage,
    HttpRequest,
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

#: Literals standing for an integer past 2^53 that no float holds exactly.
INEXACT = {
    "float-spelled": "9007199254740993.0",
    "exponent-spelled": "9.007199254740993e15",
    "negative": "-9007199254740993.0",
    "one-and-a-half-e300": "1.5e300",
    "one-e300": "1e300",
}

#: Literals a float holds exactly, or that are no integer, with the value an
#: object wire carries for each.
EXACT: dict[str, tuple[str, Any]] = {
    "one-e20": ("1e20", 100000000000000000000),
    "fraction": ("0.1", 0.1),
    "two-to-the-53-float": ("9007199254740992.0", 9007199254740992),
    "integer-past-two-to-the-53": ("9007199254740993", 9007199254740993),
    "whole-float": ("1.0", 1),
}

TEXT_ROUTES = [route for route in ROUTES if route != "anthropic"]


def _answered(arguments: str) -> list[Message]:
    call_id = "call_1"
    return [
        UserMessage("go"),
        AssistantMessage("", tool_calls=[ToolCall(call_id, "probe", arguments, call_id)]),
        ToolResultMessage([ToolResult(call_id, "probe", {}, "ok", tool_call_result_id=call_id)]),
        UserMessage("next"),
    ]


def _sent_arguments(route: str, body: dict[str, Any]) -> Any:
    for item in wire_messages(route, body):
        if route == "openai" and item.get("type") == "function_call":
            return item["arguments"]
        for call in item.get("tool_calls", []) if isinstance(item, dict) else []:
            return call["function"]["arguments"]
        content = item.get("content") if isinstance(item, dict) else None
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                return block["input"]
    raise AssertionError("no call was sent")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("literal", INEXACT.values(), ids=INEXACT.keys())
def test_an_object_wire_refuses_an_integer_no_float_holds(literal: str, entry: str) -> None:
    outcome = send("anthropic", _answered(f'{{"n":{literal}}}'), entry=entry)

    assert outcome.refused == "unsafe_integer"
    assert outcome.requests == 0


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("literal", "carried"), EXACT.values(), ids=EXACT.keys())
def test_an_object_wire_carries_a_number_a_float_holds(
    literal: str, carried: Any, entry: str
) -> None:
    outcome = send("anthropic", _answered(f'{{"n":{literal}}}'), entry=entry)

    assert outcome.refused is None
    assert outcome.body is not None
    sent = _sent_arguments("anthropic", outcome.body)
    assert sent == {"n": carried}
    assert type(sent["n"]) is type(carried)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", TEXT_ROUTES)
@pytest.mark.parametrize(
    "literal",
    [*INEXACT.values(), *(literal for literal, _ in EXACT.values()), "-0.0", "1e2"],
)
def test_a_text_wire_sends_the_arguments_byte_for_byte(
    route: str, literal: str, entry: str
) -> None:
    text = f'{{"n":{literal}}}'
    outcome = send(route, _answered(text), entry=entry)

    assert outcome.refused is None
    assert outcome.body is not None
    assert _sent_arguments(route, outcome.body) == text


@pytest.mark.parametrize("literal", INEXACT.values(), ids=INEXACT.keys())
def test_a_tool_is_never_handed_a_changed_number(literal: str) -> None:
    call = ToolCall("c", "probe", f'{{"n":{literal}}}')

    with pytest.raises(PrismError) as raised:
        call.decoded_arguments()

    assert raised.value.code == "unsafe_integer"


@pytest.mark.parametrize(("literal", "carried"), EXACT.values(), ids=EXACT.keys())
def test_a_tool_is_handed_a_number_a_float_holds(literal: str, carried: Any) -> None:
    assert ToolCall("c", "probe", f'{{"n":{literal}}}').decoded_arguments() == {"n": carried}


@pytest.mark.parametrize("literal", INEXACT.values(), ids=INEXACT.keys())
def test_a_call_holding_such_an_integer_is_stored_as_written(literal: str) -> None:
    text = f'{{"n":{literal}}}'
    record = ToolCall("c", "probe", text, "c").to_dict()

    assert record["arguments"] == text
    assert "arguments_malformed" not in record
    assert ToolCall.from_dict(json.loads(canonical.encode(record))).arguments == text


# ---------------------------------------------------------------------------
# On receipt: a streamed call holding such an integer is never handed on
# ---------------------------------------------------------------------------


class _Frames:
    def __init__(self, frames: list[str]) -> None:
        self.frames = frames

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=iter(["".join(self.frames)]))


def _data(events: list[dict[str, Any]]) -> list[str]:
    return [f"data: {canonical.encode(event)}\n\n" for event in events]


def _streamed(route: str, arguments: str) -> list[str]:
    if route == "anthropic":
        return _data(
            [
                {"type": "message_start", "message": {"id": "msg_1", "model": "m", "usage": {}}},
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "t1", "name": "probe", "input": {}},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": arguments},
                },
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
                {"type": "message_stop"},
            ]
        )
    if route == "openai":
        return _data(
            [
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "probe",
                        "arguments": arguments,
                    },
                },
                {
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    },
                },
            ]
        )
    call_id = "abcDEF123" if route == "mistral" else "call_1"
    return [
        *_data(
            [
                {
                    "id": "c",
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": "probe", "arguments": arguments},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "c",
                    "model": "m",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                },
            ]
        ),
        "data: [DONE]\n\n",
    ]


def _stream(route: str, arguments: str) -> tuple[list[Any], PrismError | None]:
    transport = _Frames(_streamed(route, arguments))
    provider = "openai" if route == "chat_completions" else route
    config: dict[str, Any] = {"api_key": "k", "stream_transport": transport}
    if route == "chat_completions":
        config["api_format"] = "chat_completions"
    events: list[Any] = []
    try:
        for event in Prism.text().using(provider, "m", config).with_prompt("go").as_stream():
            events.append(event)
    except PrismError as error:
        return events, error
    return events, None


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("literal", INEXACT.values(), ids=INEXACT.keys())
def test_a_streamed_call_holding_such_an_integer_is_refused_on_receipt(
    route: str, literal: str
) -> None:
    events, error = _stream(route, f'{{"n":{literal}}}')

    assert error is not None
    assert error.code == "unsafe_integer"
    assert not any(isinstance(event, ToolCallEvent) for event in events)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("literal", "carried"), EXACT.values(), ids=EXACT.keys())
def test_a_streamed_call_holding_a_number_a_float_holds_is_handed_on(
    route: str, literal: str, carried: Any
) -> None:
    events, error = _stream(route, f'{{"n":{literal}}}')

    assert error is None
    calls = [event.tool_call for event in events if isinstance(event, ToolCallEvent)]
    assert [call.decoded_arguments() for call in calls] == [{"n": carried}]
