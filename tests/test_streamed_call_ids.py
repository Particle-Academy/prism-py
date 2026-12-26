"""A streamed OpenAI Responses tool call goes back under its own ``call_id``.

A streamed call has its ``call_id`` as its id, no result id and no item id. These
read the ``input`` array of the request that follows, every field of it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Message,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpStreamResponse
from prism.providers.openai.maps import map_messages
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import ToolCallEvent
from prism.value_objects.messages import message_from_dict

QUESTION = {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]}


class RequestRecordedError(Exception):
    """The request is recorded, and goes no further."""


class RecordingTransport:
    def __init__(self) -> None:
        self.sent: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        raise RequestRecordedError

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.sent.append(request)
        raise RequestRecordedError


class ReplyingTransport:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        events = [
            *(
                {"type": "response.output_item.done", "output_index": at, "item": item}
                for at, item in enumerate(items)
            ),
            {"type": "response.completed", "response": {"status": "completed"}},
        ]
        self.chunks = [f"data: {json.dumps(event)}\n\n" for event in events]

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        chunks: Iterator[str] = iter(self.chunks)
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


def received(at: int, city: str) -> dict[str, Any]:
    return {
        "id": f"fc_{at}",
        "type": "function_call",
        "status": "completed",
        "arguments": json.dumps({"city": city}),
        "call_id": f"call_{at}",
        "name": "weather",
    }


def streamed(items: list[dict[str, Any]]) -> list[ToolCall]:
    config = {"api_key": "sk-test", "stream_transport": ReplyingTransport(items)}
    events = Prism.text().using("openai", "m", config).with_prompt("Weather?").as_stream()
    return [
        event.tool_call
        for event in events
        if isinstance(event, ToolCallEvent) and event.tool_call is not None
    ]


def sent_input(
    messages: list[Message], entry: str = "text", options: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    transport = RecordingTransport()
    config = {"api_key": "sk-test", "transport": transport, "stream_transport": transport}
    with pytest.raises(RequestRecordedError):
        if entry == "structured":
            schema = ObjectSchema("a", "a", (StringSchema("a", "a"),), ("a",))
            structured: Any = Prism.structured().with_schema(schema).using("openai", "m", config)
            structured.with_messages(messages).as_structured()
        else:
            text = Prism.text().using("openai", "m", config).with_messages(messages)
            text.with_provider_options(options or {})
            text.as_text() if entry == "text" else list(text.as_stream())
    assert len(transport.sent) == 1
    body = transport.sent[0].body
    assert body is not None
    sent: list[dict[str, Any]] = json.loads(body)["input"]
    return sent


def answered(calls: list[ToolCall]) -> list[Message]:
    results = [
        ToolResult(call.id, call.name, {}, f"sunny {at}", call.result_id)
        for at, call in enumerate(calls, 1)
    ]
    return [UserMessage("Weather?"), AssistantMessage("", calls), ToolResultMessage(results)]


def function_call(at: int, city: str) -> dict[str, Any]:
    return {
        "call_id": f"call_{at}",
        "type": "function_call",
        "name": "weather",
        "arguments": f'{{"city":"{city}"}}',
    }


def output(call_id: str | None, text: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


@pytest.mark.parametrize("entry", ["text", "structured", "stream"])
def test_a_streamed_call_and_its_result_go_out_under_its_call_id(entry: str) -> None:
    calls = streamed([received(1, "Paris")])

    assert sent_input(answered(calls), entry) == [
        QUESTION,
        function_call(1, "Paris"),
        output("call_1", "sunny 1"),
    ]


def test_two_streamed_calls_keep_their_own_results() -> None:
    calls = streamed([received(1, "Paris"), received(2, "Rome")])

    assert sent_input(answered(calls)) == [
        QUESTION,
        function_call(1, "Paris"),
        function_call(2, "Rome"),
        output("call_1", "sunny 1"),
        output("call_2", "sunny 2"),
    ]


def test_a_conversation_stored_before_goes_on_as_stored() -> None:
    # The record of a streamed call, as earlier versions stored it.
    record = {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "name": "weather",
                "arguments": '{"city":"Paris"}',
                "result_id": None,
                "reasoning_id": None,
                "reasoning_summary": None,
            }
        ],
        "additional_content": {},
        "tool_approval_requests": [],
    }
    result: dict[str, Any] = {
        "tool_call_id": "call_1",
        "tool_name": "weather",
        "args": {},
        "result": "sunny",
        "tool_call_result_id": None,
        "artifacts": [],
    }
    stored: list[dict[str, Any]] = [
        record,
        {"type": "tool_result", "tool_results": [result], "tool_approval_responses": []},
    ]

    assert sent_input([UserMessage("Weather?"), *map(message_from_dict, stored)]) == [
        QUESTION,
        function_call(1, "Paris"),
        output("call_1", "sunny"),
    ]


def test_a_call_with_a_result_id_keeps_its_item_id() -> None:
    call = ToolCall("fc_1", "weather", {"city": "Paris"}, "call_1")

    assert sent_input(answered([call])) == [
        QUESTION,
        {"id": "fc_1", **function_call(1, "Paris")},
        output("call_1", "sunny 1"),
    ]


@pytest.mark.parametrize("entry", ["text", "stream"])
@pytest.mark.parametrize("cities", [["Paris"], ["Paris", "Rome"]], ids=["one", "two"])
def test_a_call_whose_result_id_is_its_own_id_has_no_item_id(cities: list[str], entry: str) -> None:
    # An app may have stored a streamed call with its id as the result id too.
    streamed_calls = streamed([received(at, city) for at, city in enumerate(cities, 1)])
    calls = [replace(call, result_id=call.id) for call in streamed_calls]

    assert sent_input(answered(calls), entry) == [
        QUESTION,
        *(function_call(at, city) for at, city in enumerate(cities, 1)),
        *(output(f"call_{at}", f"sunny {at}") for at, _ in enumerate(cities, 1)),
    ]


def test_an_item_id_is_sent_for_the_call_that_has_one_and_not_for_the_other() -> None:
    whole = ToolCall("fc_1", "weather", {"city": "Paris"}, "call_1")
    own = ToolCall("call_2", "weather", {"city": "Rome"}, "call_2")

    assert sent_input(answered([whole, own])) == [
        QUESTION,
        {"id": "fc_1", **function_call(1, "Paris")},
        function_call(2, "Rome"),
        output("call_1", "sunny 1"),
        output("call_2", "sunny 2"),
    ]


def test_a_result_without_a_result_id_never_goes_out_under_the_item_id() -> None:
    call = ToolCall("fc_1", "weather", {"city": "Paris"}, "call_1")
    messages = [
        UserMessage("Weather?"),
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult("fc_1", "weather", {}, "sunny")]),
    ]

    assert sent_input(messages)[-1] == output("call_1", "sunny")


def test_a_result_takes_the_call_id_of_the_latest_call_with_its_id() -> None:
    def step(call_id: str, text: str) -> list[Message]:
        return [
            AssistantMessage("", [ToolCall("again", "weather", {}, call_id)]),
            ToolResultMessage([ToolResult("again", "weather", {}, text)]),
        ]

    sent = sent_input([UserMessage("Weather?"), *step("call_1", "a"), *step("call_2", "b")])

    assert [sent[2], sent[4]] == [output("call_1", "a"), output("call_2", "b")]


def test_a_result_naming_two_calls_of_one_turn_is_not_given_to_either() -> None:
    calls = [ToolCall("same", "weather", {}, "call_1"), ToolCall("same", "weather", {}, "call_2")]
    messages = [
        UserMessage("Weather?"),
        AssistantMessage("", calls),
        ToolResultMessage([ToolResult("same", "weather", {}, "sunny")]),
    ]

    with pytest.raises(PrismError) as refused:
        sent_input(messages)
    assert refused.value.code == "duplicate_tool_call_id"


def test_a_call_and_a_result_without_any_id_are_not_given_one() -> None:
    messages = [
        UserMessage("Weather?"),
        AssistantMessage("", [ToolCall("", "weather", {})]),
        ToolResultMessage([ToolResult("", "weather", {}, "sunny")]),
    ]

    with pytest.raises(PrismError) as refused:
        sent_input(messages)
    assert refused.value.code == "invalid_tool_call_id"


def test_a_result_whose_call_is_not_in_the_request_goes_out_as_given() -> None:
    options = {"previous_response_id": "resp_1"}

    def only(result_id: str | None) -> list[dict[str, Any]]:
        result = ToolResult("call_1", "weather", {}, "sunny", result_id)
        return sent_input([ToolResultMessage([result])], options=options)

    assert only("call_1") == [output("call_1", "sunny")]
    with pytest.raises(PrismError) as refused:
        only(None)
    assert refused.value.code == "unresolved_tool_result"


@pytest.mark.parametrize("calls", [None, [{"id": "x"}]], ids=["none", "plain-dicts"])
def test_responses_sends_a_message_whose_calls_are_not_tool_calls(calls: Any) -> None:
    items = [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
    ]
    message = AssistantMessage("hi", calls, {"output_items": items})

    if calls is not None:
        with pytest.raises(PrismError) as refused:
            map_messages([message])
        assert refused.value.code == "invalid_tool_call_id"
        return
    assert map_messages([message]) == items
