"""A reply that gives two of its calls one id is refused on arrival, on every provider.

A result names the call it answers by that id, so an app would get two calls
whose results could not be told apart. The reply is refused before any call is
handed over. On OpenAI Responses a call has two ids, the item id it is handed
over with and the call_id it is paired by, and neither may be given twice.

An id that is absent or empty is no id, and is shared with none. On OpenAI
Responses a call with an empty call_id is refused all the same, and so are two
calls with the same invisible one. Only the calls of one reply are compared: a
server may use an id again in a later step.

Assertions read only what a caller gets: the refusal, the calls and the events.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import ErrorEvent, StreamEndEvent, StreamEvent, ToolCallEvent

REFUSED = (
    "duplicate_tool_call_id",
    "A provider step gives two of its calls the same id, so the step was refused.",
)
ABSENT = object()
ANSWER = '{"a":"x"}'
SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("a", "The answer"),), ("a",))
WHOLE = ("text", "structured")
ENTRIES = (*WHOLE, "stream")
#: Which of a reply's ids a row varies. On Responses the other one is distinct.
KEYS = ("responses-item-id", "responses-call-id", "chat_completions", "mistral", "anthropic")
SETTINGS: dict[str, tuple[str, dict[str, Any]]] = {
    "responses": ("openai", {}),
    "chat_completions": (
        "openai",
        {"api_format": "chat_completions", "url": "https://llm.example.test/v1"},
    ),
    "mistral": ("mistral", {}),
    "anthropic": ("anthropic", {}),
}


def named(key: str, value: Any) -> dict[str, Any]:
    return {} if value is ABSENT else {key: value}


def function_call(n: int, item_id: Any, call_id: Any) -> dict[str, Any]:
    return {
        "type": "function_call",
        **named("id", item_id),
        **named("call_id", call_id),
        "name": "lookup",
        "arguments": f'{{"n":{n}}}',
        "status": "completed",
    }


class Reply:
    """A server that answers with one call per id, whole or as a stream."""

    def __init__(self, route: str, calls: list[dict[str, Any]], finish: str, end: str) -> None:
        self.route = route
        self.calls = calls
        self.finish = finish
        self.end = end

    def whole(self) -> dict[str, Any]:
        on_calls = self.finish == "on-calls"
        if self.route == "responses":
            message = {
                "type": "message",
                "status": "completed",
                "content": [{"type": "output_text", "text": ANSWER}],
            }
            return {
                "id": "r",
                "model": "m",
                "status": self.end,
                "output": self.calls if on_calls else [*self.calls, message],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        if self.route == "anthropic":
            return {
                "id": "r",
                "model": "m",
                "content": [{"type": "text", "text": ANSWER}, *self.calls],
                "stop_reason": "tool_use" if on_calls else "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        message = {"role": "assistant", "content": ANSWER, "tool_calls": self.calls}
        choice = {
            "index": 0,
            "finish_reason": "tool_calls" if on_calls else "stop",
            "message": message,
        }
        return {
            "id": "r",
            "model": "m",
            "choices": [choice],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    def payloads(self) -> list[dict[str, Any]]:
        if self.route == "responses":
            last = {"type": f"response.{self.end}", "response": {"id": "r", "status": self.end}}
            if self.end == "failed":
                last["error"] = {"code": "server_error", "message": "x"}
            return [
                {"type": "response.created", "response": {"id": "r", "model": "m"}},
                *({"type": "response.output_item.done", "item": item} for item in self.calls),
                last,
            ]
        if self.route == "anthropic":
            out: list[dict[str, Any]] = [
                {"type": "message_start", "message": {"id": "r", "model": "m"}}
            ]
            for index, block in enumerate(self.calls):
                text = json.dumps(block["input"])
                out += [
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {**block, "input": {}},
                    },
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": text},
                    },
                    {"type": "content_block_stop", "index": index},
                ]
            if self.end == "completed":
                out += [
                    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                    {"type": "message_stop"},
                ]
            return out
        deltas: list[tuple[dict[str, Any], str | None]] = [
            ({"tool_calls": [{"index": index, **call}]}, None)
            for index, call in enumerate(self.calls)
        ]
        return [
            {
                "id": "r",
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            for delta, finish in [*deltas, ({}, "tool_calls")]
        ]

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=json.dumps(self.whole()).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        chunks = iter([f"data: {json.dumps(payload)}\n\n" for payload in self.payloads()])
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


def calls_with(key: str, ids: tuple[Any, ...]) -> list[dict[str, Any]]:
    """One call per id, as the provider sends it, its arguments saying which it is."""
    calls = []
    for n, value in enumerate(ids, 1):
        if key == "responses-item-id":
            calls.append(function_call(n, value, f"call_{n}"))
        elif key == "responses-call-id":
            calls.append(function_call(n, f"fc_{n}", value))
        elif key == "anthropic":
            calls.append(
                {"type": "tool_use", **named("id", value), "name": "lookup", "input": {"n": n}}
            )
        else:
            function = {"name": "lookup", "arguments": f'{{"n":{n}}}'}
            calls.append({**named("id", value), "type": "function", "function": function})
    return calls


def ask(
    key: str,
    entry: str,
    calls: list[dict[str, Any]],
    *,
    finish: str = "on-text",
    end: str = "completed",
    history: list[Any] | None = None,
) -> Any:
    route = "responses" if key.startswith("responses") else key
    provider, extra = SETTINGS[route]
    server = Reply(route, calls, finish, end)
    settings = {"api_key": "k", "transport": server, "stream_transport": server, **extra}
    messages = [*(history or []), UserMessage("q")]
    if entry == "structured":
        structured = Prism.structured().using(provider, "m", settings).with_schema(SCHEMA)
        return structured.with_messages(messages).as_structured()
    text = Prism.text().using(provider, "m", settings).with_messages(messages)
    return text.as_stream() if entry == "stream" else text.as_text()


def refusal(error: PrismError) -> tuple[str, str]:
    return error.code, str(error)


def read(events: Iterator[StreamEvent]) -> tuple[list[StreamEvent], tuple[str, str] | None]:
    """Every event delivered, and the refusal that ended the stream, if any."""
    delivered: list[StreamEvent] = []
    try:
        for event in events:
            delivered.append(event)
    except PrismError as error:
        return delivered, refusal(error)
    return delivered, None


def handed_over(got: Any, entry: str) -> list[dict[str, Any]]:
    """The arguments of every call a caller gets."""
    if entry == "stream":
        delivered, refused = read(got)
        assert refused is None
        calls = [event.tool_call for event in delivered if isinstance(event, ToolCallEvent)]
    else:
        calls = [call for step in got.steps for call in step.tool_calls]
    return [call.decoded_arguments() for call in calls]


SHARED = [
    pytest.param(("x_1", "x_1"), id="two-calls"),
    pytest.param(("x_1", "x_2", "x_1"), id="three-calls"),
]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("entry", WHOLE)
@pytest.mark.parametrize("ids", SHARED)
@pytest.mark.parametrize("finish", ["on-calls", "on-text"])
def test_a_reply_giving_two_of_its_calls_one_id_is_refused_and_not_returned(
    finish: str, ids: tuple[str, ...], entry: str, key: str
) -> None:
    with pytest.raises(PrismError) as caught:
        ask(key, entry, calls_with(key, ids), finish=finish)
    assert refusal(caught.value) == REFUSED


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("ids", SHARED)
def test_a_stream_giving_two_of_its_calls_one_id_is_refused_with_no_call_delivered(
    ids: tuple[str, ...], key: str
) -> None:
    delivered, refused = read(ask(key, "stream", calls_with(key, ids)))
    assert not [event for event in delivered if isinstance(event, ToolCallEvent)]
    assert refused == REFUSED


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_call_paired_by_its_item_id_may_not_share_it_with_a_call_id(
    entry: str,
) -> None:
    # The first call has no call_id, so it is paired by its item id.
    calls = [function_call(1, "x_1", ABSENT), function_call(2, "x_2", "x_1")]
    if entry == "stream":
        delivered, refused = read(ask("responses-item-id", entry, calls))
        assert not [event for event in delivered if isinstance(event, ToolCallEvent)]
    else:
        with pytest.raises(PrismError) as caught:
            ask("responses-item-id", entry, calls)
        refused = refusal(caught.value)
    assert refused == REFUSED


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "ids",
    [
        pytest.param(("x_1", "x_2"), id="distinct"),
        pytest.param((ABSENT, ABSENT), id="missing"),
        pytest.param((None, None), id="null"),
        pytest.param(("", ""), id="empty"),
        pytest.param(("\u200b", "\u200b"), id="invisible-only"),
    ],
)
def test_control_calls_with_distinct_or_no_ids_are_handed_over(
    ids: tuple[Any, ...], entry: str, key: str
) -> None:
    if key == "responses-call-id" and ids[0] in ("", "\u200b"):
        # A call is paired by its call_id there: an empty one is refused, and so are
        # two calls with the same invisible one.
        if entry == "stream":
            delivered, refused = read(ask(key, entry, calls_with(key, ids)))
            assert not [event for event in delivered if isinstance(event, ToolCallEvent)]
        else:
            with pytest.raises(PrismError) as caught:
                ask(key, entry, calls_with(key, ids))
            refused = refusal(caught.value)
        assert refused is not None
        assert refused[0] == ("duplicate_tool_call_id" if ids[0] else "invalid_tool_call_id")
        return
    got = ask(key, entry, calls_with(key, ids))
    assert handed_over(got, entry) == [{"n": 1}, {"n": 2}]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_later_step_may_use_an_id_again(entry: str, key: str) -> None:
    earlier: list[Any] = [
        UserMessage("p"),
        AssistantMessage("", [ToolCall("x_1", "lookup", {"n": 0})]),
        ToolResultMessage([ToolResult("x_1", "lookup", {}, "r")]),
    ]
    # On Responses it may not. An application never gets the item id of a streamed call.
    if key == "responses-call-id" or (key == "responses-item-id" and entry != "stream"):
        text = "gives a call the id of an earlier call"
        with pytest.raises(PrismError, match=text) as caught:
            list(ask(key, entry, calls_with(key, ("x_1", "x_2")), history=earlier))
        assert caught.value.code == "duplicate_tool_call_id"
        return
    got = ask(key, entry, calls_with(key, ("x_1", "x_2")), history=earlier)
    assert handed_over(got, entry) == [{"n": 1}, {"n": 2}]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_server_that_numbers_its_ids_anew_goes_on_over_chat_completions(entry: str) -> None:
    ids = ("call_0", "call_1")
    chat: list[Any] = []
    for _ in range(3):
        got = ask("chat_completions", entry, calls_with("chat_completions", ids), history=chat)
        given = handed_over(got, entry)
        assert given == [{"n": 1}, {"n": 2}]
        pairs = list(zip(ids, given, strict=True))
        calls = [ToolCall(each, "lookup", arguments) for each, arguments in pairs]
        results = [ToolResult(each, "lookup", arguments, "r") for each, arguments in pairs]
        chat += [UserMessage("q"), AssistantMessage("", calls), ToolResultMessage(results)]
    with pytest.raises(PrismError, match="gives a call the id of an earlier call"):
        list(ask("responses-call-id", entry, calls_with("responses-call-id", ids), history=chat))


@pytest.mark.parametrize("entry", WHOLE)
def test_control_responses_a_cut_off_reply_whose_calls_share_an_id_fails_as_cut_off(
    entry: str,
) -> None:
    key = "responses-item-id"
    with pytest.raises(PrismError) as caught:
        ask(key, entry, calls_with(key, ("x_1", "x_1")), finish="on-calls", end="incomplete")
    assert caught.value.code == "max_tokens_exceeded"


@pytest.mark.parametrize(
    ("key", "end", "last"),
    [
        pytest.param("responses-item-id", "failed", ErrorEvent, id="responses-failed"),
        pytest.param("responses-item-id", "incomplete", StreamEndEvent, id="responses-incomplete"),
        pytest.param("anthropic", "incomplete", StreamEndEvent, id="anthropic-incomplete"),
    ],
)
def test_control_a_stream_that_does_not_complete_ends_as_before_whatever_ids_its_calls_have(
    key: str, end: str, last: type[StreamEvent]
) -> None:
    delivered, refused = read(ask(key, "stream", calls_with(key, ("x_1", "x_1")), end=end))
    assert refused is None
    assert isinstance(delivered[-1], last)
    assert not [event for event in delivered if isinstance(event, ToolCallEvent)]
