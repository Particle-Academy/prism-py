"""The tool calls of one received response each carry their own id.

Two calls in one response under the same id are refused with
``duplicate_tool_call_id`` before anything else is decided about the reply, on
the text, structured and streamed paths of every provider. On a Responses call
the id compared is the call id results are paired by; two calls may share an
item id. A stream yields every call before the repeat, then refuses.

A streamed call is also checked against itself: what opened it and what closed
it must name the same call, and the arguments it arrived with must be the
arguments it closed with.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from prism import HttpRequest, HttpResponse, Prism, PrismError, Tool, canonical
from prism.http import HttpStreamResponse
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import StreamEvent, ToolCallEvent

#: route -> (provider, config)
ROUTES: dict[str, tuple[str, dict[str, Any]]] = {
    "anthropic": ("anthropic", {}),
    "openai-responses": ("openai", {}),
    "openai-chat": ("openai", {"api_format": "chat_completions"}),
    "mistral": ("mistral", {}),
}

SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("answer", "The answer"),), ("answer",))


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    yield


class Transport:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.requests = 0

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests += 1
        return HttpResponse(status=200, body=canonical.encode(self.body).encode("utf-8"))


class StreamTransport:
    def __init__(self, frames: list[str]) -> None:
        self.frames = frames
        self.requests = 0

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.requests += 1
        return HttpStreamResponse(status=200, headers={}, chunks=iter(["".join(self.frames)]))


def _data(events: list[dict[str, Any]]) -> list[str]:
    return [f"data: {canonical.encode(event)}\n\n" for event in events]


def _tool(name: str) -> Tool:
    return Tool().as_(name).for_("A tool").with_string_parameter("q", "Query")


# ---------------------------------------------------------------------------
# Bodies: (name, model call id, item id) per call
# ---------------------------------------------------------------------------

Call = tuple[str, str, str]


def _complete(route: str, calls: list[Call], on_tools: bool) -> dict[str, Any]:
    if route == "anthropic":
        return {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [
                {"type": "tool_use", "id": call_id, "name": name, "input": {"q": "a"}}
                for name, call_id, _item in calls
            ],
            "stop_reason": "tool_use" if on_tools else "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    if route == "openai-responses":
        items: list[dict[str, Any]] = [
            {
                "type": "function_call",
                "id": item,
                "call_id": call_id,
                "name": name,
                "arguments": '{"q":"a"}',
                "status": "completed",
            }
            for name, call_id, item in calls
        ]
        if not on_tools:
            items.append(
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": '{"answer":"ok"}'}],
                }
            )
        return {
            "id": "r",
            "model": "m",
            "status": "completed",
            "output": items,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    return {
        "id": "c",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None if on_tools else '{"answer":"ok"}',
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": '{"q":"a"}'},
                        }
                        for name, call_id, _item in calls
                    ],
                },
                "finish_reason": "tool_calls" if on_tools else "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _streamed(route: str, calls: list[Call]) -> list[str]:
    if route == "anthropic":
        return _data(
            [
                {"type": "message_start", "message": {"id": "msg_1", "model": "m", "usage": {}}},
                *[
                    event
                    for at, (name, call_id, _item) in enumerate(calls)
                    for event in (
                        {
                            "type": "content_block_start",
                            "index": at,
                            "content_block": {
                                "type": "tool_use",
                                "id": call_id,
                                "name": name,
                                "input": {},
                            },
                        },
                        {
                            "type": "content_block_delta",
                            "index": at,
                            "delta": {"type": "input_json_delta", "partial_json": '{"q":"a"}'},
                        },
                        {"type": "content_block_stop", "index": at},
                    )
                ],
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
                {"type": "message_stop"},
            ]
        )
    if route == "openai-responses":
        return _data(
            [
                *(
                    {
                        "type": "response.output_item.done",
                        "output_index": at,
                        "item": {
                            "type": "function_call",
                            "id": item,
                            "call_id": call_id,
                            "name": name,
                            "arguments": '{"q":"a"}',
                        },
                    }
                    for at, (name, call_id, item) in enumerate(calls)
                ),
                _responses_completed(),
            ]
        )
    deltas = [
        {
            "index": at,
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": '{"q":"a"}'},
        }
        for at, (name, call_id, _item) in enumerate(calls)
    ]
    return [
        *_data(
            [
                {
                    "id": "c",
                    "model": "m",
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": deltas}, "finish_reason": None}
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


def _responses_completed() -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {"status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
    }


def _config(route: str, transport: Any) -> dict[str, Any]:
    provider_config = dict(ROUTES[route][1])
    return {**provider_config, "transport": transport, "stream_transport": transport}


def _text(route: str, body: dict[str, Any]) -> tuple[Any, Transport]:
    transport = Transport(body)
    pending = (
        Prism.text()
        .using(ROUTES[route][0], "m", _config(route, transport))
        .with_tools([_tool("p"), _tool("r")])
        .with_prompt("go")
    )
    return pending.as_text(), transport


def _structured(route: str, body: dict[str, Any]) -> tuple[Any, Transport]:
    transport = Transport(body)
    request = Prism.structured()
    request.with_schema(SCHEMA)
    request.using(ROUTES[route][0], "m", _config(route, transport))
    request.with_tools([_tool("p"), _tool("r")]).with_prompt("go")
    return request.as_structured(), transport


def _stream(frames: list[str], route: str) -> tuple[list[StreamEvent], PrismError | None]:
    """The events yielded, in order, and the refusal that ended the stream, if any."""
    transport = StreamTransport(frames)
    events: list[StreamEvent] = []
    pending = (
        Prism.text()
        .using(ROUTES[route][0], "m", _config(route, transport))
        .with_tools([_tool("p"), _tool("r")])
        .with_prompt("go")
    )
    try:
        for event in pending.as_stream():
            events.append(event)
    except PrismError as error:
        return events, error
    return events, None


def _tool_calls(events: list[StreamEvent]) -> list[tuple[str, Any]]:
    return [
        (event.tool_call.name, event.tool_call.result_id or event.tool_call.id)
        for event in events
        if isinstance(event, ToolCallEvent)
    ]


def _repeated(route: str) -> list[Call]:
    """Two calls under one model call id, with different names."""
    shared = "abcDEF123" if route == "mistral" else "call_1"
    return [("p", shared, "fc_1"), ("r", shared, "fc_2")]


# ---------------------------------------------------------------------------
# One id per call in one response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("on_tools", [True, False], ids=["finished-on-tools", "finished"])
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_two_calls_under_one_id_in_one_text_reply_are_refused(route: str, on_tools: bool) -> None:
    with pytest.raises(PrismError) as raised:
        _text(route, _complete(route, _repeated(route), on_tools))
    assert raised.value.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("on_tools", [True, False], ids=["finished-on-tools", "finished"])
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_two_calls_under_one_id_in_one_structured_reply_are_refused(
    route: str, on_tools: bool
) -> None:
    with pytest.raises(PrismError) as raised:
        _structured(route, _complete(route, _repeated(route), on_tools))
    assert raised.value.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_text_reply_is_read_once_before_it_is_refused(route: str) -> None:
    transport = Transport(_complete(route, _repeated(route), True))
    with pytest.raises(PrismError):
        (
            Prism.text()
            .using(ROUTES[route][0], "m", _config(route, transport))
            .with_tools([_tool("p"), _tool("r")])
            .with_max_steps(3)
            .with_prompt("go")
            .as_text()
        )
    assert transport.requests == 1


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_stream_yields_the_first_call_then_refuses_its_repeat(route: str) -> None:
    calls = _repeated(route)
    events, refused = _stream(_streamed(route, calls), route)

    assert refused is not None and refused.code == "duplicate_tool_call_id"
    assert _tool_calls(events) == [("p", calls[0][1])]


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_calls_under_their_own_ids_are_received(route: str) -> None:
    calls: list[Call] = (
        [("p", "abcDEF123", "fc_1"), ("r", "abcDEF124", "fc_2")]
        if route == "mistral"
        else [("p", "call_1", "fc_1"), ("r", "call_2", "fc_2")]
    )
    response, _transport = _text(route, _complete(route, calls, False))
    assert [call.name for call in response.tool_calls] == ["p", "r"]

    events, refused = _stream(_streamed(route, calls), route)
    assert refused is None
    assert _tool_calls(events) == [("p", calls[0][1]), ("r", calls[1][1])]


def test_two_responses_calls_may_share_an_item_id() -> None:
    calls: list[Call] = [("p", "call_1", "fc_1"), ("r", "call_2", "fc_1")]
    response, _transport = _text("openai-responses", _complete("openai-responses", calls, False))
    assert [call.result_id for call in response.tool_calls] == ["call_1", "call_2"]

    events, refused = _stream(_streamed("openai-responses", calls), "openai-responses")
    assert refused is None
    assert _tool_calls(events) == [("p", "call_1"), ("r", "call_2")]


def test_two_responses_calls_under_one_call_id_and_their_own_item_ids_are_refused() -> None:
    calls: list[Call] = [("p", "call_1", "fc_1"), ("p", "call_1", "fc_2")]
    with pytest.raises(PrismError) as raised:
        _text("openai-responses", _complete("openai-responses", calls, False))
    assert raised.value.code == "duplicate_tool_call_id"


def test_a_providers_own_call_and_a_tool_call_under_one_id_are_refused() -> None:
    body = _complete("anthropic", [("p", "toolu_1", "")], False)
    body["content"].insert(
        0, {"type": "server_tool_use", "id": "toolu_1", "name": "web_search", "input": {}}
    )
    with pytest.raises(PrismError) as raised:
        _text("anthropic", body)
    assert raised.value.code == "duplicate_tool_call_id"


# ---------------------------------------------------------------------------
# A streamed Responses call: what opened it is what closed it
# ---------------------------------------------------------------------------

_ITEM = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "p"}


def _responses_frames(
    added: dict[str, Any] | None,
    deltas: list[dict[str, Any]],
    done: dict[str, Any],
    after_done: list[dict[str, Any]] | None = None,
) -> list[str]:
    events: list[dict[str, Any]] = []
    if added is not None:
        events.append({"type": "response.output_item.added", "output_index": 0, "item": added})
    events.extend(deltas)
    events.append({"type": "response.output_item.done", "output_index": 0, "item": done})
    events.extend(after_done or [])
    events.append(_responses_completed())
    return _data(events)


def _delta(text: str, item_id: str = "fc_1", output_index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.delta",
        "item_id": item_id,
        "output_index": output_index,
        "delta": text,
    }


SPLIT: list[Any] = [
    pytest.param({"name": "r"}, id="name"),
    pytest.param({"call_id": "call_2"}, id="call-id"),
    pytest.param({"id": "fc_2"}, id="item-id"),
]


@pytest.mark.parametrize("changed", SPLIT)
def test_a_streamed_call_closed_under_another_identity_is_refused(changed: dict[str, Any]) -> None:
    frames = _responses_frames(
        {**_ITEM, "arguments": ""},
        [_delta('{"q":"a"}')],
        {**_ITEM, "arguments": '{"q":"a"}', **changed},
    )
    events, refused = _stream(frames, "openai-responses")
    assert refused is not None and refused.code == "unreplayable_stored_content"
    assert _tool_calls(events) == []


@pytest.mark.parametrize(
    ("added_type", "done_type"),
    [("function_call", "custom_tool_call"), ("message", "function_call")],
)
def test_a_streamed_item_closed_as_another_kind_is_refused(added_type: str, done_type: str) -> None:
    frames = _responses_frames(
        {**_ITEM, "type": added_type, "arguments": ""},
        [],
        {**_ITEM, "type": done_type, "arguments": '{"q":"a"}'},
    )
    events, refused = _stream(frames, "openai-responses")
    assert refused is not None and refused.code == "unreplayable_stored_content"
    assert _tool_calls(events) == []


ARGUMENTS_SPLIT: list[Any] = [
    pytest.param([_delta('{"q":'), _delta('"a"}')], {"arguments": '{"q":"b"}'}, id="differing"),
    pytest.param([_delta('{"q":"a"}')], {}, id="missing"),
    pytest.param([_delta('{"q":"a"}')], {"arguments": ""}, id="empty"),
    pytest.param([_delta('{"q":"a"}')], {"arguments": None}, id="null"),
]


@pytest.mark.parametrize(("deltas", "closing"), ARGUMENTS_SPLIT)
def test_a_streamed_call_closed_with_other_arguments_than_it_arrived_with_is_refused(
    deltas: list[dict[str, Any]], closing: dict[str, Any]
) -> None:
    frames = _responses_frames({**_ITEM, "arguments": ""}, deltas, {**_ITEM, **closing})
    events, refused = _stream(frames, "openai-responses")
    assert refused is not None and refused.code == "malformed_tool_call_arguments"
    assert _tool_calls(events) == []


@pytest.mark.parametrize(
    "stray",
    [
        pytest.param([], id="after-its-close"),
        pytest.param(None, id="for-no-open-item"),
    ],
)
def test_arguments_arriving_outside_their_open_call_are_refused(stray: Any) -> None:
    if stray is None:
        frames = _responses_frames(
            {**_ITEM, "arguments": ""},
            [_delta('{"q":"a"}'), _delta("x", item_id="fc_9", output_index=4)],
            {**_ITEM, "arguments": '{"q":"a"}'},
        )
    else:
        frames = _responses_frames(
            {**_ITEM, "arguments": ""},
            [_delta('{"q":"a"}')],
            {**_ITEM, "arguments": '{"q":"a"}'},
            after_done=[_delta("}")],
        )
    _events, refused = _stream(frames, "openai-responses")
    assert refused is not None and refused.code == "malformed_tool_call_arguments"


def test_a_streamed_call_closed_as_it_opened_is_received() -> None:
    frames = _responses_frames(
        {**_ITEM, "arguments": ""},
        [_delta('{"q":'), _delta('"a"}')],
        {**_ITEM, "arguments": '{"q":"a"}'},
    )
    events, refused = _stream(frames, "openai-responses")
    assert refused is None
    calls = [event.tool_call for event in events if isinstance(event, ToolCallEvent)]
    assert [(c.id, c.result_id, c.name, c.arguments) for c in calls] == [
        ("fc_1", "call_1", "p", '{"q":"a"}')
    ]


def test_a_streamed_call_with_no_arguments_streamed_keeps_its_closing_arguments() -> None:
    frames = _responses_frames(None, [], {**_ITEM, "arguments": '{"q":"a"}'})
    events, refused = _stream(frames, "openai-responses")
    assert refused is None
    assert [e.tool_call.arguments for e in events if isinstance(e, ToolCallEvent)] == ['{"q":"a"}']


# ---------------------------------------------------------------------------
# A streamed Anthropic call: its opening input and its streamed input agree
# ---------------------------------------------------------------------------


def _anthropic_frames(start_input: Any, partials: list[str]) -> list[str]:
    return _data(
        [
            {"type": "message_start", "message": {"id": "msg_1", "model": "m", "usage": {}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "p",
                    "input": start_input,
                },
            },
            *(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": partial},
                }
                for partial in partials
            ),
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {}},
            {"type": "message_stop"},
        ]
    )


@pytest.mark.parametrize(
    ("start_input", "partials"),
    [
        pytest.param({"q": "a"}, ['{"q":"b"}'], id="differing"),
        pytest.param({"q": "a"}, ['{"q":"a","r":1}'], id="extended"),
        pytest.param("q", [], id="not-an-object"),
    ],
)
def test_a_streamed_anthropic_call_whose_inputs_disagree_is_refused(
    start_input: Any, partials: list[str]
) -> None:
    events, refused = _stream(_anthropic_frames(start_input, partials), "anthropic")
    assert refused is not None and refused.code == "malformed_tool_call_arguments"
    assert _tool_calls(events) == []


@pytest.mark.parametrize(
    ("start_input", "partials"),
    [
        pytest.param({}, ['{"q":', '"a"}'], id="streamed"),
        pytest.param({"q": "a"}, [], id="opened-with-it"),
        pytest.param({"q": "a"}, ['{"q": "a"}'], id="both-agreeing"),
    ],
)
def test_a_streamed_anthropic_call_carries_the_input_it_was_given(
    start_input: Any, partials: list[str]
) -> None:
    events, refused = _stream(_anthropic_frames(start_input, partials), "anthropic")
    assert refused is None
    calls = [e.tool_call for e in events if isinstance(e, ToolCallEvent)]
    assert len(calls) == 1
    assert json.loads(calls[0].arguments) == {"q": "a"}
