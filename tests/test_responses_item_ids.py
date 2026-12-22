"""A Responses call is sent with an item id only when the provider gave it one.

``result_id`` is always the call id results pair by. ``provider_item_id`` is
the item id the provider sent, or ``None``; ``id`` is that item id when there
is one, else the call id. The ``id`` of a sent ``function_call`` comes only
from the provider's item id. A call stored before ``provider_item_id`` existed
is sent with its ``id`` only when that differs from its call id.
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
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.http import HttpStreamResponse
from prism.streaming.events import ToolCallEvent
from prism.value_objects import Message

ULID = "[0-9A-HJKMNP-TV-Z]{26}"

OK: dict[str, Any] = {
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


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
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


def _received(item: dict[str, Any], delivery: str) -> ToolCall:
    """The one call a reply holding this function_call item gives."""
    if delivery == "complete":
        body = {**OK, "output": [{**item, "status": "completed"}, *OK["output"]]}
        response = (
            Prism.text()
            .using("openai", "m", {"transport": Transport(body)})
            .with_prompt("go")
            .as_text()
        )
        assert len(response.tool_calls) == 1
        return response.tool_calls[0]
    frames = [
        f"data: {canonical.encode(event)}\n\n"
        for event in (
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {
                "type": "response.completed",
                "response": {"status": "completed", "usage": {"input_tokens": 1}},
            },
        )
    ]
    calls = [
        event.tool_call
        for event in Prism.text()
        .using("openai", "m", {"stream_transport": StreamTransport(frames)})
        .with_prompt("go")
        .as_stream()
        if isinstance(event, ToolCallEvent)
    ]
    assert len(calls) == 1
    return calls[0]


def _sent_calls(calls: list[ToolCall]) -> list[dict[str, Any]]:
    """The function_call items of the next request, each call answered."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=calls),
        ToolResultMessage(
            [
                ToolResult(call.id, call.name, {}, "ok", tool_call_result_id=call.result_id)
                for call in calls
            ]
        ),
    ]
    transport = Transport(OK)
    Prism.text().using("openai", "m", {"transport": transport}).with_messages(messages).as_text()
    body = transport.requests[0].body
    assert body is not None
    items: list[dict[str, Any]] = json.loads(body.decode("utf-8"))["input"]
    return [item for item in items if item.get("type") == "function_call"]


def _item(**fields: Any) -> dict[str, Any]:
    return {"type": "function_call", "name": "p", "arguments": '{"q":1}', **fields}


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
def test_a_received_call_with_an_item_id_keeps_it_apart_from_its_call_id(delivery: str) -> None:
    call = _received(_item(id="fc_1", call_id="call_1"), delivery)

    assert (call.id, call.result_id, call.provider_item_id) == ("fc_1", "call_1", "fc_1")
    sent = _sent_calls([call])
    assert [(s.get("id"), s["call_id"]) for s in sent] == [("fc_1", "call_1")]


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
@pytest.mark.parametrize("given", [{}, {"id": ""}, {"id": 5}, {"id": None}], ids=repr)
def test_a_received_call_with_no_item_id_goes_by_its_call_id_and_is_sent_without_one(
    delivery: str, given: dict[str, Any]
) -> None:
    call = _received(_item(call_id="call_1", **given), delivery)

    assert (call.id, call.result_id, call.provider_item_id) == ("call_1", "call_1", None)
    sent = _sent_calls([call])
    assert sent == [
        {"call_id": "call_1", "type": "function_call", "name": "p", "arguments": '{"q":1}'}
    ]


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
def test_a_received_call_with_neither_id_is_sent_under_one_minted_call_id(delivery: str) -> None:
    call = _received(_item(), delivery)

    assert call.provider_item_id is None
    assert call.result_id is not None and call.id == call.result_id
    assert not call.result_id.startswith("fc_")
    sent = _sent_calls([call])
    assert [("id" in s, s["call_id"]) for s in sent] == [(False, call.result_id)]


#: A call built by the host, and whether the request sends an item id for it.
HOST_CALLS: list[Any] = [
    pytest.param(ToolCall("h1", "p", {"q": 1}), None, id="no-call-id"),
    pytest.param(ToolCall("h1", "p", {"q": 1}, "h1"), None, id="call-id-is-its-id"),
    pytest.param(ToolCall("fc_1", "p", {"q": 1}, "k1"), "fc_1", id="its-own-item-id"),
]


@pytest.mark.parametrize(("call", "item_id"), HOST_CALLS)
def test_a_call_with_no_provider_item_id_sends_an_id_only_apart_from_its_call_id(
    call: ToolCall, item_id: str | None
) -> None:
    sent = _sent_calls([call])

    assert len(sent) == 1
    assert sent[0].get("id") == item_id
    assert ("id" in sent[0]) is (item_id is not None)
    assert sent[0]["call_id"] == (call.result_id or call.id)


def test_the_provider_item_id_is_the_only_item_id_sent() -> None:
    call = ToolCall("k1", "p", {"q": 1}, "k1", provider_item_id="fc_9")
    sent = _sent_calls([call])
    assert [(s.get("id"), s["call_id"]) for s in sent] == [("fc_9", "k1")]


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
@pytest.mark.parametrize(
    ("given", "item_id"),
    [({"id": "fc_1"}, "fc_1"), ({}, None)],
    ids=["with-item-id", "without"],
)
def test_a_stored_call_read_back_sends_an_id_exactly_when_it_has_a_provider_item_id(
    delivery: str, given: dict[str, Any], item_id: str | None
) -> None:
    stored = _received(_item(call_id="call_1", **given), delivery).to_dict()

    assert stored.get("provider_item_id") == item_id
    assert "provider_item_id" in stored
    read_back = ToolCall.from_dict(json.loads(json.dumps(stored)))
    assert read_back.provider_item_id == item_id
    sent = _sent_calls([read_back])
    assert [("id" in s, s.get("id"), s["call_id"]) for s in sent] == [
        (item_id is not None, item_id, "call_1")
    ]


def test_a_call_stored_without_a_provider_item_id_reads_its_id_as_the_item_id() -> None:
    record = {"id": "fc_1", "name": "p", "arguments": {"q": 1}, "result_id": "k1"}
    call = ToolCall.from_dict(record)

    assert call.provider_item_id == "fc_1"
    assert [s.get("id") for s in _sent_calls([call])] == ["fc_1"]


def test_a_call_stored_with_a_null_provider_item_id_is_sent_with_no_item_id() -> None:
    record = {
        "id": "fc_1",
        "name": "p",
        "arguments": {"q": 1},
        "result_id": "k1",
        "provider_item_id": None,
    }
    call = ToolCall.from_dict(record)

    assert call.provider_item_id is None
    assert ["id" in s for s in _sent_calls([call])] == [False]
    assert call.to_dict()["provider_item_id"] is None


#: A call and the result id its result states.
UNSTATED: list[Any] = [
    pytest.param(ToolCall("fc_1", "p", {"q": 1}, "k1"), None, id="result-states-none"),
    pytest.param(ToolCall("h1", "p", {"q": 1}), None, id="neither-states-one"),
    pytest.param(
        ToolCall("k1", "p", {"q": 1}, "k1", provider_item_id="fc_1"), None, id="item-id-given"
    ),
]


@pytest.mark.parametrize(("call", "stated"), UNSTATED)
def test_a_result_is_sent_under_its_calls_call_id_never_null(
    call: ToolCall, stated: str | None
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=[call]),
        ToolResultMessage([ToolResult(call.id, "p", {}, "ok", tool_call_result_id=stated)]),
    ]
    transport = Transport(OK)
    Prism.text().using("openai", "m", {"transport": transport}).with_messages(messages).as_text()
    body = transport.requests[0].body
    assert body is not None
    items = json.loads(body.decode("utf-8"))["input"]
    call_id = call.result_id or call.id
    assert [(i["type"], i["call_id"]) for i in items if "call_id" in i] == [
        ("function_call", call_id),
        ("function_call_output", call_id),
    ]
