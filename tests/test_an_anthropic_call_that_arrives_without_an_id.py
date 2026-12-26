"""An Anthropic call that arrives without an id is given one, streamed or not.

A result names its call by that id, so without one the call could not be sent
back. The app gets the call under the new id, stores it and answers it by it.
An id that arrived is kept.

Assertions read only the calls a caller gets and the requests sent back.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages

from prism import (
    AssistantMessage,
    Prism,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import ToolCallEvent
from prism.value_objects.messages import message_from_dict

ABSENT = object()
OWN_ID = re.compile(r"call_[0-9a-f]{32}")
SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("a", "The answer"),), ("a",))
WITHOUT = [
    pytest.param(ABSENT, id="missing"),
    pytest.param(None, id="null"),
    pytest.param("", id="empty"),
    pytest.param(" ", id="space"),
    pytest.param("\u200b", id="invisible-only"),
    pytest.param(5, id="a-number"),
    pytest.param(["a"], id="a-list"),
]


class Server:
    """Answers with some text and one call per id, its input saying which it is."""

    def __init__(self, ids: tuple[Any, ...]) -> None:
        self.blocks: list[dict[str, Any]] = [
            {
                "type": "tool_use",
                **({} if value is ABSENT else {"id": value}),
                "name": "pay",
                "input": {"n": n},
            }
            for n, value in enumerate(ids, 1)
        ]

    def send(self, request: HttpRequest) -> HttpResponse:
        body = {
            "id": "msg_1",
            "model": "m",
            "content": [{"type": "text", "text": '{"a":"x"}'}, *self.blocks],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return HttpResponse(status=200, headers={}, body=json.dumps(body).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        events: list[dict[str, Any]] = [
            {"type": "message_start", "message": {"id": "msg_1", "model": "m"}}
        ]
        for index, block in enumerate(self.blocks):
            piece = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            events += [
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {**block, "input": {}},
                },
                {"type": "content_block_delta", "index": index, "delta": piece},
                {"type": "content_block_stop", "index": index},
            ]
        events += [
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
        chunks = iter([f"data: {json.dumps(event)}\n\n" for event in events])
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


def received(entry: str, *ids: Any, history: tuple[Any, ...] = ()) -> list[ToolCall]:
    server = Server(ids)
    settings = {"api_key": "k", "transport": server, "stream_transport": server}
    messages = [*history, UserMessage("q")]
    if entry == "structured":
        asked = Prism.structured().using("anthropic", "m", settings).with_schema(SCHEMA)
        whole: Any = asked.with_messages(messages).as_structured()
        return [call for step in whole.steps for call in step.tool_calls]
    text = Prism.text().using("anthropic", "m", settings).with_messages(messages)
    if entry == "stream":
        return [each.tool_call for each in text.as_stream() if isinstance(each, ToolCallEvent)]
    return [call for step in text.as_text().steps for call in step.tool_calls]


def read_back(calls: list[ToolCall]) -> list[ToolCall]:
    """The calls as an app keeps them: written as JSON and read again."""
    stored = json.loads(json.dumps(AssistantMessage("", calls).to_dict()))
    message = message_from_dict(stored)
    assert isinstance(message, AssistantMessage)
    return message.tool_calls


def sent_back(calls: list[ToolCall], entry: str) -> tuple[list[Any], list[Any]]:
    """The calls and the results of the next request, each with the id it goes under."""
    results = [
        ToolResult(call.id, call.name, {}, f"paid {call.decoded_arguments()['n']}")
        for call in calls
    ]
    turns = [
        UserMessage("q"),
        AssistantMessage("", calls),
        ToolResultMessage(results),
        UserMessage("e"),
    ]
    outcome = send("anthropic", turns, entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    blocks = [
        block
        for message in wire_messages("anthropic", outcome.body)
        for block in message["content"]
        if isinstance(block, dict)
    ]
    return (
        [(b["id"], b["input"]) for b in blocks if b["type"] == "tool_use"],
        [(b["tool_use_id"], b["content"]) for b in blocks if b["type"] == "tool_result"],
    )


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("value", WITHOUT)
def test_it_is_given_one_and_goes_back_under_it_with_its_result(value: Any, entry: str) -> None:
    (call,) = received(entry, value)
    assert OWN_ID.fullmatch(call.id)
    assert call.decoded_arguments() == {"n": 1}
    first = sent_back(read_back([call]), entry)
    assert first == ([(call.id, {"n": 1})], [(call.id, "paid 1")])
    assert sent_back(read_back([call]), entry) == first


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("value", WITHOUT)
def test_two_get_two_ids_and_each_keeps_its_result(value: Any, entry: str) -> None:
    calls = received(entry, value, value)
    one, two = (call.id for call in calls)
    assert OWN_ID.fullmatch(one) and OWN_ID.fullmatch(two) and one != two
    assert sent_back(read_back(calls), entry) == (
        [(one, {"n": 1}), (two, {"n": 2})],
        [(one, "paid 1"), (two, "paid 2")],
    )


@pytest.mark.parametrize("entry", ENTRIES)
def test_beside_one_with_an_id_only_the_other_is_given_one(entry: str) -> None:
    without, usual = received(entry, "", "toolu_1")
    assert OWN_ID.fullmatch(without.id)
    assert (without.decoded_arguments(), usual.decoded_arguments()) == ({"n": 1}, {"n": 2})
    assert usual.id == "toolu_1"


class Drawn:
    """The secure source, answering from a list."""

    def __init__(self) -> None:
        self.draws = iter(["a" * 32, "b" * 32])

    def token_hex(self, nbytes: int) -> str:
        return next(self.draws)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("held_by", ["conversation", "reply"])
def test_an_id_already_taken_is_not_given(
    held_by: str, entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken = "call_" + "a" * 32
    monkeypatch.setattr("prism.providers.replay_guards.secrets", Drawn())
    if held_by == "reply":
        ids = [call.id for call in received(entry, taken, "")]
        assert ids == [taken, "call_" + "b" * 32]
        return
    history = (
        UserMessage("p"),
        AssistantMessage("", [ToolCall(taken, "pay", {"n": 0})]),
        ToolResultMessage([ToolResult(taken, "pay", {}, "paid 0")]),
    )
    assert [call.id for call in received(entry, "", history=history)] == ["call_" + "b" * 32]


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_ids_that_arrive_are_kept(entry: str) -> None:
    calls = received(entry, "toolu_1", "\u180e")
    assert [call.id for call in calls] == ["toolu_1", "\u180e"]
    assert sent_back(read_back(calls), entry) == (
        [("toolu_1", {"n": 1}), ("\u180e", {"n": 2})],
        [("toolu_1", "paid 1"), ("\u180e", "paid 2")],
    )
