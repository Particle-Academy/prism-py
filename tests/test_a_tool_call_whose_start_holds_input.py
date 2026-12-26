"""An Anthropic stream's tool call whose start already holds its input.

A start input of ``{}``, ``[]``, ``""`` or ``null``, or none at all, holds nothing:
the deltas then build the input. Any other start input is the call's input, and a
delta that brings more than ``""`` after it fails the stream. A text piece at the
call's block is neither text nor its input, and fails the stream too.

Assertions read only the events an app gets, the stored form of the call, and the
request that sends it back.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import send
from tests.reply_fakes import UNUSABLE, events
from tests.stream_fakes import (
    DELTA,
    START,
    STOP,
    TOOL,
    block_json,
    block_start,
    block_stop,
    block_text,
    ev,
)

from prism import (
    AssistantMessage,
    Prism,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ToolCallEvent

MISSING: Any = object()
FAILED = [("error", "stream_decode_error"), ("end", "error")]
END = ("end", "tool-calls")


def chunks(start: Any, *pieces: str) -> list[str]:
    block = dict(TOOL)
    if start is MISSING:
        del block["input"]
    else:
        block["input"] = start
    return [
        START,
        block_start(0, block),
        *(block_json(0, p) for p in pieces),
        block_stop(0),
        DELTA,
        STOP,
    ]


REFUSED = [
    pytest.param({"q": 1}, ['{"q":2}'], id="an object, then input"),
    pytest.param({"q": 1}, ['{"q"', ":2}"], id="an object, then input in two deltas"),
    pytest.param([1], ['{"q":2}'], id="a list, then input"),
    pytest.param("x", ['{"q":2}'], id="text, then input"),
    pytest.param(0, ['{"q":2}'], id="a number, then input"),
    pytest.param({"q": 1}, [" "], id="an object, then a delta of whitespace"),
    pytest.param({"q": 1}, ["", '{"q":2}'], id="an object, then an empty delta, then input"),
]

BUILT = [
    pytest.param("", id="empty text"),
    pytest.param([], id="an empty list"),
    pytest.param({}, id="an empty object"),
    pytest.param(None, id="null"),
    pytest.param(MISSING, id="no input"),
]


@pytest.mark.parametrize(("start", "pieces"), REFUSED)
def test_more_input_after_a_start_that_held_input_fails_the_stream(
    start: Any, pieces: list[str]
) -> None:
    assert events("anthropic", chunks(start, *pieces)) == FAILED


@pytest.mark.parametrize("start", BUILT)
def test_after_a_start_that_held_nothing_the_deltas_are_the_input(start: Any) -> None:
    assert events("anthropic", chunks(start, '{"q"', ":2}")) == [("call", "toolu_1", {"q": 2}), END]


@pytest.mark.parametrize("pieces", [[], [""]], ids=["no delta", "one empty delta"])
def test_the_input_the_start_held_is_the_calls_input(pieces: list[str]) -> None:
    assert events("anthropic", chunks({"q": 1}, *pieces)) == [("call", "toolu_1", {"q": 1}), END]


def received(stream: list[str]) -> ToolCall:
    class Transport:
        def stream(self, request: HttpRequest) -> HttpStreamResponse:
            return HttpStreamResponse(status=200, headers={}, chunks=iter(stream))

    config = {"api_key": "k", "stream_transport": Transport()}
    pending = Prism.text().using("anthropic", "m", config).with_prompt("p")
    [call] = [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    assert isinstance(call, ToolCall)
    return call


@pytest.mark.parametrize("pieces", [[], [""]], ids=["no delta", "one empty delta"])
def test_the_input_the_start_held_is_stored_and_sent_back(pieces: list[str]) -> None:
    call = received(chunks({"q": 1}, *pieces))
    stored = ToolCall.from_dict(call.to_dict())
    assert stored.decoded_arguments() == {"q": 1}
    result = ToolResult(stored.id, stored.name, {}, "ok", stored.result_id)
    messages = [
        UserMessage("p"),
        AssistantMessage("", [stored]),
        ToolResultMessage([result]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages)
    assert outcome.body is not None, outcome.refused
    [sent] = [b for b in outcome.body["messages"][1]["content"] if b["type"] == "tool_use"]
    assert sent["input"] == {"q": 1}


CUT_OFF = ev(
    {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 4}}
)


def test_a_start_of_an_empty_list_with_no_input_after_it_is_no_arguments() -> None:
    assert events("anthropic", chunks([])) == [("call", "toolu_1", {}), END]


def test_so_in_a_reply_that_was_cut_off_its_input_never_arrived() -> None:
    cut = [CUT_OFF if chunk == DELTA else chunk for chunk in chunks([])]
    assert events("anthropic", cut) == [("call", "toolu_1", UNUSABLE), ("end", "length")]


TEXT_AT_THE_CALL = [
    pytest.param(MISSING, [block_text(0, '{"q":2}')], id="no input at the start"),
    pytest.param({"q": 1}, [block_text(0, '{"q":2}')], id="input at the start"),
    pytest.param(MISSING, [block_text(0, '{"q"'), block_json(0, ":2}")], id="then input"),
    pytest.param(MISSING, [block_text(0, "")], id="empty text"),
]


@pytest.mark.parametrize(("start", "pieces"), TEXT_AT_THE_CALL)
def test_a_text_piece_at_the_calls_block_fails_the_stream(start: Any, pieces: list[str]) -> None:
    opened, block, *rest = chunks(start)
    assert events("anthropic", [opened, block, *pieces, *rest]) == FAILED


def test_control_a_text_block_beside_the_call_gives_its_text() -> None:
    text = [block_start(1, {"type": "text", "text": ""}), block_text(1, "hi"), block_stop(1)]
    opened, block, stop, *rest = chunks({})
    assert events("anthropic", [opened, block, stop, *text, *rest]) == [
        ("text", "hi"),
        ("text-complete", "hi"),
        ("call", "toolu_1", {}),
        END,
    ]
