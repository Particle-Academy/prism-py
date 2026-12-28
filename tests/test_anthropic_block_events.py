"""Which block an Anthropic stream event is for, and what an unfinished block costs.

An event without an index is for the one block that is open. One that fits no
one block fails the stream. A message that stops with a block open fails only
when it holds a call of the serving model, finished or not: text is delivered
as it came.

Assertions read only the events an app gets and the request that follows.
"""

from __future__ import annotations

import json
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
    call,
    ev,
)

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage

TEXT = {"type": "text", "text": ""}
CALL = ("call", "toolu_1", {"q": "a"})
END = ("end", "tool-calls")
TEXT_EVENTS = [("text", "x"), ("text-complete", "x")]
FAILED = [("error", "stream_decode_error"), ("end", "error")]


def got(chunks: list[str]) -> list[Any]:
    return events("anthropic", [START, *chunks, DELTA, STOP])


def without_index(chunks: list[str]) -> list[str]:
    held = [json.loads(chunk[6:]) for chunk in chunks]
    return [ev({key: value for key, value in each.items() if key != "index"}) for each in held]


TEXT_BLOCK = without_index([block_start(0, TEXT), block_text(0, "x"), block_stop(0)])
CALL_BLOCK = without_index(call(0))


def test_the_events_used_here_have_no_index() -> None:
    assert all('"index"' not in chunk for chunk in [*TEXT_BLOCK, *CALL_BLOCK])


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param(TEXT_BLOCK, [*TEXT_EVENTS, END], id="text"),
        pytest.param(CALL_BLOCK, [CALL, END], id="call"),
        pytest.param([*TEXT_BLOCK, *CALL_BLOCK], [*TEXT_EVENTS, CALL, END], id="text-then-call"),
        pytest.param([block_start(0, TOOL), *CALL_BLOCK[1:]], [CALL, END], id="only-the-start"),
    ],
)
def test_an_event_without_an_index_is_for_the_one_open_block(
    chunks: list[str], expected: list[Any]
) -> None:
    assert got(chunks) == expected


def test_a_block_opened_and_filled_but_never_closed_is_not_complete() -> None:
    chunks = [block_start(0, TOOL), CALL_BLOCK[1]]
    assert got(chunks) == [("error", "incomplete_stream"), ("end", "error")]


OPEN_TWO = [block_start(0, TOOL), block_start(1, {**TOOL, "id": "toolu_2"})]


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([*OPEN_TWO, CALL_BLOCK[1]], id="delta-with-two-open"),
        pytest.param([*OPEN_TWO, CALL_BLOCK[2]], id="stop-with-two-open"),
        pytest.param([block_start(0, TOOL), CALL_BLOCK[0]], id="start-with-one-open"),
        pytest.param([CALL_BLOCK[0], block_json(0, "{}")], id="index-for-a-block-without-one"),
        pytest.param([*call(0), block_json(0, "{}")], id="input-for-a-closed-block"),
        pytest.param([*call(0), block_json(7, "{}")], id="input-for-a-block-never-opened"),
        pytest.param([*call(0), CALL_BLOCK[1]], id="input-with-none-open"),
    ],
)
def test_an_event_that_fits_no_one_block_fails_the_stream(chunks: list[str]) -> None:
    assert got(chunks) == FAILED


@pytest.mark.parametrize("chunk", [block_text(7, "y"), block_stop(7)], ids=["text", "stop"])
def test_text_or_a_stop_for_a_block_that_is_not_open_is_passed_over(chunk: str) -> None:
    assert got([*call(0), chunk]) == [CALL, END]


# ---------------------------------------------------------------------------
# A block still open at message_stop
# ---------------------------------------------------------------------------

OPEN_TEXT = [block_start(1, TEXT), block_text(1, "x")]
CUT_OFF = [("error", "incomplete_stream"), ("text-complete", "x"), ("end", "error")]


def test_a_call_is_not_given_when_a_later_text_block_was_left_open() -> None:
    assert got([*call(0), *OPEN_TEXT]) == [("text", "x"), *CUT_OFF]


def test_an_open_call_alone_fails_the_stream() -> None:
    assert got([block_start(0, TOOL)]) == [("error", "incomplete_stream"), ("end", "error")]


def test_text_left_open_with_no_call_is_delivered() -> None:
    assert got(OPEN_TEXT) == [*TEXT_EVENTS, END]


def test_so_it_is_when_the_only_call_was_declined_before_a_fallback() -> None:
    fallback = [block_start(2, {"type": "fallback"}), block_stop(2)]
    text = [block_start(3, TEXT), block_text(3, "x")]
    assert got([*call(0), *fallback, *text]) == [*TEXT_EVENTS, END]


# ---------------------------------------------------------------------------
# Input sent with the start of the block
# ---------------------------------------------------------------------------


def started_with(given: Any, *deltas: str) -> list[Any]:
    return got([block_start(0, {**TOOL, "input": given}), *deltas, block_stop(0)])


def test_input_sent_with_the_start_is_the_calls_input() -> None:
    assert started_with({"q": 1}) == [("call", "toolu_1", {"q": 1}), END]


@pytest.mark.parametrize("given", ["x", [1], 0], ids=["text", "list", "number"])
def test_such_input_that_is_not_an_object_is_unusable(given: Any) -> None:
    assert started_with(given) == [("call", "toolu_1", UNUSABLE), END]


def test_input_sent_in_deltas_is_the_calls_input_when_the_start_held_none() -> None:
    assert started_with({}, block_json(0, '{"q":2}')) == [("call", "toolu_1", {"q": 2}), END]


def test_input_sent_in_deltas_after_a_start_that_held_input_fails_the_stream() -> None:
    assert started_with({"q": 1}, block_json(0, '{"q":2}')) == FAILED


def test_a_call_with_no_input_at_all_takes_none() -> None:
    assert started_with({}) == [("call", "toolu_1", {}), END]


def test_input_sent_with_the_start_is_sent_back() -> None:
    from prism import Prism
    from prism.http import HttpRequest, HttpStreamResponse
    from prism.streaming.events import ToolCallEvent

    block = {**TOOL, "input": {"q": 1}}
    chunks = [START, block_start(0, block), block_stop(0), DELTA, STOP]

    class Transport:
        def stream(self, request: HttpRequest) -> HttpStreamResponse:
            return HttpStreamResponse(status=200, headers={}, chunks=iter(chunks))

    config = {"api_key": "k", "stream_transport": Transport()}
    pending = Prism.text().using("anthropic", "m", config).with_prompt("p")
    [given] = [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    assert isinstance(given, ToolCall)
    result = ToolResult(given.id, given.name, {}, "ok", given.result_id)
    messages = [
        UserMessage("p"),
        AssistantMessage("", [given]),
        ToolResultMessage([result]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages)
    assert outcome.body is not None, outcome.refused
    [sent] = [b for b in outcome.body["messages"][1]["content"] if b["type"] == "tool_use"]
    assert sent["input"] == {"q": 1}


def test_a_null_index_is_not_a_missing_one() -> None:
    assert got([ev({"type": "content_block_start", "index": None, "content_block": TOOL})]) == (
        FAILED
    )
