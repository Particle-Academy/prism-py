"""An Anthropic stream ends at message_stop, and its calls are released there.

Only a ``tool_use`` block that arrived after the last ``fallback`` block is a
call, in the order the blocks arrived. A block still open at message_stop
leaves the message incomplete, and it reports no call. Nothing after
message_stop is read.

A stream that fails before message_stop -- an error payload, a payload that
does not decode, a block event whose index is missing, not a non-negative
integer or already used, or a stream that ends early -- reports the error and
then exactly one end, last, with finish reason error, no usage and usage
marked missing, and no call. A transport failure is raised, with no call and
no end.

Assertions read only the events a caller receives and how many chunks were read.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.stream_fakes import (
    DELTA,
    ERROR,
    NOT_JSON,
    START,
    STOP,
    TOOL,
    block_json,
    block_start,
    block_stop,
    block_text,
    call,
    ev,
    received,
)

CALL_1 = ("call", "toolu_1", "lookup")
CALL_2 = ("call", "toolu_2", "lookup")
END = ("end", "tool-calls", (3, 4), False)
FAILED_END = ("end", "error", None, True)


def test_the_calls_and_the_end_arrive_at_message_stop() -> None:
    chunks = [START, *call(0), block_start(1, {"type": "text", "text": ""}), block_text(1, "x")]
    chunks += [block_stop(1), DELTA, STOP]
    assert received(chunks) == ([("text", "x"), CALL_1, END], len(chunks))


def test_a_stream_with_no_optional_markers_still_delivers_its_calls() -> None:
    assert received([START, *call(0), STOP]) == ([CALL_1, ("end", "stop", None, True)], 5)


AFTER_STOP = [
    pytest.param([ERROR], id="error"),
    pytest.param([NOT_JSON], id="not-json"),
    pytest.param(call(1, "toolu_2"), id="another-call"),
]


@pytest.mark.parametrize("tail", AFTER_STOP)
def test_nothing_after_message_stop_is_read(tail: list[str]) -> None:
    chunks = [START, *call(0), DELTA, STOP]
    assert received([*chunks, *tail]) == ([CALL_1, END], len(chunks))


FAILURES = [
    pytest.param([ERROR], ("error", "overloaded_error"), id="error-payload"),
    pytest.param([NOT_JSON], ("error", "stream_decode_error"), id="not-json"),
    pytest.param([DELTA], ("error", "incomplete_stream"), id="ends-early"),
]


@pytest.mark.parametrize(("tail", "error"), FAILURES)
def test_a_failure_before_message_stop_reports_one_error_one_end_and_no_call(
    tail: list[str], error: tuple[str, str]
) -> None:
    events, _ = received([START, *call(0), *tail])
    assert events == [error, FAILED_END]


def test_a_transport_failure_before_message_stop_is_raised_with_no_call_and_no_end() -> None:
    events, _ = received([START, *call(0), DELTA], fail=True)
    assert [e for e in events if e[0] in ("call", "end")] == []
    assert events[-1] == ("raised", "transport")


def test_a_block_still_open_at_message_stop_gives_no_call() -> None:
    chunks = [START, *call(0), block_start(1, {**TOOL, "id": "toolu_2"}), block_json(1, '{"q":')]
    assert received([*chunks, DELTA, STOP]) == (
        [("error", "incomplete_stream"), FAILED_END],
        len(chunks) + 2,
    )


def _bad(index: Any) -> list[str]:
    return [block_start(index, TOOL), block_json(index, "{}"), block_stop(index)]


BAD_INDEX = [
    pytest.param(
        [ev({"type": "content_block_start", "content_block": TOOL}), block_json(0, "{}")],
        id="missing",
    ),
    pytest.param(_bad("0"), id="string"),
    pytest.param(_bad(-1), id="negative"),
    pytest.param(_bad(True), id="bool"),
    pytest.param(_bad(0.0), id="float"),
    pytest.param(
        [block_start(0, TOOL), block_start(0, {**TOOL, "id": "toolu_2"})], id="reused-open"
    ),
    pytest.param([*call(0), *call(0, "toolu_2")], id="reused-closed"),
    pytest.param([block_start(0, TOOL), block_json(None, "{}")], id="delta-missing"),
    pytest.param([block_start(0, TOOL), block_json(0, "{}"), block_stop(-1)], id="stop-negative"),
]


@pytest.mark.parametrize("blocks", BAD_INDEX)
def test_a_block_event_whose_index_cannot_place_it_fails_the_stream(blocks: list[str]) -> None:
    events, _ = received([START, *blocks, DELTA, STOP])
    assert events == [("error", "stream_decode_error"), FAILED_END]


FALLBACK = {"type": "fallback"}


def test_calls_that_arrived_before_a_fallback_are_not_calls_whatever_their_index() -> None:
    chunks = [START, *call(1), block_start(0, FALLBACK), block_stop(0), *call(2, "toolu_2")]
    assert received([*chunks, DELTA, STOP])[0] == [CALL_2, END]


def test_a_call_that_arrived_after_a_fallback_is_a_call_whatever_its_index() -> None:
    chunks = [START, block_start(1, FALLBACK), block_stop(1), *call(0)]
    assert received([*chunks, DELTA, STOP])[0] == [CALL_1, END]


def test_calls_are_released_in_the_order_their_blocks_arrived() -> None:
    chunks = [START, *call(3, "toolu_2"), *call(1)]
    assert received([*chunks, DELTA, STOP])[0] == [CALL_2, CALL_1, END]


NOT_A_CALL = [
    pytest.param({"type": "thinking", "thinking": ""}, id="thinking"),
    pytest.param({"type": "redacted_thinking", "data": "x"}, id="redacted-thinking"),
    pytest.param(
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        id="server-tool-use",
    ),
]


@pytest.mark.parametrize("block", NOT_A_CALL)
def test_only_a_tool_use_block_is_a_call(block: dict[str, Any]) -> None:
    chunks = [START, block_start(0, block), block_stop(0), *call(1)]
    assert received([*chunks, DELTA, STOP])[0] == [CALL_1, END]
