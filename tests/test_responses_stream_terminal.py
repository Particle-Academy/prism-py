"""An OpenAI Responses stream ends at response.completed, and its calls are released there.

The function calls and the end are held until response.completed and yielded
there; nothing after it is read. A stream that fails before it -- an error
event, response.failed, a payload that does not decode, or a stream that ends
early -- reports the error alone: no call, and no end. A transport failure is
raised, with no call and no end. An incomplete response reports its end and
no call.

Assertions read only the events a caller receives and how many chunks were read.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.stream_fakes import NOT_JSON, ev, received

CREATED = ev({"type": "response.created", "response": {"model": "m"}})
CALL = ev(
    {
        "type": "response.output_item.done",
        "item": {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": '{"q":"a"}',
        },
    }
)
TEXT = ev({"type": "response.output_text.delta", "delta": "x", "item_id": "m1"})
COMPLETED = ev(
    {
        "type": "response.completed",
        "response": {"status": "completed", "usage": {"input_tokens": 3, "output_tokens": 4}},
    }
)
INCOMPLETE = ev(
    {
        "type": "response.incomplete",
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 3, "output_tokens": 4},
        },
    }
)
ERROR = ev({"type": "error", "error": {"code": "server_error", "message": "m"}})
FAILED = ev(
    {
        "type": "response.failed",
        "response": {"status": "failed"},
        "error": {"code": "server_error", "message": "m"},
    }
)

CALL_1 = ("call", "call_1", "lookup")
END = ("end", "stop", (3, 4), False)


def _received(chunks: list[str], fail: bool = False) -> tuple[list[Any], int]:
    return received(chunks, fail, route="openai")


def test_the_calls_and_the_end_arrive_at_response_completed() -> None:
    chunks = [CREATED, CALL, TEXT, COMPLETED]
    assert _received(chunks) == ([("text", "x"), CALL_1, END], 4)


def test_a_stream_with_no_optional_events_still_delivers_its_calls() -> None:
    assert _received([CALL, COMPLETED]) == ([CALL_1, END], 2)


AFTER_COMPLETED = [
    pytest.param([ERROR], id="error"),
    pytest.param([FAILED], id="response-failed"),
    pytest.param([NOT_JSON], id="not-json"),
    pytest.param([CALL], id="another-call"),
]


@pytest.mark.parametrize("tail", AFTER_COMPLETED)
def test_nothing_after_response_completed_is_read(tail: list[str]) -> None:
    chunks = [CREATED, CALL, COMPLETED]
    assert _received([*chunks, *tail]) == ([CALL_1, END], 3)


FAILURES = [
    pytest.param([ERROR], ("error", "server_error"), id="error"),
    pytest.param([FAILED], ("error", "server_error"), id="response-failed"),
    pytest.param([NOT_JSON], ("error", "stream_decode_error"), id="not-json"),
    pytest.param([], ("error", "incomplete_stream"), id="ends-early"),
]


@pytest.mark.parametrize(("tail", "error"), FAILURES)
def test_a_failure_before_response_completed_reports_the_error_alone(
    tail: list[str], error: tuple[str, str]
) -> None:
    # A completed event after the failure is not read: the stream ended there.
    completed_after = [COMPLETED] if tail else []
    events, _ = _received([CREATED, CALL, *tail, *completed_after])
    assert events == [error]


def test_a_transport_failure_before_response_completed_is_raised_with_no_call_and_no_end() -> None:
    events, _ = _received([CREATED, CALL], fail=True)
    assert [e for e in events if e[0] in ("call", "end")] == []
    assert events[-1] == ("raised", "transport")


def test_an_incomplete_response_reports_its_end_and_no_call() -> None:
    assert _received([CREATED, CALL, INCOMPLETE]) == ([("end", "length", (3, 4), False)], 3)
