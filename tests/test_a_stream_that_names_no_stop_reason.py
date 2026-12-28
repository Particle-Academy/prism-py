"""How an Anthropic stream ended decides whether its last call is complete.

A call with no input looks the same as one cut off before its input. It is
handed over as a call without arguments only when the message stopped, its
block was closed, and the stream named no stop reason, or named one that
finished the reply. Input that cannot be read never runs a tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from prism import Prism, PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ErrorEvent, ToolCallEvent

STOP = {"type": "message_stop"}


def named(reason: Any) -> dict[str, Any]:
    delta = {"stop_reason": reason}
    return {"type": "message_delta", "delta": delta, "usage": {"output_tokens": 1}}


NOTHING_NAMED = {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 2}}
INPUTS = {"empty": "", "complete": '{"n":1}', "unreadable": '{"n":'}


@dataclass
class Ended:
    ran: list[dict[str, Any]] = field(default_factory=list)
    kept_from_running: int = 0
    errors: list[str] = field(default_factory=list)


class Server:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._chunks = [f"data: {json.dumps(payload)}\n\n" for payload in payloads]

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=iter(self._chunks))


def read(given: str, end: list[dict[str, Any]], closed: bool = True) -> Ended:
    """An app that runs its tool for every call whose arguments it can read."""
    block = {"type": "tool_use", "id": "toolu_1", "name": "pay", "input": {}}
    piece = {"type": "input_json_delta", "partial_json": given}
    payloads: list[dict[str, Any]] = [
        {"type": "message_start", "message": {"id": "m", "model": "m", "usage": {}}},
        {"type": "content_block_start", "index": 0, "content_block": block},
        *([{"type": "content_block_delta", "index": 0, "delta": piece}] if given else []),
        *([{"type": "content_block_stop", "index": 0}] if closed else []),
        *end,
    ]
    ended = Ended()
    config = {"api_key": "k", "stream_transport": Server(payloads)}
    for event in Prism.text().using("anthropic", "m", config).with_prompt("q").as_stream():
        if isinstance(event, ErrorEvent):
            ended.errors.append(event.code)
        if isinstance(event, ToolCallEvent):
            try:
                ended.ran.append(event.tool_call.decoded_arguments())
            except PrismError:
                ended.kept_from_running += 1
    return ended


COMPLETE = {
    "nothing named": [STOP],
    "null named": [named(None), STOP],
    "usage alone": [NOTHING_NAMED, STOP],
    "tool_use": [named("tool_use"), STOP],
    "tool_use, then usage alone": [named("tool_use"), NOTHING_NAMED, STOP],
}
CUT_OFF = {
    "max_tokens": [named("max_tokens"), STOP],
    "max_tokens, then usage alone": [named("max_tokens"), NOTHING_NAMED, STOP],
    "a reason nobody knows": [named("later_reason"), STOP],
    "an empty reason": [named(""), STOP],
    "a reason that is no text": [named(5), STOP],
}


@pytest.mark.parametrize("end", COMPLETE.values(), ids=COMPLETE)
def test_a_closed_call_of_a_message_that_stopped_runs(end: list[dict[str, Any]]) -> None:
    assert read(INPUTS["empty"], end) == Ended(ran=[{}])
    assert read(INPUTS["complete"], end) == Ended(ran=[{"n": 1}])


@pytest.mark.parametrize("end", CUT_OFF.values(), ids=CUT_OFF)
def test_a_call_without_input_does_not_run_after_any_other_reason(
    end: list[dict[str, Any]],
) -> None:
    assert read(INPUTS["empty"], end) == Ended(kept_from_running=1)
    assert read(INPUTS["complete"], end) == Ended(ran=[{"n": 1}])


@pytest.mark.parametrize("end", (COMPLETE | CUT_OFF).values(), ids=COMPLETE | CUT_OFF)
def test_input_that_cannot_be_read_never_runs(end: list[dict[str, Any]]) -> None:
    assert read(INPUTS["unreadable"], end) == Ended(kept_from_running=1)


@pytest.mark.parametrize("given", INPUTS.values(), ids=INPUTS)
@pytest.mark.parametrize("end", [[], [named("tool_use")]], ids=["nothing named", "tool_use"])
def test_a_stream_without_its_last_event_hands_over_no_call(
    end: list[dict[str, Any]], given: str
) -> None:
    assert read(given, end) == Ended(errors=["incomplete_stream"])


@pytest.mark.parametrize("given", INPUTS.values(), ids=INPUTS)
@pytest.mark.parametrize("reason", [[], [named("tool_use")]], ids=["nothing named", "tool_use"])
def test_a_block_that_was_not_closed_hands_over_no_call(
    reason: list[dict[str, Any]], given: str
) -> None:
    assert read(given, [*reason, STOP], closed=False) == Ended(errors=["incomplete_stream"])
