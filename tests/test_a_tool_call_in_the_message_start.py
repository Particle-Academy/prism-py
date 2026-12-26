"""A tool call in an Anthropic ``message_start`` arrives in a block too, or the stream fails.

Anthropic sends the content of a message in block events after an empty list. A server may
copy the whole reply into the first event as well: the call then counts once, as its block
sent it. Judged on the events an app gets.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import events
from tests.stream_fakes import STOP, TOOL, block_start, block_stop, block_text, call, ev

CALL = {**TOOL, "input": {"q": "a"}}
SECOND = {**CALL, "id": "toolu_2"}
TEXT = {"type": "text", "text": "there"}
NO_ID = {"type": "tool_use", "name": "lookup", "input": {"q": "a"}}
FALLBACK = [block_start(2, {"type": "fallback"}), block_stop(2)]
HI = [block_start(0, {"type": "text", "text": ""}), block_text(0, "hi")]
FAILED = [("text", "hi"), ("error", "stream_decode_error"), ("end", "error")]
GIVEN = [("text", "hi"), ("call", "toolu_1", {"q": "a"}), ("end", "tool-calls")]


def start(*content: dict[str, Any]) -> str:
    message = {"id": "msg_1", "model": "m", "content": content, "usage": {"input_tokens": 3}}
    return ev({"type": "message_start", "message": message})


def got(starts: list[str], blocks: list[str], reason: str = "tool_use") -> list[Any]:
    """The events of a message with one text and ``blocks``, without the whole text."""
    delta = {"type": "message_delta", "delta": {"stop_reason": reason}}
    chunks = [*starts, *HI, block_stop(0), *blocks, ev(delta), STOP]
    return [event for event in events("anthropic", chunks) if event[0] != "text-complete"]


@pytest.mark.parametrize("reason", ["tool_use", "end_turn"])
@pytest.mark.parametrize("content", [[CALL], [TEXT, CALL]], ids=["alone", "after-text"])
def test_a_call_only_there_fails_the_stream(content: list[dict[str, Any]], reason: str) -> None:
    assert got([start(*content)], [], reason) == FAILED


WITHOUT_ID = pytest.mark.parametrize(
    "own",
    [NO_ID, *({**NO_ID, "id": empty} for empty in (None, "", chr(0x200B)))],
    ids=["missing", "null", "empty", "invisible"],
)


def sent(index: int, own: dict[str, Any]) -> list[str]:
    return [block_start(index, {**own, "input": {}}), *call(index)[1:]]


@WITHOUT_ID
@pytest.mark.parametrize("blocks", [[], call(1)], ids=["only-there", "a-call-with-an-id-arrives"])
def test_a_call_without_an_id_there_fails(own: dict[str, Any], blocks: list[str]) -> None:
    assert got([start(own)], blocks) == FAILED


@WITHOUT_ID
def test_a_call_that_has_no_id_in_either_place_is_given_once(own: dict[str, Any]) -> None:
    [text, (kind, _, arguments), end] = got([start(own)], sent(1, own))
    assert [text, kind, arguments, end] == [GIVEN[0], "call", {"q": "a"}, GIVEN[2]]


def test_one_of_two_calls_without_an_id_that_does_not_arrive_fails_the_stream() -> None:
    assert got([start(NO_ID, NO_ID)], sent(1, NO_ID)) == FAILED


@pytest.mark.parametrize("content", [[CALL, SECOND], [CALL, CALL]], ids=["two-ids", "one-id"])
def test_one_of_two_calls_there_that_does_not_arrive_fails_the_stream(
    content: list[dict[str, Any]],
) -> None:
    assert got([start(*content)], call(1)) == FAILED


def test_two_calls_with_one_id_that_both_arrive_are_refused_for_their_id() -> None:
    both = [*call(1), *call(2)]
    assert got([start(CALL, CALL)], both) == [("text", "hi"), ("raised", "duplicate_tool_call_id")]


@pytest.mark.parametrize("given", [{"q": "a"}, {"q": "b"}, {}], ids=["same", "other", "empty"])
def test_a_call_that_arrives_is_given_once_as_its_block_sent_it(given: dict[str, Any]) -> None:
    assert got([start({**CALL, "input": given})], call(1)) == GIVEN


def test_so_it_is_when_the_message_start_comes_twice() -> None:
    assert got([start(CALL), start(CALL)], call(1)) == GIVEN


def test_a_call_that_arrived_before_a_fallback_is_declined_as_ever() -> None:
    blocks = [*call(1), *FALLBACK]
    assert got([start(CALL)], blocks, "end_turn") == [("text", "hi"), ("end", "stop")]


def test_a_call_only_there_fails_the_stream_with_a_text_left_open_too() -> None:
    received = events("anthropic", [start(CALL), *HI, STOP])
    assert [event for event in received if event[0] != "text-complete"] == FAILED


def test_a_stream_cut_off_keeps_its_own_error() -> None:
    received = events("anthropic", [start(CALL), *HI, block_stop(0)])
    assert [event for event in received if event[0] != "text-complete"] == [
        ("text", "hi"),
        ("error", "incomplete_stream"),
        ("end", "error"),
    ]


@pytest.mark.parametrize("content", [[], [TEXT]], ids=["nothing", "text"])
def test_the_stream_goes_on_without_a_call_there(content: list[dict[str, Any]]) -> None:
    assert got([start(*content)], [], "end_turn") == [("text", "hi"), ("end", "stop")]
