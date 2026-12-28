"""A reply that stopped before its last call's arguments did not send none.

The call still reaches the app. Reading its arguments is refused, so a tool is
not run on an empty mapping the model never gave. On OpenAI Responses a reply with
the status ``incomplete`` hands over no call at all. In a complete reply, and for a
call that others follow, empty arguments still mean none.

Assertions read only the calls and the finish reason an app gets, and the
request that follows.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import send
from tests.reply_fakes import (
    MISSING,
    UNUSABLE,
    answer,
    chat_chunk,
    events,
    fragment,
    read,
    streamed,
    whole,
)

from prism import AssistantMessage, ToolResult, ToolResultMessage, UserMessage

ONE, TWO = "call00001", "call00002"
FULL = '{"q":1}'


def given(route: str, text: str) -> Any:
    """Arguments as a whole reply sends them: an object on Anthropic, else text."""
    return {FULL: {"q": 1}, "": {}, "{}": {}}[text] if route == "anthropic" else text


def calls_of(response: Any) -> list[Any]:
    return [read(call) for call in response.tool_calls]


CUT_OFF = [
    ("anthropic", "text", "max_tokens", "length"),
    ("anthropic", "text", "pause_turn", "pause"),
    ("anthropic", "text", "refusal", "refusal"),
    ("anthropic", "text", "novel", "unknown"),
    ("openai", "text", "content_filter", "content-filter"),
    ("openai", "text", None, "unknown"),
    ("chat_completions", "text", "length", "length"),
    ("chat_completions", "structured", "content_filter", "content-filter"),
    ("mistral", "text", "length", "length"),
    ("mistral", "text", "content_filter", "content-filter"),
    ("mistral", "text", None, "unknown"),
    ("mistral", "structured", "length", "length"),
]


@pytest.mark.parametrize(("route", "entry", "finish", "reported"), CUT_OFF)
def test_the_last_call_of_a_whole_reply_that_was_cut_off_is_unusable(
    route: str, entry: str, finish: Any, reported: str
) -> None:
    reply = whole(route, [(ONE, given(route, FULL)), (TWO, given(route, ""))], finish)
    response = answer(route, reply, entry)
    held_back = (route, finish) == ("openai", "content_filter")
    assert calls_of(response) == ([] if held_back else [{"q": 1}, UNUSABLE])
    assert response.finish_reason.value == reported


@pytest.mark.parametrize("sent", [pytest.param(MISSING, id="missing"), None])
@pytest.mark.parametrize(
    ("route", "finish"),
    [
        ("anthropic", "max_tokens"),
        ("openai", "content_filter"),
        ("chat_completions", "length"),
        ("mistral", "length"),
    ],
)
def test_so_is_one_with_no_arguments_member_or_a_null_one(
    route: str, finish: str, sent: Any
) -> None:
    calls = calls_of(answer(route, whole(route, [(ONE, sent)], finish)))
    assert calls == ([] if route == "openai" else [UNUSABLE])


STREAM_CUT_OFF = [
    ("anthropic", "max_tokens", "length"),
    ("anthropic", "refusal", "refusal"),
    ("chat_completions", "length", "length"),
    ("chat_completions", "content_filter", "content-filter"),
    ("chat_completions", "novel", "other"),
    ("mistral", "length", "length"),
    ("mistral", "content_filter", "content-filter"),
    ("mistral", "novel", "unknown"),
]


@pytest.mark.parametrize(("route", "finish", "reported"), STREAM_CUT_OFF)
def test_the_last_call_of_a_stream_that_was_cut_off_is_unusable(
    route: str, finish: Any, reported: str
) -> None:
    chunks = streamed(route, [(ONE, FULL), (TWO, MISSING)], finish)
    assert events(route, chunks) == [
        ("call", ONE, {"q": 1}),
        ("call", TWO, UNUSABLE),
        ("end", reported),
    ]


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_the_last_call_of_a_stream_is_the_one_that_started_last(route: str) -> None:
    chunks = [
        chat_chunk([fragment(1, ONE, "lookup")]),
        chat_chunk([fragment(0, TWO, "lookup")]),
        chat_chunk(finish="length"),
    ]
    got = events(route, [*chunks, "data: [DONE]\n\n"])
    calls = {call_id: arguments for _, call_id, arguments in got[:-1]}
    assert (calls, got[-1]) == ({ONE: {}, TWO: UNUSABLE}, ("end", "length"))


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        pytest.param([], ("refused", UNUSABLE), id="refused-without-a-result"),
        pytest.param(["ok"], ("sent", {}), id="answered"),
    ],
)
def test_such_a_call_is_sent_back_only_with_a_result(results: list[str], expected: Any) -> None:
    [call] = answer("anthropic", whole("anthropic", [(ONE, {})], "max_tokens")).tool_calls
    answered = [
        ToolResultMessage([ToolResult(call.id, call.name, {}, result, call.result_id)])
        for result in results
    ]
    turn = AssistantMessage("", [call])
    outcome = send("anthropic", [UserMessage("q"), turn, *answered, UserMessage("e")])
    if outcome.body is None:
        assert ("refused", outcome.refused) == expected
        return
    [block] = [b for b in outcome.body["messages"][1]["content"] if b["type"] == "tool_use"]
    assert ("sent", block["input"]) == expected


# ---------------------------------------------------------------------------
# What stays as it was
# ---------------------------------------------------------------------------

STREAMS = [
    ("anthropic", "max_tokens", "tool_use"),
    ("chat_completions", "length", "tool_calls"),
    ("mistral", "length", "tool_calls"),
]


@pytest.mark.parametrize("route", ["chat_completions", "mistral", "openai"])
def test_an_empty_object_written_as_text_is_no_arguments_in_a_cut_off_reply(route: str) -> None:
    finish = "content_filter" if route == "openai" else "length"
    calls = calls_of(answer(route, whole(route, [(ONE, "{}")], finish)))
    assert calls == ([] if route == "openai" else [{}])


@pytest.mark.parametrize(("route", "cut_off", "_complete"), STREAMS)
def test_so_it_is_in_a_cut_off_stream(route: str, cut_off: str, _complete: str) -> None:
    [call, _] = events(route, streamed(route, [(ONE, "{}")], cut_off))
    assert call == ("call", ONE, {})


@pytest.mark.parametrize(("route", "_cut_off", "complete"), STREAMS)
def test_empty_arguments_mean_none_in_a_complete_stream(
    route: str, _cut_off: str, complete: str
) -> None:
    chunks = streamed(route, [(ONE, MISSING), (TWO, "")], complete)
    assert events(route, chunks)[:-1] == [("call", ONE, {}), ("call", TWO, {})]


@pytest.mark.parametrize(
    ("route", "finish"),
    [("anthropic", "end_turn"), ("chat_completions", "stop"), ("mistral", "stop")],
)
def test_empty_arguments_mean_none_in_a_complete_whole_reply(route: str, finish: str) -> None:
    calls = [(ONE, MISSING), (TWO, given(route, ""))]
    assert calls_of(answer(route, whole(route, calls, finish))) == [{}, {}]


@pytest.mark.parametrize("empty", [pytest.param(MISSING, id="missing"), {}])
def test_so_they_do_in_a_whole_anthropic_reply_that_names_no_stop_reason(empty: Any) -> None:
    calls = [(ONE, {"q": 1}), (TWO, empty)]
    response = answer("anthropic", whole("anthropic", calls, None))
    assert calls_of(response) == [{"q": 1}, {}]
    assert response.finish_reason.value == "unknown"


def test_and_in_an_anthropic_stream_that_stopped_and_named_none() -> None:
    chunks = streamed("anthropic", [(ONE, FULL), (TWO, MISSING)], None)
    assert events("anthropic", chunks) == [
        ("call", ONE, {"q": 1}),
        ("call", TWO, {}),
        ("end", "stop"),
    ]


@pytest.mark.parametrize(("route", "cut_off", "_complete"), STREAMS)
def test_an_empty_call_that_another_follows_takes_none(
    route: str, cut_off: str, _complete: str
) -> None:
    chunks = streamed(route, [(ONE, MISSING), (TWO, FULL)], cut_off)
    assert events(route, chunks)[:-1] == [("call", ONE, {}), ("call", TWO, {"q": 1})]
