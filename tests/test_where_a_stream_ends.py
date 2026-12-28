"""Where a chat-format stream ends, and what an app is told when it ends early.

Nothing is read after ``[DONE]``, after Mistral's finish reason or after a
reported error. A reply that reported an error, or that broke off, gives that one
error and no call. ``[DONE]`` ends a Chat Completions reply that named no reason.

Assertions read only the events an app gets.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import answer, chat_chunk, events, fragment, read, streamed, whole
from tests.stream_fakes import ev

from prism import Prism, PrismError
from prism.providers.openai.batch import parse_batch_results

DONE = "data: [DONE]\n\n"
CHAT, MISTRAL = "chat_completions", "mistral"
CALL = chat_chunk([fragment(0, "call00001", "lookup", '{"q":1}')])
GIVEN = ("call", "call00001", {"q": 1})
ERROR = {"type": "server_error", "message": "m"}
FAILED_END, UNKNOWN_END = ("end", "error"), ("end", "unknown")


@pytest.mark.parametrize("tail", [[ev({"error": ERROR}), DONE], [ev({"error": ERROR})]])
@pytest.mark.parametrize("route", [CHAT, MISTRAL])
def test_an_error_ends_the_stream_and_the_call_before_it_is_not_given(
    route: str, tail: list[str]
) -> None:
    chunks = [chat_chunk(text="x"), CALL, *tail]
    assert events(route, chunks) == [("text", "x"), ("error", "server_error")]


@pytest.mark.parametrize("route", [CHAT, MISTRAL])
def test_so_does_an_error_on_the_chunk_that_carries_the_finish_reason(route: str) -> None:
    chunks = [CALL, chat_chunk(finish="tool_calls", error=ERROR), DONE]
    assert events(route, chunks) == [("error", "server_error")]


@pytest.mark.parametrize("route", [CHAT, MISTRAL])
def test_so_does_an_error_that_says_nothing(route: str) -> None:
    assert events(route, [CALL, ev({"error": {}}), DONE]) == [("error", "unknown_error")]


@pytest.mark.parametrize("before", [[], [CALL]], ids=["alone", "after-a-call"])
def test_a_chunk_that_is_itself_an_error_ends_a_mistral_stream(before: list[str]) -> None:
    chunks = [*before, ev({"object": "error", **ERROR}), DONE]
    assert events(MISTRAL, chunks) == [("error", "server_error")]


@pytest.mark.parametrize("tail", [[], [DONE]], ids=["closed", "done"])
@pytest.mark.parametrize(
    ("chunks", "given"),
    [([CALL], []), ([chat_chunk(text="x")], [("text", "x")])],
    ids=["call", "text"],
)
def test_a_mistral_stream_without_a_finish_reason_reports_that_it_was_cut_off(
    chunks: list[str], given: list[Any], tail: list[str]
) -> None:
    expected = [*given, ("error", "incomplete_stream"), FAILED_END]
    assert events(MISTRAL, [*chunks, *tail]) == expected


@pytest.mark.parametrize(
    ("chunks", "given"),
    [
        ([CALL], []),
        ([chat_chunk([fragment(0, "call00001", "lookup")])], []),
        ([chat_chunk(text="x"), CALL], [("text", "x")]),
        ([chat_chunk(text="Half "), chat_chunk(text="an")], [("text", "Half "), ("text", "an")]),
    ],
    ids=["a-whole-call", "a-call-without-input", "text-then-a-call", "text"],
)
def test_a_chat_completions_stream_that_broke_off_gives_no_call(
    chunks: list[str], given: list[Any]
) -> None:
    assert events(CHAT, chunks) == [*given, ("error", "incomplete_stream"), FAILED_END]


@pytest.mark.parametrize("done", [DONE, DONE.rstrip()], ids=["a-line", "no-line-end"])
@pytest.mark.parametrize("finish", [None, ""], ids=["no-reason", "an-empty-reason"])
def test_done_without_a_finish_reason_ends_a_chat_completions_reply(
    finish: str | None, done: str
) -> None:
    last = chat_chunk(finish=finish)
    text = [("text", "x"), ("text-complete", "x")]
    assert events(CHAT, [chat_chunk(text="x"), CALL, last, done]) == [*text, GIVEN, UNKNOWN_END]
    assert events(CHAT, [chat_chunk(text="x"), last, done]) == [*text, UNKNOWN_END]


@pytest.mark.parametrize("given", ["", '{"q":', '{"q":1'], ids=["none", "cut", "not-closed"])
def test_a_last_call_that_could_be_incomplete_before_done_cannot_run(given: str) -> None:
    second = chat_chunk([fragment(1, "call00002", "lookup", given)])
    assert events(CHAT, [CALL, second, DONE]) == [
        GIVEN,
        ("call", "call00002", "malformed_tool_call_arguments"),
        UNKNOWN_END,
    ]


ONE, TWO, CUT = ("call00001", '{"q":1}'), ("call00002", '{"q":2}'), ("call00002", '{"q":')
SECOND = ("call", "call00002", {"q": 2})
CUT_READ = ("call", "call00002", "malformed_tool_call_arguments")


@pytest.mark.parametrize(
    ("calls", "given"),
    [
        ([ONE], [GIVEN]),
        ([ONE, TWO], [GIVEN, SECOND]),
        ([ONE, CUT], [GIVEN, CUT_READ]),
        ([], []),
    ],
    ids=["one", "two", "the-last-is-cut", "none"],
)
@pytest.mark.parametrize("route", [CHAT, MISTRAL])
def test_a_reply_that_finishes_with_stop_gives_its_calls_as_one_with_tool_calls(
    route: str, calls: list[Any], given: list[Any]
) -> None:
    assert events(route, streamed(route, calls, "stop")) == [*given, ("end", "stop")]
    assert events(route, streamed(route, calls, "tool_calls")) == [*given, ("end", "tool-calls")]

    response = answer(route, whole(route, calls, "stop"))
    assert [("call", call.id, read(call)) for call in response.tool_calls] == given
    assert response.finish_reason.value == "stop"


def test_a_second_finish_reason_gives_nothing_twice() -> None:
    finish = chat_chunk(finish="tool_calls")
    got = events(MISTRAL, [chat_chunk(text="x"), CALL, finish, finish, DONE])
    assert got == [("text", "x"), ("text-complete", "x"), GIVEN, ("end", "tool-calls")]


NOT_READ_ON = [
    pytest.param(
        CHAT, [CALL, chat_chunk(finish="tool_calls")], [GIVEN, ("end", "tool-calls")], id="chat"
    ),
    pytest.param(MISTRAL, [CALL], [("error", "incomplete_stream"), FAILED_END], id="mistral"),
    pytest.param("openai", [], [("error", "incomplete_stream")], id="responses"),
]


@pytest.mark.parametrize(("route", "chunks", "expected"), NOT_READ_ON)
def test_nothing_is_read_after_done(route: str, chunks: list[str], expected: list[Any]) -> None:
    assert events(route, [*chunks, DONE], held=True) == expected


def test_a_mistral_stream_is_not_read_past_its_finish_reason() -> None:
    got = events(MISTRAL, [CALL, chat_chunk(finish="tool_calls")], held=True)
    assert got == [GIVEN, ("end", "tool-calls")]


# ---------------------------------------------------------------------------
# An empty finish reason is none
# ---------------------------------------------------------------------------


def test_an_empty_finish_reason_does_not_complete_the_text() -> None:
    chunks = [chat_chunk(text="a", finish=""), chat_chunk(text="b", finish="")]
    got = events(CHAT, [*chunks, chat_chunk(finish="stop"), DONE])
    assert got == [("text", "a"), ("text", "b"), ("text-complete", "ab"), ("end", "stop")]


def test_an_empty_finish_reason_does_not_replace_the_real_one() -> None:
    chunks = [CALL, chat_chunk(finish="tool_calls"), chat_chunk(finish=""), DONE]
    assert events(CHAT, chunks) == [GIVEN, ("end", "tool-calls")]


def test_an_empty_finish_reason_does_not_cut_a_refusal_short() -> None:
    def refused(words: str, finish: str) -> str:
        choice = {"index": 0, "delta": {"refusal": words}, "finish_reason": finish}
        return ev({"id": "r1", "model": "m", "choices": [choice]})

    class Transport:
        def stream(self, request: Any) -> Any:
            from prism.http import HttpStreamResponse

            chunks = [refused("I ", ""), refused("cannot.", "stop"), DONE]
            return HttpStreamResponse(status=200, headers={}, chunks=iter(chunks))

    config = {
        "api_key": "k",
        "stream_transport": Transport(),
        "api_format": "chat_completions",
        "url": "https://llm.example.test/v1",
    }
    with pytest.raises(PrismError) as raised:
        list(Prism.text().using("openai", "m", config).with_prompt("p").as_stream())
    assert str(raised.value).endswith("I cannot.")


# ---------------------------------------------------------------------------
# A reply that cannot be read fails with a code
# ---------------------------------------------------------------------------

DEEP = '{"id":' + "[" * 200_000
ROUTES = ["anthropic", "openai", CHAT, MISTRAL]


@pytest.mark.parametrize("route", ROUTES)
def test_a_whole_reply_nested_too_deep_is_refused_with_a_code(route: str) -> None:
    with pytest.raises(PrismError) as raised:
        answer(route, DEEP)
    assert raised.value.code == "provider_response_error"


@pytest.mark.parametrize("route", ROUTES)
def test_a_streamed_chunk_nested_too_deep_is_a_decode_error(route: str) -> None:
    assert events(route, [f"data: {DEEP}\n\n"])[0] == ("error", "stream_decode_error")


def test_structured_text_nested_too_deep_is_no_structured_answer() -> None:
    message = {"role": "assistant", "content": DEEP}
    body = {"id": "r1", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
    assert answer(CHAT, body, "structured").structured is None


def test_a_batch_result_nested_too_deep_is_passed_over_like_any_other_bad_line() -> None:
    line = '{"custom_id":"a","error":{"code":"batch_expired"}}'
    assert [item.custom_id for item in parse_batch_results(f"{DEEP}\n{line}")] == ["a"]


@pytest.mark.parametrize("reason", [{"a": 1}, ["max_tokens"]], ids=["object", "list"])
def test_an_anthropic_stop_reason_that_is_not_text_is_unknown(reason: Any) -> None:
    block = {"type": "text", "text": "x"}
    whole = {"id": "r1", "model": "m", "content": [block], "stop_reason": reason}
    assert answer("anthropic", whole).finish_reason.value == "unknown"
    got = events(
        "anthropic",
        [
            ev({"type": "message_start", "message": {"id": "r1", "model": "m"}}),
            ev({"type": "message_delta", "delta": {"stop_reason": reason}}),
            ev({"type": "message_stop"}),
        ],
    )
    assert got == [("end", "unknown")]
