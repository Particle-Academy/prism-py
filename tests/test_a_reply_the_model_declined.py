"""An OpenAI Responses reply the model declined, and one that ended in an error.

The finish reason of a declined reply is ``refusal`` and the words are in its
additional content under ``refusal``; the text stays as the model wrote it.
Streamed, both are on the end event.

Assertions read only what an app gets.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.reply_fakes import MISSING, UNUSABLE, Server, answer, events, read
from tests.stream_fakes import ev, received

from prism import Prism
from prism.streaming.events import ErrorEvent, StreamEndEvent, ToolCallEvent

WORDS = "I can't help with that."
DECLINED = {"type": "refusal", "refusal": WORDS}
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup"}


def message(*content: Any) -> dict[str, Any]:
    return {"type": "message", "status": "completed", "content": list(content)}


def text(value: str) -> dict[str, Any]:
    return {"type": "output_text", "text": value}


def body(*output: Any, **extra: Any) -> dict[str, Any]:
    return {"id": "r1", "model": "m", "status": "completed", "output": list(output), **extra}


@pytest.mark.parametrize("entry", ["text", "structured"])
def test_a_declined_reply_says_so_and_keeps_the_words(entry: str) -> None:
    response = answer("openai", body(message(DECLINED)), entry)
    assert response.finish_reason.value == "refusal"
    assert response.additional_content["refusal"] == WORDS
    assert response.text == ""


@pytest.mark.parametrize(
    ("output", "written"),
    [
        pytest.param([message(text("a"), DECLINED)], "a", id="beside-text"),
        pytest.param([message(DECLINED), message(text("a"))], "a", id="in-an-earlier-message"),
    ],
)
def test_the_text_beside_the_refusal_is_kept(output: list[Any], written: str) -> None:
    response = answer("openai", body(*output))
    assert response.finish_reason.value == "refusal"
    assert response.additional_content["refusal"] == WORDS
    assert response.text == written


def test_a_refusal_without_words_is_still_one() -> None:
    response = answer("openai", body(message({"type": "refusal", "refusal": None})))
    assert response.finish_reason.value == "refusal"
    assert response.additional_content["refusal"] == ""


def test_an_answer_with_a_null_refusal_member_is_no_refusal() -> None:
    response = answer("openai", body(message({**text("a"), "refusal": None})))
    assert response.finish_reason.value == "stop"
    assert "refusal" not in response.additional_content


def test_an_incomplete_reply_keeps_its_own_reason() -> None:
    reason = {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}
    response = answer("openai", body(message(DECLINED), **reason))
    assert response.finish_reason.value == "content-filter"
    assert response.additional_content["refusal"] == WORDS


# ---------------------------------------------------------------------------
# Streamed
# ---------------------------------------------------------------------------


def words_event(kind: str, field: str, words: str, index: int = 0) -> str:
    place = {"item_id": "msg_1", "content_index": index}
    return ev({"type": f"response.refusal.{kind}", **place, field: words})


def completed(*output: Any, **extra: Any) -> str:
    return ev({"type": "response.completed", "response": body(*output, **extra)})


def declined(chunks: list[str]) -> tuple[list[Any], Any]:
    """The calls an app gets, and the end event as it is serialised."""
    config = {"api_key": "k", "stream_transport": Server(chunks)}
    stream = list(Prism.text().using("openai", "m", config).with_prompt("p").as_stream())
    assert not any(isinstance(event, ErrorEvent) for event in stream)
    calls = [read(event.tool_call) for event in stream if isinstance(event, ToolCallEvent)]
    [end] = [event for event in stream if isinstance(event, StreamEndEvent)]
    return calls, json.loads(json.dumps(end.to_dict()))


FIRST, REST = WORDS[:5], WORDS[5:]
PIECES = [words_event("delta", "delta", FIRST), words_event("delta", "delta", REST)]
DONE = words_event("done", "refusal", WORDS)


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([*PIECES, DONE, completed(message(DECLINED))], id="everything"),
        pytest.param([*PIECES, completed()], id="only-the-pieces"),
        pytest.param([DONE, completed()], id="only-the-whole-words"),
        pytest.param([completed(message(DECLINED))], id="only-in-the-output"),
        pytest.param(
            [
                words_event("delta", "delta", FIRST, 0),
                words_event("done", "refusal", REST, 1),
                completed(),
            ],
            id="in-two-parts",
        ),
    ],
)
def test_the_end_of_a_declined_stream_says_so_and_holds_the_words(chunks: list[str]) -> None:
    calls, end = declined(chunks)
    assert (calls, end["finish_reason"], end["refusal"]) == ([], "refusal", WORDS)
    assert end["type"] == "stream_end"


def test_the_end_of_an_ordinary_stream_has_no_such_member() -> None:
    _, end = declined([completed(message(text("a")))])
    assert end["finish_reason"] == "stop"
    assert "refusal" not in end


def held(arguments: Any) -> str:
    item = CALL if arguments is MISSING else {**CALL, "arguments": arguments}
    return ev({"type": "response.output_item.done", "item": item})


@pytest.mark.parametrize("how", [[DONE, completed()], [completed(message(DECLINED))]])
@pytest.mark.parametrize(("arguments", "expected"), [("", UNUSABLE), ('{"q":1}', {"q": 1})])
def test_the_last_call_of_a_declined_stream_may_be_unfinished(
    how: list[str], arguments: str, expected: Any
) -> None:
    calls, end = declined([held(arguments), *how])
    assert (calls, end["finish_reason"]) == ([expected], "refusal")


def test_the_same_empty_call_takes_none_in_a_stream_that_was_not_declined() -> None:
    calls, end = declined([held(""), completed()])
    assert (calls, end["finish_reason"]) == ([{}], "stop")


# ---------------------------------------------------------------------------
# Where an error reports itself
# ---------------------------------------------------------------------------

AT_FAULT = {"code": "server_error", "message": "It broke."}


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        pytest.param({"type": "error", **AT_FAULT}, "server_error", id="on-the-event"),
        pytest.param(
            {"type": "error", **AT_FAULT, "code": None}, "unknown_error", id="with-a-null-code"
        ),
        pytest.param({"type": "error", "error": AT_FAULT}, "server_error", id="nested"),
        pytest.param(
            {"type": "response.failed", "response": {"status": "failed", "error": AT_FAULT}},
            "server_error",
            id="in-the-failed-response",
        ),
    ],
)
def test_an_error_keeps_its_code_and_message(payload: dict[str, Any], code: str) -> None:
    config = {"api_key": "k", "stream_transport": Server([ev(payload)])}
    [error] = Prism.text().using("openai", "m", config).with_prompt("p").as_stream()
    assert isinstance(error, ErrorEvent)
    assert (error.code, error.message) == (code, "It broke.")


# ---------------------------------------------------------------------------
# A Chat Completions stream that loses its connection
# ---------------------------------------------------------------------------


def test_a_lost_chat_connection_is_raised_after_usage_was_reported() -> None:
    usage = {"prompt_tokens": 3, "completion_tokens": 4}
    choice = {"index": 0, "delta": {"content": "x"}, "finish_reason": None}
    chunk = ev({"id": "r1", "model": "m", "choices": [choice], "usage": usage})
    got, _ = received([chunk], fail=True, route="chat_completions")
    assert (got[0], got[-1]) == (("text", "x"), ("raised", "transport"))
    assert not [event for event in got if event[0] == "end"]


def test_a_reply_that_declined_and_was_never_completed_is_cut_off() -> None:
    assert events("openai", [*PIECES, DONE]) == [("error", "incomplete_stream")]


def test_a_failed_reply_is_not_reported_as_declined() -> None:
    failed = {**message(DECLINED), "status": "failed"}
    response = answer("openai", body(failed, status="failed"))
    assert response.finish_reason.value == "error"
    assert response.additional_content["refusal"] == WORDS


def test_the_last_call_of_a_declined_reply_may_be_unfinished() -> None:
    first = {**CALL, "id": "fc_0", "call_id": "call_0", "arguments": ""}
    response = answer("openai", body(message(DECLINED), first, {**CALL, "arguments": ""}))
    assert response.finish_reason.value == "refusal"
    assert [read(call) for call in response.tool_calls] == [{}, UNUSABLE]


@pytest.mark.parametrize(
    ("kind", "status", "reported"),
    [("completed", None, "refusal"), ("incomplete", "incomplete", "length")],
)
def test_only_a_completed_stream_ends_as_declined(kind: str, status: Any, reported: str) -> None:
    reply = {**body(message(DECLINED)), "status": status}
    _, end = declined([ev({"type": f"response.{kind}", "response": reply})])
    assert (end["finish_reason"], "refusal" in end) == (reported, reported == "refusal")
