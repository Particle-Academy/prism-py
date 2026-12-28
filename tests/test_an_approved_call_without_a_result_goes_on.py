"""A stored call a person approved, with no result and a later turn behind it.

Nothing says whether it ran, so the request holds a result that says it may have.
Every other call without a result is sent as it is stored.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send, wire_messages

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

MAY_HAVE_RUN = "it may have run"
MORE = UserMessage("more")


def asked(*calls: str) -> AssistantMessage:
    """A turn whose first call a person was asked about."""
    return AssistantMessage(
        "",
        [ToolCall(call, "lookup", {"n": at}, call) for at, call in enumerate(calls)],
        tool_approval_requests=[{"approval_id": "apr_1", "tool_call_id": calls[0]}],
    )


def said(*verdicts: Any, approval: str = "apr_1") -> ToolResultMessage:
    answers = [{"approval_id": approval, "approved": verdict} for verdict in verdicts]
    return ToolResultMessage([], tool_approval_responses=answers)


def result(call: str) -> ToolResultMessage:
    return ToolResultMessage([ToolResult(call, "lookup", {}, "done", call)])


def read_for(route: str, messages: list[Message], entry: str = "text") -> list[tuple[str, str]]:
    """The results of the request, as the call's id and what the model reads."""
    seen = send(route, [UserMessage("q"), *messages], entry=entry)
    assert seen.refused is None and seen.body is not None, seen.refused
    read = []
    for item in wire_messages(route, seen.body):
        blocks = item["content"] if isinstance(item.get("content"), list) else []
        for each in (item, *blocks):
            call = each.get("tool_use_id") or each.get("tool_call_id") or each.get("call_id")
            if call and "arguments" not in each:
                read.append((call, str(each.get("content") or each.get("output"))))
    return read


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("entry", ENTRIES)
def test_the_model_reads_that_it_may_have_run(route: str, entry: str) -> None:
    ((call, words),) = read_for(route, [asked("c_1"), said(True), MORE], entry)
    assert call == "c_1" and MAY_HAVE_RUN in words


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([asked("c_1"), said(True), AssistantMessage("so"), MORE], id="a-reply-after"),
        pytest.param([asked("c_1", "c_2"), result("c_2"), said(True), MORE], id="another-result"),
        pytest.param([asked("c_1"), said(True, True), MORE], id="the-yes-twice"),
    ],
)
def test_so_does_it_with_another_message_beside_it(route: str, messages: list[Message]) -> None:
    ((_, words),) = [each for each in read_for(route, messages) if each[0] == "c_1"]
    assert MAY_HAVE_RUN in words


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([asked("c_1"), said(True)], id="nothing-after-the-yes"),
        pytest.param([asked("c_1"), MORE], id="no-answer"),
        pytest.param([asked("c_1"), said(False), MORE], id="a-no"),
        pytest.param([asked("c_1"), said(True, False), MORE], id="a-yes-and-a-no"),
        pytest.param([asked("c_1"), said(1), MORE], id="not-a-clear-yes"),
        pytest.param([asked("c_1"), said(True, approval="apr_2"), MORE], id="another-question"),
        pytest.param([asked("c_1", "c_1"), said(True), MORE], id="two-calls-with-the-id"),
    ],
)
def test_control_any_other_is_sent_as_it_is_stored(route: str, messages: list[Message]) -> None:
    assert read_for(route, messages) == []


def asked_as_well(*calls: str) -> AssistantMessage:
    """Another turn whose question has the same approval id."""
    turn = asked(*calls)
    turn.content = "again"
    return turn


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([asked("c_0"), asked_as_well("c_1"), said(True), MORE], id="before"),
        pytest.param([asked("c_1"), said(True), asked_as_well("c_2"), MORE], id="after"),
        pytest.param([asked("c_1"), said(True), MORE, asked_as_well("c_1"), MORE], id="same-call"),
    ],
)
def test_a_yes_that_two_questions_share_is_for_neither_call(
    route: str, messages: list[Message]
) -> None:
    assert read_for(route, messages) == []


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_a_yes_that_two_questions_of_one_turn_share_is_for_neither_call(route: str) -> None:
    turn = asked("c_1", "c_2")
    turn.tool_approval_requests.append({"approval_id": "apr_1", "tool_call_id": "c_2"})
    assert read_for(route, [turn, said(True), MORE]) == []


def shown_again(call: str = "c_1") -> AssistantMessage:
    """A later message without a call that holds the same question once more."""
    question = {"approval_id": "apr_1", "tool_call_id": call}
    return AssistantMessage("Shall I?", tool_approval_requests=[question])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("place", ["later", "same-turn"])
def test_one_question_stored_twice_is_one_question(route: str, place: str) -> None:
    turn = asked("c_1")
    if place == "same-turn":
        turn.tool_approval_requests *= 2
    again = [shown_again()] if place == "later" else []
    read = read_for(route, [turn, *again, said(True), MORE])
    assert [call for call, words in read if MAY_HAVE_RUN in words] == ["c_1"]


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize("verdicts", [(True, False), (False, True)])
def test_a_no_wins_over_every_copy_of_the_question(route: str, verdicts: tuple[bool, bool]) -> None:
    first, second = verdicts
    messages: list[Message] = [asked("c_1"), said(first), shown_again(), said(second), MORE]
    assert read_for(route, messages) == []


def another_question(approval: str = "apr_2") -> AssistantMessage:
    """A later message without a call that asks about the call once more."""
    question = {"approval_id": approval, "tool_call_id": "c_1"}
    return AssistantMessage("Shall I now?", tool_approval_requests=[question])


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(
            [asked("c_1"), said(True), another_question(), said(False, approval="apr_2"), MORE],
            id="after-the-yes",
        ),
        pytest.param(
            [asked("c_1"), another_question(), said(False, approval="apr_2"), said(True), MORE],
            id="before-the-yes",
        ),
    ],
)
def test_a_no_to_a_later_question_about_the_call_counts(
    route: str, messages: list[Message]
) -> None:
    assert read_for(route, messages) == []


@pytest.mark.parametrize("route", ROUTES)
def test_control_a_later_question_that_got_no_no(route: str) -> None:
    messages: list[Message] = [asked("c_1"), said(True), another_question(), MORE]
    ((_, words),) = read_for(route, messages)
    assert MAY_HAVE_RUN in words


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_control_a_no_of_an_earlier_turn_is_not_for_a_new_call_under_the_id(route: str) -> None:
    question = {"approval_id": "apr_2", "tool_call_id": "c_1"}
    again = AssistantMessage(
        "", [ToolCall("c_1", "lookup", {"n": 9}, "c_1")], tool_approval_requests=[question]
    )
    messages = [asked("c_1"), said(False), result("c_1"), again, said(True, approval="apr_2"), MORE]
    assert [MAY_HAVE_RUN in words for _, words in read_for(route, messages)] == [False, True]


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([asked("c_1"), shown_again("c_2"), said(True), MORE], id="another-call"),
        pytest.param(
            [asked("c_1"), result("c_1"), asked("c_1"), shown_again(), said(True), MORE],
            id="an-id-of-two-calls",
        ),
    ],
)
def test_a_question_that_names_another_call_or_an_id_of_two_calls(
    route: str, messages: list[Message]
) -> None:
    assert not any(MAY_HAVE_RUN in words for _, words in read_for(route, messages))


@pytest.mark.parametrize("route", ROUTES)
def test_control_a_stored_result_stays_the_only_one(route: str) -> None:
    ((call, words),) = read_for(route, [asked("c_1"), said(True), result("c_1"), MORE])
    assert call == "c_1" and "done" in words


def test_nothing_is_added_where_the_request_continues_a_stored_response() -> None:
    messages: list[Message] = [UserMessage("q"), asked("c_1"), said(True), MORE]
    seen = send("openai", messages, provider_options={"previous_response_id": "resp_0"})
    assert seen.refused is None and MAY_HAVE_RUN not in seen.raw
