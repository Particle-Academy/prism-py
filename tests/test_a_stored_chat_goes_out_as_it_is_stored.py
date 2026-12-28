"""Chat Completions and Mistral: a stored conversation is sent as it is stored.

Ids that repeat and results that name no call go out unchanged, and so does an
empty id. An id stored as null goes out as an empty one. A call whose arguments
cannot be read goes out with none once a later result names its id, and is
refused without one. What a new reply brings is checked before its call is
handed over.

Assertions read only the refusal, what was handed over, and the body sent.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send
from tests.test_an_id_used_again_in_a_later_step import ASK, MORE, NEXT, pairs, read_back
from tests.two_replies import Seen, converse, first_call, result_of

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage
from prism.value_objects.messages import Message

ROUTES = ["chat_completions", "mistral"]
CASES = [(route, entry) for route in ROUTES for entry in ENTRIES]


def call(call_id: Any, arguments: Any) -> ToolCall:
    return ToolCall(call_id, "pay", arguments)


def turn(*calls: ToolCall) -> AssistantMessage:
    return AssistantMessage("", list(calls))


def answers(*given: tuple[Any, str]) -> ToolResultMessage:
    return ToolResultMessage([ToolResult(call_id, "pay", {}, text) for call_id, text in given])


ONE, TWO = {"n": 1}, {"n": 2}

#: The conversation, and every call and result of the request in order.
SENT: dict[str, tuple[list[Message], list[tuple[str, Any, Any]]]] = {
    "two calls under one id, two results": (
        [turn(call("a", ONE), call("a", TWO)), answers(("a", "first"), ("a", "second"))],
        [
            ("call", "a", ONE),
            ("call", "a", TWO),
            ("result", "a", "first"),
            ("result", "a", "second"),
        ],
    ),
    "two calls under one id, one result": (
        [turn(call("a", ONE), call("a", TWO)), answers(("a", "first"))],
        [("call", "a", ONE), ("call", "a", TWO), ("result", "a", "first")],
    ),
    "two results for one call": (
        [turn(call("a", ONE)), answers(("a", "first"), ("a", "second"))],
        [("call", "a", ONE), ("result", "a", "first"), ("result", "a", "second")],
    ),
    "a second result later": (
        [turn(call("a", ONE)), answers(("a", "first")), MORE, answers(("a", "second"))],
        [("call", "a", ONE), ("result", "a", "first"), ("result", "a", "second")],
    ),
    "an earlier call still open": (
        [turn(call("a", ONE)), MORE, turn(call("a", TWO)), answers(("a", "paid"))],
        [("call", "a", ONE), ("call", "a", TWO), ("result", "a", "paid")],
    ),
    "a call without a result": ([turn(call("a", ONE))], [("call", "a", ONE)]),
    "a result that names no call": (
        [turn(call("a", ONE)), answers(("a", "paid"), ("b", "stray"))],
        [("call", "a", ONE), ("result", "a", "paid"), ("result", "b", "stray")],
    ),
    "a result before its call": (
        [answers(("a", "early")), turn(call("a", ONE))],
        [("result", "a", "early"), ("call", "a", ONE)],
    ),
    "a result for an earlier turn": (
        [
            turn(call("a", ONE), call("b", TWO)),
            answers(("b", "two")),
            MORE,
            turn(call("c", ONE)),
            answers(("a", "one")),
        ],
        [
            ("call", "a", ONE),
            ("call", "b", TWO),
            ("result", "b", "two"),
            ("call", "c", ONE),
            ("result", "a", "one"),
        ],
    ),
    "no id": (
        [turn(call("", ONE)), answers(("", "paid"))],
        [("call", "", ONE), ("result", "", "paid")],
    ),
    "an id of a space": (
        [turn(call(" ", ONE)), answers((" ", "paid"))],
        [("call", " ", ONE), ("result", " ", "paid")],
    ),
    "an id that ends in an invisible character": (
        [turn(call("a\u200b", ONE)), answers(("a\u200b", "paid"))],
        [("call", "a\u200b", ONE), ("result", "a\u200b", "paid")],
    ),
    "an id and the same id with a space": (
        [turn(call("a ", ONE)), answers(("a", "paid"))],
        [("call", "a ", ONE), ("result", "a", "paid")],
    ),
    "unreadable arguments and a result": (
        [turn(call("a", "{bad")), answers(("a", "paid"))],
        [("call", "a", {}), ("result", "a", "paid")],
    ),
    "a list with a hole and a result": (
        [turn(call("a", {"0": "x", "2": "y"})), answers(("a", "paid"))],
        [("call", "a", {}), ("result", "a", "paid")],
    ),
    "the text null and a result": (
        [turn(call("a", "null")), answers(("a", "paid"))],
        [("call", "a", {}), ("result", "a", "paid")],
    ),
    "unreadable arguments and only a later call's result": (
        [turn(call("a", "{bad")), MORE, turn(call("a", TWO)), answers(("a", "paid"))],
        [("call", "a", {}), ("call", "a", TWO), ("result", "a", "paid")],
    ),
}


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("kept", [False, True], ids=["new", "stored"])
@pytest.mark.parametrize(("held", "sent"), SENT.values(), ids=SENT)
def test_it_goes_out_as_it_is_stored(
    held: list[Message], sent: list[tuple[str, Any, Any]], kept: bool, route: str, entry: str
) -> None:
    chat = [ASK, *held, NEXT]
    assert pairs(route, send(route, read_back(chat) if kept else chat, entry=entry)) == sent


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize(("kept", "sent"), [(False, None), (True, "")], ids=["new", "stored"])
def test_an_id_that_is_null_goes_out_and_is_empty_once_stored(
    kept: bool, sent: str | None, route: str, entry: str
) -> None:
    chat = [ASK, turn(call(None, ONE)), answers((None, "paid")), NEXT]
    outcome = send(route, read_back(chat) if kept else chat, entry=entry)
    assert pairs(route, outcome) == [("call", sent, ONE), ("result", sent, "paid")]


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize(("kept", "sent"), [(False, None), (True, "")], ids=["new", "stored"])
def test_two_ids_of_one_turn_that_are_null_keep_their_order(
    kept: bool, sent: str | None, route: str, entry: str
) -> None:
    held = [turn(call(None, ONE), call(None, TWO)), answers((None, "first"), (None, "second"))]
    chat = [ASK, *held, NEXT]
    assert pairs(route, send(route, read_back(chat) if kept else chat, entry=entry)) == [
        ("call", sent, ONE),
        ("call", sent, TWO),
        ("result", sent, "first"),
        ("result", sent, "second"),
    ]


@pytest.mark.parametrize("named", [None, ""], ids=["null", "empty"])
@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize(("kept", "sent"), [(False, None), (True, "")], ids=["new", "stored"])
def test_a_yes_for_one_of_two_calls_whose_ids_are_null_adds_no_result(
    kept: bool, sent: str | None, route: str, entry: str, named: str | None
) -> None:
    asked = replace(
        turn(call(None, ONE), call(None, TWO)),
        tool_approval_requests=[{"approval_id": q, "tool_call_id": named} for q in ("q1", "q2")],
    )
    yes = ToolResultMessage([], [{"approval_id": "q1", "approved": True}])
    chat = [ASK, asked, yes, NEXT]
    outcome = send(route, read_back(chat) if kept else chat, entry=entry)
    assert pairs(route, outcome) == [("call", sent, ONE), ("call", sent, TWO)]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kept", [False, True], ids=["new", "stored"])
def test_anthropic_refuses_two_ids_of_one_turn_that_are_null(kept: bool, entry: str) -> None:
    held = [turn(call(None, ONE), call(None, TWO)), answers((None, "first"), (None, "second"))]
    chat = [ASK, *held, NEXT]
    outcome = send("anthropic", read_back(chat) if kept else chat, entry=entry)
    assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)


REFUSED: dict[str, tuple[list[Message], str]] = {
    "unreadable arguments and no result": (
        [turn(call("a", "{bad"))],
        "malformed_tool_call_arguments",
    ),
    "unreadable arguments and a result before": (
        [answers(("a", "early")), turn(call("a", "{bad"))],
        "malformed_tool_call_arguments",
    ),
    "a list with a hole and no result": (
        [turn(call("a", {"0": "x", "2": "y"}))],
        "malformed_tool_call_arguments",
    ),
    "an id that is a number": (
        [turn(call(1, ONE)), answers((1, "paid"))],
        "invalid_tool_call_id",
    ),
    "an id with half a character": (
        [turn(call("a\ud83d", ONE)), answers(("a\ud83d", "paid"))],
        "invalid_tool_call_id",
    ),
}


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize(("held", "code"), REFUSED.values(), ids=REFUSED)
def test_what_cannot_be_sent_is_refused(
    held: list[Message], code: str, route: str, entry: str
) -> None:
    outcome = send(route, [ASK, *held, NEXT], entry=entry)
    assert (outcome.refused, outcome.requests) == (code, 0)


# ---------------------------------------------------------------------------
# A new reply under an id the conversation holds
# ---------------------------------------------------------------------------

ID = "call00001"


def beside(what: str, route: str, form: str) -> list[Message]:
    first = first_call(route, form)
    result = result_of(first)
    own = ToolResultMessage([replace(result.tool_results[0], args={"q": "a"})])
    return {
        "an open call": [turn(first)],
        "two calls under it, one result": [turn(first, first), result],
        "an answered call": [turn(first), result],
        "two calls under it, two results": [turn(first, first), own, own],
        "two calls under it, two results without arguments": [turn(first, first), result, result],
        "a call with two results": [turn(first), result, result],
        "only a result": [result],
    }[what]


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", ["chat", "mistral"])
@pytest.mark.parametrize(
    "what",
    [
        "an open call",
        "two calls under it, one result",
        "two calls under it, two results without arguments",
    ],
)
def test_a_reply_under_the_id_of_an_open_call_is_not_handed_over(
    what: str, route: str, form: str
) -> None:
    seen = converse(route, form, [ASK, *beside(what, route, form), MORE], "", ID)
    assert seen == Seen(refused=["reply duplicate_tool_call_id"]), seen


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", ["chat", "mistral"])
@pytest.mark.parametrize(
    "what",
    [
        "an answered call",
        "two calls under it, two results",
        "a call with two results",
        "only a result",
    ],
)
def test_a_reply_under_any_other_id_it_holds_is_handed_over_and_sent_back(
    what: str, route: str, form: str
) -> None:
    seen = converse(route, form, [ASK, *beside(what, route, form), MORE], "", ID)
    assert (seen.refused, seen.ran) == ([], ["second"]), seen
    assert seen.sent is not None
    assert seen.sent[-2:] == [("second", ID), ("second done", ID)]
