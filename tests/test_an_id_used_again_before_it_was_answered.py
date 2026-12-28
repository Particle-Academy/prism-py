"""An id comes again though its first call was never answered: Chat Completions and Mistral.

A stored conversation is sent as it is stored. A reply that repeats the id of a
call without a result is refused before its call is handed over.

Assertions read only the refusal, what was handed over, and the body sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send
from tests.test_an_id_used_again_in_a_later_step import ASK, MORE, NEXT, as_stored, pairs, step
from tests.two_replies import Seen, converse, first_call, result_of

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

CASES = [(route, entry) for route in ("chat_completions", "mistral") for entry in ENTRIES]
FIRST = AssistantMessage("", [ToolCall("call_0", "pay", {"n": 1})])


def answer(args: dict[str, Any], name: str = "pay") -> ToolResultMessage:
    return ToolResultMessage([ToolResult("call_0", name, args, "paid")])


def again(args: dict[str, Any], *others: ToolCall) -> AssistantMessage:
    return AssistantMessage("", [ToolCall("call_0", "pay", args), *others])


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("between", [[], [MORE]], ids=["at-once", "after-a-message"])
@pytest.mark.parametrize(
    ("later", "of_result"),
    [({"n": 2, "m": "b"}, {"m": "b", "n": 2}), ({"n": 1}, {"n": 1})],
    ids=["other-arguments", "equal-arguments"],
)
def test_the_later_calls_own_result_goes_out(
    later: dict[str, Any],
    of_result: dict[str, Any],
    between: list[Message],
    route: str,
    entry: str,
) -> None:
    chat = [ASK, FIRST, *between, again(later), answer(of_result), NEXT]
    assert pairs(route, send(route, chat, entry=entry)) == [
        ("call", "call_0", {"n": 1}),
        ("call", "call_0", later),
        ("result", "call_0", "paid"),
    ]


OTHER = ToolCall("call_1", "pay", {"n": 9})
TWO, OWN = again({"n": 2}), answer({"n": 2})
OTHERS: dict[str, list[Message]] = {
    "the first call's arguments": [FIRST, TWO, answer({"n": 1})],
    "no arguments": [FIRST, TWO, answer({})],
    "true for one": [FIRST, again({"n": 1}), answer({"n": True})],
    "another tool": [FIRST, TWO, answer({"n": 2}, "refund")],
    "not directly after": [FIRST, TWO, MORE, OWN],
    "two results": [FIRST, TWO, OWN, OWN],
    "a second result later": [FIRST, TWO, OWN, MORE, answer({"n": 1})],
    "no result": [FIRST, TWO],
    "twice in the later turn": [FIRST, again({"n": 2}, ToolCall("call_0", "pay", {"n": 3})), OWN],
    "another call waits beside it": [FIRST, again({"n": 2}, OTHER), OWN],
    "another call waits at the end": [FIRST, TWO, OWN, AssistantMessage("", [OTHER])],
    "the id waits once more": [FIRST, TWO, OWN, again({"n": 3})],
}


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("held", OTHERS.values(), ids=OTHERS)
def test_any_other_such_conversation_goes_out_as_it_is_stored(
    held: list[Message], route: str, entry: str
) -> None:
    chat = [ASK, *held, NEXT]
    assert pairs(route, send(route, chat, entry=entry)) == as_stored(chat)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_the_other_formats_refuse_it(route: str, entry: str) -> None:
    outcome = send(route, [ASK, FIRST, MORE, *step("call_0", 2), NEXT], entry=entry)
    assert (outcome.refused, outcome.requests) == ("duplicate_tool_call_id", 0)


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", ["anthropic", "responses", "chat", "mistral"])
@pytest.mark.parametrize("then", ["nothing", "an-answered-call"])
def test_a_reply_repeating_a_call_without_a_result_is_not_handed_over(
    then: str, route: str, form: str
) -> None:
    done = first_call(route, form, "call00003", "fc_00003")
    history: list[Message] = [
        UserMessage("p"),
        AssistantMessage("", [first_call(route, form)]),
        UserMessage("more"),
        *([AssistantMessage("", [done]), result_of(done)] if then != "nothing" else []),
    ]
    seen = converse(route, form, history, "fc_00002", "call00001")
    assert seen == Seen(refused=["reply duplicate_tool_call_id"]), seen
