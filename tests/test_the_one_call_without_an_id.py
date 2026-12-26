"""A stored Anthropic conversation whose one call has no id goes out as it is.

Only where nothing else in the conversation is without an id, and the call's one
result stands directly after its turn. A result names its call by that id, so in
any other conversation it could be read under the wrong call.

Assertions read only the refusal and the calls and results of the body sent.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages
from tests.test_an_id_used_again_in_a_later_step import (
    ASK,
    MORE,
    NEXT,
    pairs,
    refused_or_as_stored,
    step,
    use,
)

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage
from prism.value_objects.messages import Message


def a_call(call_id: str = "", n: int = 1) -> ToolCall:
    return ToolCall(call_id, "pay", {"n": n})


def answer(call_id: str = "", text: str = "paid 1") -> ToolResult:
    return ToolResult(call_id, "pay", {}, text)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("later", [[], step("toolu_1", 2)], ids=["alone", "then-one-with-an-id"])
def test_it_goes_out_without_one_and_so_does_its_result(later: list[Message], entry: str) -> None:
    chat = [ASK, *step("", 1), *later, NEXT]
    before = deepcopy(chat)
    outcome = send("anthropic", chat, entry=entry)
    assert pairs("anthropic", outcome) == [*use("", 1), *(use("toolu_1", 2) if later else [])]
    assert chat == before


@pytest.mark.parametrize("entry", ENTRIES)
def test_beside_a_call_with_an_id_each_keeps_its_own_result(entry: str) -> None:
    turn = AssistantMessage("", [a_call("toolu_1", 2), a_call()])
    chat = [ASK, turn, ToolResultMessage([answer(), answer("toolu_1", "paid 2")]), NEXT]
    assert pairs("anthropic", send("anthropic", chat, entry=entry)) == [
        ("call", "toolu_1", {"n": 2}),
        ("call", "", {"n": 1}),
        ("result", "", "paid 1"),
        ("result", "toolu_1", "paid 2"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_beside_an_answered_call_with_an_invisible_id_both_go_out(entry: str) -> None:
    chat = [ASK, *step("", 1), *step("\u200b", 2), NEXT]
    outcome = send("anthropic", chat, entry=entry)
    assert pairs("anthropic", outcome) == [*use("", 1), *use("\u200b", 2)]


@pytest.mark.parametrize("entry", ENTRIES)
def test_what_the_provider_ran_beside_it_goes_out_as_stored(entry: str) -> None:
    ran = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"q": "a"}}
    found = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
    outcome = send("anthropic", [ASK, *step("", 1, content_blocks=[ran, found]), NEXT], entry=entry)
    assert pairs("anthropic", outcome) == use("", 1)
    assert outcome.body is not None
    assert wire_messages("anthropic", outcome.body)[1]["content"][:2] == [ran, found]


TURN = AssistantMessage("", [a_call()])
REFUSED = {
    "two such calls in one turn": [
        AssistantMessage("", [a_call(), a_call(n=2)]),
        ToolResultMessage([answer()]),
    ],
    "two such calls in one turn, a result each": [
        AssistantMessage("", [a_call(), a_call(n=2)]),
        ToolResultMessage([answer(), answer(text="paid 2")]),
    ],
    "two such calls in two turns": [*step("", 1), *step("", 2)],
    "a second such call that waits": [*step("", 1), MORE, AssistantMessage("", [a_call(n=2)])],
    "two results in one message": [TURN, ToolResultMessage([answer(), answer(text="again")])],
    "two results in two messages": [*step("", 1), ToolResultMessage([answer(text="again")])],
    "a result after a message": [TURN, MORE, ToolResultMessage([answer()])],
    "a result after a later turn": [TURN, *step("toolu_1", 2), ToolResultMessage([answer()])],
    "a result before the call": [ToolResultMessage([answer()]), TURN],
    "no result": [TURN],
    "no call": [ToolResultMessage([answer()])],
    "an invisible id beside it that waits": [
        *step("", 1),
        AssistantMessage("", [a_call("\u200b", 2)]),
    ],
    "an invisible id in the result": [TURN, ToolResultMessage([answer("\u200b")])],
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("held", REFUSED.values(), ids=REFUSED)
def test_any_other_conversation_holding_one_is_refused(held: list[Message], entry: str) -> None:
    outcome = send("anthropic", [ASK, *held, NEXT], entry=entry)
    assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ["openai", "chat_completions", "mistral"])
def test_openai_responses_refuses_it_and_the_others_are_sent_it(route: str, entry: str) -> None:
    chat = [ASK, *step("", 1), NEXT]
    refused_or_as_stored(route, entry, chat, "invalid_tool_call_id")
