"""An id made only of spaces or other invisible characters goes out as it was stored.

A result that names it answers its call, as with any other id. On Anthropic and
OpenAI Responses a conversation holding several calls with an empty or invisible
id is refused while one of them has no result: a result could be read under the
wrong one. Chat Completions and Mistral are sent what is stored.

Assertions read only the refusal and the calls and results of the body sent.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send
from tests.test_an_id_used_again_in_a_later_step import (
    ASK,
    CASES,
    MORE,
    NEXT,
    pairs,
    read_back,
    step,
    use,
)

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage
from prism.value_objects.messages import Message

SPACE, ZERO_WIDTH = " ", "\u200b"
CHECKED = [(route, entry) for route in ("anthropic", "openai") for entry in ENTRIES]


def call(call_id: str, n: int) -> ToolCall:
    return ToolCall(call_id, "pay", {"n": n})


def results(*given: tuple[str, str]) -> ToolResultMessage:
    return ToolResultMessage([ToolResult(call_id, "pay", {}, text) for call_id, text in given])


SENT: dict[str, tuple[list[Message], list[tuple[str, Any, Any]]]] = {
    "one call and its result": (step(SPACE, 1), use(SPACE, 1)),
    "a call that waits": ([AssistantMessage("", [call(SPACE, 1)])], [("call", SPACE, {"n": 1})]),
    "beside a call with another id": (
        [
            AssistantMessage("", [call("a", 1), call(SPACE, 2)]),
            results((SPACE, "two"), ("a", "one")),
        ],
        [
            ("call", "a", {"n": 1}),
            ("call", SPACE, {"n": 2}),
            ("result", SPACE, "two"),
            ("result", "a", "one"),
        ],
    ),
    "used again after its result": (
        [*step(SPACE, 1), MORE, *step(SPACE, 2)],
        [*use(SPACE, 1), *use(SPACE, 2)],
    ),
    "two such ids, each with its result": (
        [
            AssistantMessage("", [call(SPACE, 1), call(ZERO_WIDTH, 2)]),
            results((ZERO_WIDTH, "two"), (SPACE, "one")),
        ],
        [
            ("call", SPACE, {"n": 1}),
            ("call", ZERO_WIDTH, {"n": 2}),
            ("result", ZERO_WIDTH, "two"),
            ("result", SPACE, "one"),
        ],
    ),
}


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("kept", [False, True], ids=["new", "stored"])
@pytest.mark.parametrize(("held", "sent"), SENT.values(), ids=SENT)
def test_it_goes_out_as_it_is_stored(
    held: list[Message], sent: list[tuple[str, Any, Any]], kept: bool, route: str, entry: str
) -> None:
    chat = [ASK, *held, NEXT]
    before = deepcopy(chat)
    assert pairs(route, send(route, read_back(chat) if kept else chat, entry=entry)) == sent
    assert chat == before


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_responses_call_id_made_of_it_goes_out_beside_the_item_id(entry: str) -> None:
    outcome = send("openai", [ASK, *step("fc_1", 1, SPACE), NEXT], entry=entry)
    assert pairs("openai", outcome) == use(SPACE, 1)
    assert outcome.body is not None
    assert [i["id"] for i in outcome.body["input"] if i.get("type") == "function_call"] == ["fc_1"]


STORED: dict[str, dict[str, Any]] = {
    "anthropic": {
        "content_blocks": [{"type": "tool_use", "id": SPACE, "name": "pay", "input": {"n": 1}}]
    },
    "openai": {
        "output_items": [
            {"type": "function_call", "call_id": SPACE, "name": "pay", "arguments": '{"n":1}'}
        ]
    },
}


@pytest.mark.parametrize(("route", "entry"), CHECKED)
def test_so_does_the_providers_own_copy_of_the_call(route: str, entry: str) -> None:
    chat = [ASK, *step(SPACE, 1, **STORED[route]), NEXT]
    before = deepcopy(chat)
    assert pairs(route, send(route, chat, entry=entry)) == use(SPACE, 1)
    assert chat == before


REFUSED: dict[str, tuple[list[Message], str]] = {
    "two such ids, one waits": (
        [
            AssistantMessage("", [call(SPACE, 1), call(ZERO_WIDTH, 2)]),
            results((SPACE, "paid")),
        ],
        "invalid_tool_call_id",
    ),
    "an earlier one waits": (
        [AssistantMessage("", [call(SPACE, 1)]), MORE, *step(ZERO_WIDTH, 2)],
        "invalid_tool_call_id",
    ),
    "one with no id at all waits": (
        [AssistantMessage("", [call("", 1), call(SPACE, 2)]), results((SPACE, "paid"))],
        "invalid_tool_call_id",
    ),
    "used again, and the second use waits": (
        [*step(SPACE, 1), AssistantMessage("", [call(SPACE, 2)])],
        "invalid_tool_call_id",
    ),
    "two calls of one turn under it": (
        [
            AssistantMessage("", [call(SPACE, 1), call(SPACE, 2)]),
            results((SPACE, "one"), (SPACE, "two")),
        ],
        "duplicate_tool_call_id",
    ),
    "one id in two turns, the first use waits": (
        [AssistantMessage("", [call(SPACE, 1)]), MORE, *step(SPACE, 2)],
        "duplicate_tool_call_id",
    ),
    "one id twice in a turn, one result": (
        [AssistantMessage("", [call(SPACE, 1), call(SPACE, 2)]), results((SPACE, "paid"))],
        "duplicate_tool_call_id",
    ),
    "a result that names no call": (
        [AssistantMessage("", [call("a", 1)]), results(("a", "one"), (SPACE, "stray"))],
        "invalid_tool_call_id",
    ),
}


@pytest.mark.parametrize(("route", "entry"), CHECKED)
@pytest.mark.parametrize(("held", "code"), REFUSED.values(), ids=REFUSED)
def test_what_could_be_read_under_the_wrong_call_is_refused(
    held: list[Message], code: str, route: str, entry: str
) -> None:
    outcome = send(route, [ASK, *held, NEXT], entry=entry)
    assert (outcome.refused, outcome.requests) == (code, 0)


@pytest.mark.parametrize("route", ROUTES)
def test_it_is_compared_as_it_is(route: str) -> None:
    chat = [ASK, AssistantMessage("", [call(SPACE, 1)]), results((SPACE * 2, "paid")), NEXT]
    outcome = send(route, chat)
    if route in ("anthropic", "openai"):
        assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)
    else:
        assert pairs(route, outcome) == [("call", SPACE, {"n": 1}), ("result", SPACE * 2, "paid")]
