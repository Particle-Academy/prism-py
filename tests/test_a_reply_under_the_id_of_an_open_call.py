"""Chat Completions and Mistral: a new call under the id of an open call is not handed over.

An id is free once every call under it has a result of its own, one to one, among
the results that stand after that call. One call takes any result with its id. Of
several calls, each takes a result with its tool and arguments, so one with no
arguments is only for a call with none. Once an id is free, its calls so far are
finished.

Assertions read only what was refused, which tools ran, and the next request.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.two_replies import Seen, converse

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

ID = "call00001"
ASK, MORE = UserMessage("p"), UserMessage("more")
X, Y = {"q": "x"}, {"q": "y"}
NONE: dict[str, Any] = {}


def asks(*arguments: Any) -> AssistantMessage:
    return AssistantMessage("", [ToolCall(ID, "first", given) for given in arguments])


def answers(*arguments: Any, tool: str = "first") -> ToolResultMessage:
    return ToolResultMessage([ToolResult(ID, tool, given, "done") for given in arguments])


FREE: dict[str, list[Message]] = {
    "one call, a result with no arguments": [asks(X), answers({})],
    "one call, a result with other arguments": [asks(X), answers(Y)],
    "one call, two results": [asks(X), answers({}, {})],
    "two turns, each with its result": [asks(X), answers({}), asks(Y), answers({})],
    "two equal calls, two results": [asks(X, X), answers(X, X)],
    "two calls with no arguments, two results with none": [asks(NONE, NONE), answers(NONE, NONE)],
    "calls of two turns with no arguments, then two such results": [
        *(asks(NONE), MORE, asks(NONE), answers(NONE, NONE)),
    ],
    "a call that cannot be read beside another": [asks('{"q":', X), answers(X, NONE)],
    "a call with no arguments beside another": [asks(NONE, X), answers(X, NONE)],
    "each result late and with no arguments, one call after the other": [
        *(asks(X), MORE, answers(NONE), asks(Y), MORE, answers(NONE)),
    ],
    "two results with no arguments for one call, then an answered call": [
        *(asks(X), answers(NONE, NONE), asks(Y), answers(NONE)),
    ],
    "two different calls, their results the other way round": [asks(X, Y), answers(Y, X)],
    "the first open, the second answered, a late result that fits both": [
        *(asks(X), MORE, asks(X), answers(X)),
        *(MORE, AssistantMessage("Hm."), answers(X)),
    ],
    "the first open, the second answered, a late result that fits the first": [
        *(asks(X), MORE, asks(Y), answers(Y)),
        *(MORE, AssistantMessage("Hm."), answers(X)),
    ],
    "calls of two turns, then their two results": [asks(X), MORE, asks(Y), answers(X, Y)],
    "a third use after them": [asks(X), MORE, asks(Y), answers(X, Y), asks(X), answers({})],
    "keys in another order": [
        asks({"a": 1, "b": 2}, Y),
        answers({"b": 2, "a": 1}, Y),
    ],
    "only a result": [answers({})],
}
OPEN: dict[str, list[Message]] = {
    "a call without a result": [asks(X)],
    "an earlier turn's call, the later one has a result": [asks(X), MORE, asks(Y), answers(Y)],
    "the same, and a late result that fits only the later one": [
        *(asks(X), MORE, asks(Y), answers(Y)),
        *(MORE, AssistantMessage("Hm."), answers(Y)),
    ],
    "calls of two turns with arguments, then two results with none": [
        *(asks(X), MORE, asks(X), answers({}, {})),
    ],
    "two calls of one turn with arguments, two results with none": [asks(X, X), answers({}, {})],
    "two calls of one turn, one result": [asks(X, X), answers(X)],
    "two calls with no arguments, one result": [asks(NONE, NONE), answers(NONE)],
    "the first open, the second answered, a late result with no arguments": [
        *(asks(X), MORE, asks(Y), answers(Y)),
        *(MORE, AssistantMessage("Hm."), answers(NONE)),
    ],
    "the same, then a call with its result": [asks(X, X), answers(X), asks(Y), answers(Y)],
    "two different calls, two results that fit one": [asks(X, Y), answers(X, X)],
    "a result of another tool": [asks(X, Y), answers(X), answers(Y, tool="other")],
    "true is not 1": [asks({"q": True}, Y), answers({"q": 1}, Y)],
    "a result before its call": [asks(X), answers(X, Y), asks(X), MORE, asks(Y), answers(X)],
    "a call with two results, then an open one": [asks(X), answers(X, X), asks(X)],
}


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", ["chat", "mistral"])
@pytest.mark.parametrize("held", OPEN.values(), ids=OPEN)
def test_it_is_refused_before_a_tool_runs(held: list[Message], route: str, form: str) -> None:
    seen = converse(route, form, [ASK, *held, MORE], "", ID)
    assert seen == Seen(refused=["reply duplicate_tool_call_id"]), seen


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", ["chat", "mistral"])
@pytest.mark.parametrize("held", FREE.values(), ids=FREE)
def test_with_every_call_answered_it_is_handed_over(
    held: list[Message], route: str, form: str
) -> None:
    seen = converse(route, form, [ASK, *held, MORE], "", ID)
    assert (seen.refused, seen.ran) == ([], ["second"]), seen
    assert seen.sent is not None
    assert seen.sent[-2:] == [("second", ID), ("second done", ID)]
