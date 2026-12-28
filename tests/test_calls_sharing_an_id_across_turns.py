"""Two OpenAI Responses calls under one call_id: sent in two answered turns, refused in one.

In two turns, each call with its own result, both go out as stored, whichever
comes first. In one turn they are refused as a repeated id. Assertions read only
the refusal code, how many requests went out, and the calls and results sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send
from tests.test_an_id_used_again_in_a_later_step import pairs

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

REFUSED = ("duplicate_tool_call_id", 0)

#: Received with no call_id, so it is sent under its item id.
ITEM_ID_CALL = ("shared", None)
FIRST = ("fc_1", "shared")
SECOND = ("fc_2", "shared")

PAIRS = [
    pytest.param(ITEM_ID_CALL, FIRST, id="item-id-call-first"),
    pytest.param(FIRST, ITEM_ID_CALL, id="item-id-call-second"),
    pytest.param(FIRST, SECOND, id="usual-calls"),
    pytest.param(SECOND, FIRST, id="usual-calls-reversed"),
]


def call(ids: tuple[str, str | None], n: int) -> ToolCall:
    return ToolCall(ids[0], "lookup", {"n": n}, ids[1])


def result(ids: tuple[str, str | None], n: int) -> ToolResult:
    return ToolResult(ids[0], "lookup", {"n": n}, f"r{n}", ids[1])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("one", "two"), PAIRS)
def test_two_answered_turns_whose_calls_share_a_call_id_are_sent(
    one: tuple[str, str | None], two: tuple[str, str | None], entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [call(one, 1)]),
        ToolResultMessage([result(one, 1)]),
        UserMessage("m"),
        AssistantMessage("", [call(two, 2)]),
        ToolResultMessage([result(two, 2)]),
        UserMessage("e"),
    ]
    assert pairs("openai", send("openai", messages, entry=entry)) == [
        ("call", "shared", {"n": 1}),
        ("result", "shared", "r1"),
        ("call", "shared", {"n": 2}),
        ("result", "shared", "r2"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_one_answered_turn_whose_calls_share_a_call_id_is_refused(entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [call(FIRST, 1), call(SECOND, 2)]),
        ToolResultMessage([result(FIRST, 1), result(SECOND, 2)]),
        UserMessage("e"),
    ]
    outcome = send("openai", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == REFUSED


def stored_turn(n: int) -> list[Message]:
    """A streamed call stored with its item, and a result naming the item's id."""
    item: dict[str, Any] = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": f"call_{n}",
        "name": "lookup",
        "arguments": f'{{"n":{n}}}',
    }
    return [
        AssistantMessage("", [call((f"call_{n}", None), n)], {"output_items": [item]}),
        ToolResultMessage([result(("fc_1", f"call_{n}"), n)]),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_stored_calls_sharing_an_item_id_are_refused_when_no_result_names_a_call(
    entry: str,
) -> None:
    messages = [UserMessage("q"), *stored_turn(1), UserMessage("m"), *stored_turn(2)]
    outcome = send("openai", [*messages, UserMessage("e")], entry=entry)
    assert (outcome.refused, outcome.requests) == REFUSED
