"""On OpenAI Responses a stored call is the turn's call whatever order its arguments' keys are in.

A store may write the keys of an object back in another order, and the order
carries no meaning. So a stored call holds the turn's call when the two have the
same arguments, the keys of every object compared in any order. Lists keep
their order, and a value, a type or a key that differs is a different call. The
stored copy is the one sent.

Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

ROUTE = "openai"
# The code a stored call that is not the turn's call is refused with.
NOT_THE_CALL = "unreplayable_stored_content"


def text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def stored_call(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "lookup",
        "arguments": text(arguments),
    }


def turn(stored: dict[str, Any], given: dict[str, Any]) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage(
            "", [ToolCall("fc_1", "lookup", given, "call_1")], {"output_items": [stored]}
        ),
        ToolResultMessage([ToolResult("fc_1", "lookup", {}, "ok", "call_1")]),
        UserMessage("e"),
    ]


def sent_arguments(body: dict[str, Any]) -> list[str]:
    """The arguments text of every function_call sent."""
    return [i["arguments"] for i in body["input"] if i.get("type") == "function_call"]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("stored", "given"),
    [
        pytest.param({"b": 1, "a": 2}, {"a": 2, "b": 1}, id="top-level"),
        pytest.param(
            {"n": None, "o": {"y": 1, "x": 2}}, {"n": None, "o": {"x": 2, "y": 1}}, id="nested"
        ),
        pytest.param({"l": [3, {"q": 1, "p": 2}]}, {"l": [3, {"p": 2, "q": 1}]}, id="in-a-list"),
    ],
)
def test_a_stored_call_with_its_keys_in_another_order_is_the_turns_call_and_is_sent_once(
    stored: dict[str, Any], given: dict[str, Any], entry: str
) -> None:
    outcome = send(ROUTE, turn(stored_call(stored), given), entry=entry)

    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert sent_arguments(outcome.body) == [text(stored)]


@pytest.mark.parametrize(
    ("stored", "given"),
    [
        pytest.param({"l": [2, 1]}, {"l": [1, 2]}, id="a-list-in-another-order"),
        pytest.param({"b": 2, "a": 2}, {"a": 2, "b": 1}, id="a-different-value"),
        pytest.param({"b": 1, "a": 2, "c": 0}, {"a": 2, "b": 1}, id="a-key-more"),
        pytest.param({"a": True}, {"a": 1}, id="true-against-1"),
        pytest.param({"a": False}, {"a": 0}, id="false-against-0"),
        pytest.param({"a": "1"}, {"a": 1}, id="text-against-a-number"),
        pytest.param({"a": 2, "b": None}, {"a": 2}, id="null-against-a-missing-key"),
        pytest.param(
            {"o": {"l": [2, 1]}}, {"o": {"l": [1, 2]}}, id="a-nested-list-in-another-order"
        ),
    ],
)
def test_a_stored_call_whose_arguments_differ_is_not_the_turns_call_and_is_refused(
    stored: dict[str, Any], given: dict[str, Any]
) -> None:
    outcome = send(ROUTE, turn(stored_call(stored), given))

    assert outcome.body is None
    assert (outcome.refused, outcome.requests) == (NOT_THE_CALL, 0)


def test_the_stored_item_is_sent_byte_for_byte_with_its_own_key_order() -> None:
    stored = {
        "arguments": '{"b":1, "a":{"d":1,"c":2}}',
        "name": "lookup",
        "call_id": "call_1",
        "id": "fc_1",
        "type": "function_call",
    }
    outcome = send(ROUTE, turn(stored, {"a": {"c": 2, "d": 1}, "b": 1}))

    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert text(stored) in outcome.raw


@pytest.mark.parametrize(
    ("stored", "given"), [("10.0", 10), ("10", 10.0)], ids=["10.0-10", "10-10.0"]
)
def test_a_whole_number_is_the_same_value_with_or_without_a_fraction(
    stored: str, given: float
) -> None:
    item = {**stored_call({}), "arguments": f'{{"n":{stored}}}'}
    outcome = send(ROUTE, turn(item, {"n": given}))

    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert sent_arguments(outcome.body) == [item["arguments"]]
