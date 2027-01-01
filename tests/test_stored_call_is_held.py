"""A stored Anthropic tool_use is sent only when the message's own calls hold it.

An answer does not make it one: the app never got that call, so nothing says who
made it or approved it. Only the refusal code, the request count and the blocks
sent are read here.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message


def use(block_id: str, name: str, value: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": block_id, "name": name, "input": value}


def turn(
    calls: list[ToolCall], blocks: list[dict[str, Any]], *answered: tuple[str, str]
) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", calls, {"content_blocks": blocks}),
        ToolResultMessage([ToolResult(one, name, {}, "done") for one, name in answered]),
        UserMessage("next"),
    ]


CALL = ToolCall("toolu_1", "lookup", {"q": "a"})
X = ("toolu_x", "lookup")
ROWS = [
    pytest.param(turn([], [use("toolu_x", "lookup", {"q": "a"})], X), id="answered"),
    pytest.param(turn([], [use("toolu_x", "lookup", {})], X), id="empty-input"),
    pytest.param(turn([], [use("toolu_x", "lookup", [])], X), id="empty-list-input"),
    pytest.param(
        turn([], [use("toolu_x", "lookup", {})], ("toolu_x", "other")), id="result-names-another"
    ),
    pytest.param(
        turn(
            [CALL],
            [use("toolu_1", "lookup", {"q": "a"}), use("toolu_x", "other", {})],
            ("toolu_1", "lookup"),
            ("toolu_x", "other"),
        ),
        id="beside-a-held-call",
    ),
    pytest.param(
        turn([], [{"type": "fallback"}, use("toolu_x", "lookup", {"q": "a"})], X),
        id="after-a-model-switch",
    ),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("messages", ROWS)
def test_a_stored_call_the_message_does_not_hold_is_refused_though_answered(
    entry: str, messages: list[Message]
) -> None:
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_stored_call_the_message_holds_is_sent_as_stored(entry: str) -> None:
    stored = use("toolu_1", "lookup", {"q": "a"})
    outcome = send("anthropic", turn([CALL], [stored], ("toolu_1", "lookup")), entry=entry)
    assert outcome.refused is None and outcome.body is not None
    assert outcome.body["messages"][1] == {"role": "assistant", "content": [stored]}


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_refused_conversation_is_sent_once_the_message_holds_its_call(entry: str) -> None:
    """The way the changelog gives for old stored conversations."""
    rebuilt = turn(
        [ToolCall("toolu_x", "lookup", {"q": "a"})], [use("toolu_x", "lookup", {"q": "a"})], X
    )
    outcome = send("anthropic", rebuilt, entry=entry)
    assert outcome.refused is None and outcome.body is not None
