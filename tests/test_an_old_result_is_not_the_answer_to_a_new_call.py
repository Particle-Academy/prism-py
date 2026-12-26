"""A request that continues a stored OpenAI response can hold a result whose call only the
server has. A new call under the same id needs a result of its own: the old one
would be read as its answer.

Judged on the request sent, or on the refusal before one is.
"""

from __future__ import annotations

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

STORED = {"previous_response_id": "resp_0"}


def call(item: str = "fc_2", call_id: str = "call_1") -> AssistantMessage:
    return AssistantMessage("", [ToolCall(item, "look", {"q": "b"}, call_id)])


def result(said: str, item: str = "fc_2", call_id: str = "call_1") -> ToolResultMessage:
    return ToolResultMessage([ToolResult(item, "look", {}, said, call_id)])


OLD = result("old", "fc_1")
MORE = UserMessage("more")


def sent(entry: str, *messages: Message) -> list[tuple[str, str]] | str | None:
    """The calls and results sent, in order, each with its call_id. Or the refusal."""
    outcome = send("openai", list(messages), entry=entry, provider_options=STORED)
    if outcome.body is None:
        assert outcome.requests == 0
        return outcome.refused
    return [
        (item.get("output", item["type"]), item["call_id"])
        for item in wire_messages("openai", outcome.body)
        if "call_id" in item
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_new_call_without_a_result_of_its_own_is_not_sent(entry: str) -> None:
    assert sent(entry, OLD, call(), MORE) == "unresolved_tool_result"
    assert sent(entry, OLD, call()) == "unresolved_tool_result"


@pytest.mark.parametrize("entry", ENTRIES)
def test_with_a_result_of_its_own_both_are_sent(entry: str) -> None:
    pairs = [("old", "call_1"), ("function_call", "call_1"), ("new", "call_1")]
    assert sent(entry, OLD, call(), result("new"), MORE) == pairs


@pytest.mark.parametrize("entry", ENTRIES)
def test_nor_is_a_later_one_without_a_result(entry: str) -> None:
    chat = [OLD, call(), result("new"), call("fc_3"), MORE]
    assert sent(entry, *chat) == "unresolved_tool_result"


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_new_call_under_another_id_is_sent_as_before(entry: str) -> None:
    pairs = [("old", "call_1"), ("function_call", "call_2")]
    assert sent(entry, OLD, call(call_id="call_2"), MORE) == pairs
