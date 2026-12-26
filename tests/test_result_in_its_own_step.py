"""On Anthropic a tool result names a call of its own step.

Chat Completions and Mistral are sent the conversation as it is stored.

A step is the assistant turns up to the next tool result, and the results
after them up to the next assistant turn that calls a tool. A result naming a
call of an earlier step is refused with ``unresolved_tool_result``, sending
nothing. The same id called again in the later step, and answered there, is
sent unchanged.

A user turn may stand between a call and its result. On Anthropic the result
goes out directly after its call, with the user turn after it; on Chat
Completions and Mistral both go out where they stand.

Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages
from tests.test_an_id_used_again_in_a_later_step import pairs, refused_or_as_stored

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

CASES = [
    (route, entry) for route in ("anthropic", "chat_completions", "mistral") for entry in ENTRIES
]
CHAT_CASES = [case for case in CASES if case[0] != "anthropic"]


def call(call_id: str, query: str) -> AssistantMessage:
    return AssistantMessage("", [ToolCall(call_id, "lookup", {"q": query})])


def result(call_id: str, output: str) -> ToolResultMessage:
    return ToolResultMessage([ToolResult(call_id, "lookup", {}, output)])


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_naming_a_call_of_an_earlier_step_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        result("c1", "r1"),
        call("c2", "b"),
        result("c1", "r2"),
        UserMessage("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_answering_once_a_call_of_an_earlier_step_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "", [ToolCall("c1", "lookup", {"q": "a"}), ToolCall("c0", "lookup", {"q": "z"})]
        ),
        result("c0", "r0"),
        call("c2", "b"),
        result("c1", "r1"),
        UserMessage("e"),
    ]
    refused_or_as_stored(route, entry, messages, "unresolved_tool_result")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_naming_an_earlier_steps_call_beside_its_own_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        result("c1", "r1"),
        call("c2", "b"),
        ToolResultMessage(
            [ToolResult("c2", "lookup", {}, "r2"), ToolResult("c1", "lookup", {}, "r3")]
        ),
        UserMessage("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_control_the_same_id_called_and_answered_again_in_the_next_step_is_sent_unchanged(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        result("c1", "r1"),
        call("c1", "b"),
        result("c1", "r2"),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert pairs(route, outcome) == [
        ("call", "c1", {"q": "a"}),
        ("result", "c1", "r1"),
        ("call", "c1", {"q": "b"}),
        ("result", "c1", "r2"),
    ]
    assert outcome.body is not None
    if route == "anthropic":
        return
    sent = [m for m in wire_messages(route, outcome.body) if m["role"] != "system"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "assistant", "tool", "user"]
    assert [m["tool_calls"][0]["id"] for m in sent if m.get("tool_calls")] == ["c1", "c1"]
    assert [m["tool_call_id"] for m in sent if m["role"] == "tool"] == ["c1", "c1"]
    assert "r1" in str(sent[2]["content"]) and "r2" in str(sent[4]["content"])


@pytest.mark.parametrize(("route", "entry"), CHAT_CASES)
def test_control_a_result_after_a_user_turn_inside_its_step_is_sent(route: str, entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        UserMessage("wait"),
        call("c2", "b"),
        ToolResultMessage(
            [ToolResult("c1", "lookup", {}, "r1"), ToolResult("c2", "lookup", {}, "r2")]
        ),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert outcome.refused is None


# ---------------------------------------------------------------------------
# The order of refusals: an invalid id, then a repeated id, then a result that
# answers no call of its step, then stored content, and a call whose arguments
# could not be parsed last.
# ---------------------------------------------------------------------------

BAD = "{bad"


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_after_a_user_turn_answers_its_call(route: str, entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        UserMessage("u"),
        result("c1", "r1"),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert outcome.refused is None and outcome.body is not None
    if route == "anthropic":
        turns = wire_messages(route, outcome.body)
        blocks = [block for turn in turns for block in turn["content"]]
        assert [b.get("text") or b.get("tool_use_id") or b["id"] for b in blocks] == [
            "q",
            "c1",
            "c1",
            "u",
            "e",
        ]
        assert blocks[2]["type"] == "tool_result" and blocks[2]["content"] == "r1"
        after = turns[[turn["role"] for turn in turns].index("assistant") + 1]
        assert (after["role"], after["content"][0]) == ("user", blocks[2])
        return
    sent = [m for m in wire_messages(route, outcome.body) if m["role"] != "system"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user", "tool", "user"]
    assert sent[3]["tool_call_id"] == "c1"


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_after_a_text_only_assistant_turn_answers_its_steps_call(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        call("c1", "a"),
        AssistantMessage("t"),
        result("c1", "r1"),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert outcome.refused is None and outcome.body is not None
    assert '"c1"' in outcome.raw and "r1" in outcome.raw


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_an_earlier_steps_malformed_call_answered_again_is_refused_as_unresolved_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [ToolCall("c1", "lookup", BAD), ToolCall("c0", "lookup", {"q": "z"})]),
        result("c0", "r0"),
        call("c2", "b"),
        result("c1", "r1"),
        UserMessage("e"),
    ]
    refused_or_as_stored(route, entry, messages, "unresolved_tool_result")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_malformed_call_whose_only_result_comes_before_it_is_refused(
    route: str, entry: str
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        result("c1", "r1"),
        AssistantMessage("", [ToolCall("c1", "lookup", BAD)]),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    # Where the early result is sent as stored, the call is still without one.
    expected = "unresolved_tool_result" if route == "anthropic" else "malformed_tool_call_arguments"
    assert (outcome.refused, outcome.requests) == (expected, 0)


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_malformed_call_with_no_result_is_refused_as_malformed(route: str, entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [ToolCall("c1", "lookup", BAD)]),
        UserMessage("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("malformed_tool_call_arguments", 0)
