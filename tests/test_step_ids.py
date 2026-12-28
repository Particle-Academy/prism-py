"""Within one step no call id repeats, on Anthropic and OpenAI Responses.

A step is the assistant turns up to the next tool result, and the results
after them. No result could say which of two calls of a step it answers, and
no call which of two results answers it, so a repeat is refused with
``duplicate_tool_call_id`` before anything is sent. On OpenAI Responses no
call_id and no provider item id repeats among a step's calls, its stored
function_calls or its outputs, and two stored function_calls under one call_id
are refused as one id before any stored content is matched to a call. Chat
Completions and Mistral are sent the conversation as it is stored.

Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, Outcome, send
from tests.test_an_id_used_again_in_a_later_step import pairs, refused_or_as_stored

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

CHAT_SHAPED = ("anthropic", "chat_completions", "mistral")
CASES = [(route, entry) for route in CHAT_SHAPED for entry in ENTRIES]


def user(text: str = "q") -> UserMessage:
    return UserMessage(text)


def duplicate(outcome: Outcome) -> bool:
    return outcome.refused == "duplicate_tool_call_id" and outcome.requests == 0


def two_calls_one_id(results: list[ToolResult]) -> list[Message]:
    return [
        user(),
        AssistantMessage(
            "", [ToolCall("c1", "lookup", {"q": "a"}), ToolCall("c1", "search", {"q": "b"})]
        ),
        ToolResultMessage(results),
        user("e"),
    ]


# ---------------------------------------------------------------------------
# Anthropic, Chat Completions and Mistral
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_two_calls_of_one_step_sharing_an_id_both_answered_are_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = two_calls_one_id(
        [ToolResult("c1", "lookup", {}, "r1"), ToolResult("c1", "search", {}, "r2")]
    )
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_two_calls_of_one_step_sharing_an_id_one_answered_are_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = two_calls_one_id([ToolResult("c1", "lookup", {}, "r1")])
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_one_call_answered_by_two_results_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})]),
        ToolResultMessage(
            [ToolResult("c1", "lookup", {}, "r1"), ToolResult("c1", "lookup", {}, "r2")]
        ),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_one_call_answered_in_two_messages_around_a_user_message_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})]),
        ToolResultMessage([ToolResult("c1", "lookup", {}, "r1")]),
        user("n"),
        ToolResultMessage([ToolResult("c1", "lookup", {}, "r2")]),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_assistant_turns_with_no_tool_result_between_are_one_step(route: str, entry: str) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})]),
        AssistantMessage("", [ToolCall("c1", "search", {"q": "b"})]),
        ToolResultMessage(
            [ToolResult("c1", "lookup", {}, "r1"), ToolResult("c1", "search", {}, "r2")]
        ),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_assistant_turns_with_only_a_user_message_between_are_one_step(
    route: str, entry: str
) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})]),
        user("n"),
        AssistantMessage("", [ToolCall("c1", "search", {"q": "b"})]),
        ToolResultMessage([ToolResult("c1", "search", {}, "r2")]),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_control_one_id_in_turns_separated_by_their_results(route: str, entry: str) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("call_0", "lookup", {"q": "a"})]),
        ToolResultMessage([ToolResult("call_0", "lookup", {}, "r1")]),
        AssistantMessage("", [ToolCall("call_0", "search", {"q": "b"})]),
        ToolResultMessage([ToolResult("call_0", "search", {}, "r2")]),
        AssistantMessage(
            "",
            [ToolCall("call_0", "lookup", {"q": "c"}), ToolCall("call_1", "search", {"q": "d"})],
        ),
        ToolResultMessage(
            [ToolResult("call_1", "search", {}, "r4"), ToolResult("call_0", "lookup", {}, "r3")]
        ),
        user("e"),
    ]
    outcome = send(route, messages, entry=entry)
    assert pairs(route, outcome) == [
        ("call", "call_0", {"q": "a"}),
        ("result", "call_0", "r1"),
        ("call", "call_0", {"q": "b"}),
        ("result", "call_0", "r2"),
        ("call", "call_0", {"q": "c"}),
        ("call", "call_1", {"q": "d"}),
        ("result", "call_1", "r4"),
        ("result", "call_0", "r3"),
    ]


# ---------------------------------------------------------------------------
# OpenAI Responses
# ---------------------------------------------------------------------------


def fc(item_id: str, call_id: str, args: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": item_id,
        "call_id": call_id,
        "name": "lookup",
        "arguments": args,
    }


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_two_calls_of_one_step_sharing_a_call_id_are_refused(entry: str) -> None:
    calls = [
        ToolCall("fc_1", "lookup", {"q": "a"}, "call_1"),
        ToolCall("fc_2", "search", {}, "call_1"),
    ]
    messages = [
        user(),
        AssistantMessage("", calls),
        ToolResultMessage([ToolResult("fc_1", "lookup", {}, "r", "call_1")]),
        user("e"),
    ]
    assert duplicate(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_call_whose_call_id_is_another_calls_id_is_refused(entry: str) -> None:
    calls = [ToolCall("call_1", "lookup", {"q": "a"}), ToolCall("fc_2", "search", {}, "call_1")]
    messages = [
        user(),
        AssistantMessage("", calls),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, "r")]),
        user("e"),
    ]
    assert duplicate(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_two_calls_of_one_step_sharing_an_item_id_are_refused(entry: str) -> None:
    calls = [
        ToolCall("fc_1", "lookup", {"q": "a"}, "call_1"),
        ToolCall("fc_1", "search", {}, "call_2"),
    ]
    messages = [
        user(),
        AssistantMessage("", calls),
        ToolResultMessage(
            [
                ToolResult("fc_1", "lookup", {}, "r1", "call_1"),
                ToolResult("fc_1", "search", {}, "r2", "call_2"),
            ]
        ),
        user("e"),
    ]
    assert duplicate(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_two_outputs_under_one_call_id_are_refused(entry: str) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")]),
        ToolResultMessage(
            [
                ToolResult("fc_1", "lookup", {}, "r1", "call_1"),
                ToolResult("fc_1", "lookup", {}, "r2", "call_1"),
            ]
        ),
        user("e"),
    ]
    assert duplicate(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "calls",
    [
        [
            ToolCall("fc_1", "lookup", {"q": "a"}, "call_1"),
            ToolCall("fc_2", "lookup", {"q": "a"}, "call_2"),
        ],
        [
            ToolCall("fc_1", "lookup", {"q": "a"}, "call_1"),
            ToolCall("fc_2", "lookup", {"q": "b"}, "call_1"),
        ],
        [ToolCall("call_1", "lookup", {"q": "a"}, "call_1")],
        [],
    ],
    ids=["own-call-ids", "sharing-it-too", "naming-no-item", "no-calls"],
)
def test_responses_two_stored_function_calls_of_one_step_under_one_call_id_are_refused(
    entry: str, calls: list[ToolCall]
) -> None:
    stored = {
        "output_items": [fc("fc_1", "call_1", '{"q":"a"}'), fc("fc_2", "call_1", '{"q":"a"}')]
    }
    messages: list[Message] = [user(), AssistantMessage("", calls, stored)]
    if calls:
        messages.append(
            ToolResultMessage(
                [ToolResult(call.id, call.name, {}, "ok", call.result_id) for call in calls]
            )
        )
    messages.append(user("e"))
    assert duplicate(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_repeated_stored_call_id_is_refused_before_the_stored_content_checks(
    entry: str,
) -> None:
    # A later stored item a key check refuses does not decide the code.
    stored = {
        "output_items": [
            fc("fc_1", "call_1", "{}"),
            fc("fc_2", "call_1", "{}"),
            {"type": "message", "role": "assistant", "content": [], "ID": "x"},
        ]
    }
    messages = [user(), AssistantMessage("", [], stored), user("e")]
    assert duplicate(send("openai", messages, entry=entry))
