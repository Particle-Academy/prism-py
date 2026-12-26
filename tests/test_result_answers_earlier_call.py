"""A tool result answers only a call sent before it in the same request.

The key is the one each provider pairs by on the wire: the call_id on OpenAI
Responses, the call id everywhere else. A result that answers no call sent
before it is refused with ``unresolved_tool_result`` before anything is sent.
Chat Completions and Mistral are sent such a result as it is stored.
On OpenAI Responses a request continuing a stored response
(``previous_response_id``) may answer the calls that response holds.
Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, Outcome, send
from tests.test_an_id_used_again_in_a_later_step import refused_or_as_stored

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

CASES = [(route, entry) for route in ROUTES for entry in ENTRIES]


def user(text: str = "q") -> UserMessage:
    return UserMessage(text)


def rid(route: str, id_: str) -> str | None:
    return f"call_{id_}" if route == "openai" else None


def call(route: str, id_: str) -> ToolCall:
    return ToolCall(id_, "lookup", {"q": id_}, rid(route, id_))


def result(route: str, id_: str, content: str | None = None) -> ToolResult:
    return ToolResult(id_, "lookup", {"q": id_}, content or f"found {id_}", rid(route, id_))


def refused(outcome: Outcome, code: str = "unresolved_tool_result") -> bool:
    return outcome.refused == code and outcome.requests == 0


def go(
    route: str, entry: str, messages: list[Message], options: dict[str, Any] | None = None
) -> Outcome:
    return send(route, messages, entry=entry, provider_options=options)


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_ahead_of_the_call_it_would_answer_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = [
        user(),
        ToolResultMessage([result(route, "x")]),
        AssistantMessage("", [call(route, "x")]),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "unresolved_tool_result")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_answering_a_call_of_a_later_turn_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = [
        user(),
        AssistantMessage("", [call(route, "a")]),
        ToolResultMessage([result(route, "a"), result(route, "b", "early")]),
        user("n"),
        AssistantMessage("", [call(route, "b")]),
        ToolResultMessage([result(route, "b")]),
        user("e"),
    ]
    # On Anthropic the early result names no call before it, and the id has two results.
    if route == "anthropic":
        outcome = go(route, entry, messages)
        assert outcome.refused is not None and outcome.requests == 0
    else:
        refused_or_as_stored(route, entry, messages, "unresolved_tool_result")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_answering_no_call_of_the_request_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = [
        user(),
        AssistantMessage("", [call(route, "x")]),
        ToolResultMessage([result(route, "x"), result(route, "ghost")]),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "unresolved_tool_result")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_control_results_after_the_calls_they_answer_are_sent(route: str, entry: str) -> None:
    outcome = go(
        route,
        entry,
        [
            user(),
            AssistantMessage("", [call(route, "a"), call(route, "b")]),
            ToolResultMessage([result(route, "b"), result(route, "a")]),
            user("n"),
            AssistantMessage("", [call(route, "c")]),
            ToolResultMessage([result(route, "c")]),
            user("e"),
        ],
    )
    assert outcome.refused is None and outcome.body is not None


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_continuing_a_stored_response_may_answer_its_calls(entry: str) -> None:
    outcome = go(
        "openai",
        entry,
        [ToolResultMessage([result("openai", "held")])],
        {"previous_response_id": "resp_0"},
    )
    assert outcome.refused is None and outcome.body is not None
    assert outcome.body["input"] == [
        {"type": "function_call_output", "call_id": "call_held", "output": "found held"}
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_continuing_a_stored_response_still_refuses_a_result_ahead_of_its_call(
    entry: str,
) -> None:
    outcome = go(
        "openai",
        entry,
        [
            user(),
            ToolResultMessage([result("openai", "x")]),
            AssistantMessage("", [call("openai", "x")]),
            user("e"),
        ],
        {"previous_response_id": "resp_0"},
    )
    assert refused(outcome)


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_without_one_a_result_answering_no_call_is_refused(entry: str) -> None:
    outcome = go("openai", entry, [ToolResultMessage([result("openai", "held")])])
    assert refused(outcome)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("value", ["", " ", 0, False, {}, ["resp_0"], None])
def test_responses_only_a_previous_response_id_that_is_an_id_continues_a_stored_response(
    entry: str, value: Any
) -> None:
    outcome = go(
        "openai",
        entry,
        [ToolResultMessage([result("openai", "held")])],
        {"previous_response_id": value},
    )
    assert refused(outcome)


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_control_previous_response_id_resp_0_lets_it_through(entry: str) -> None:
    outcome = go(
        "openai",
        entry,
        [ToolResultMessage([result("openai", "held")])],
        {"previous_response_id": "resp_0"},
    )
    assert outcome.refused is None and outcome.body is not None
