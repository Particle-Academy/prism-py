"""A call id a server uses again in a later step goes out unchanged, each use with its own result.

This holds when every earlier use had its one result before the id came again.
Two calls of one turn under one id, two results for one use, and a result that
could be meant for either use are refused on Anthropic and OpenAI Responses.
Chat Completions and Mistral are sent the conversation as it is stored.

Assertions read only the refusal and the calls and results of the body sent.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, Outcome, _config, _Recorder, send, wire_messages

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ToolCallEvent
from prism.value_objects.messages import Message, message_from_dict

CASES = [(route, entry) for route in ROUTES for entry in ENTRIES]
#: These pair a result with its call by id alone, and are sent what is stored.
BY_ID_ALONE = ("chat_completions", "mistral")
ASK, MORE, NEXT = UserMessage("q"), UserMessage("m"), UserMessage("e")


def step(call_id: str, n: int, result_id: str | None = None, **stored: Any) -> list[Message]:
    return [
        AssistantMessage("", [ToolCall(call_id, "pay", {"n": n}, result_id)], stored),
        ToolResultMessage([ToolResult(call_id, "pay", {"n": n}, f"paid {n}", result_id)]),
    ]


def read_back(messages: list[Message]) -> list[Message]:
    """The messages as an app keeps them: written as JSON and read again."""
    return [message_from_dict(json.loads(json.dumps(message.to_dict()))) for message in messages]


def pairs(route: str, outcome: Outcome) -> list[tuple[str, Any, Any]]:
    """Every call and result of the body in order: which, its id, its arguments or text."""
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    found: list[tuple[str, Any, Any]] = []
    for item in wire_messages(route, outcome.body):
        if item.get("type") == "function_call":
            found.append(("call", item["call_id"], json.loads(item["arguments"])))
        elif item.get("type") == "function_call_output":
            found.append(("result", item["call_id"], item["output"]))
        elif item.get("role") == "tool":
            found.append(("result", item["tool_call_id"], str(item["content"])))
        for call in item.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            found.append(("call", call["id"], json.loads(arguments)))
        content = item.get("content")
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_use":
                found.append(("call", block["id"], block["input"]))
            elif block.get("type") == "tool_result":
                found.append(("result", block["tool_use_id"], block["content"]))
    return found


def as_stored(chat: list[Message]) -> list[tuple[str, Any, Any]]:
    """Every call and result of the conversation in order, as ``pairs`` reads a body."""
    found: list[tuple[str, Any, Any]] = []
    for message in chat:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                given = {} if call.has_malformed_arguments() else call.arguments
                found.append(("call", call.id, given))
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                found.append(("result", result.tool_call_id, result.result))
    return found


def refused_or_as_stored(route: str, entry: str, chat: list[Message], code: str) -> None:
    """Refused with ``code``, or sent as stored where the format pairs by id alone."""
    outcome = send(route, chat, entry=entry)
    if route in BY_ID_ALONE:
        assert pairs(route, outcome) == as_stored(chat)
    else:
        assert (outcome.refused, outcome.requests) == (code, 0)


def use(call_id: str, n: int) -> list[tuple[str, Any, Any]]:
    return [("call", call_id, {"n": n}), ("result", call_id, f"paid {n}")]


# ---------------------------------------------------------------------------
# Sent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("kept", [False, True], ids=["new", "stored"])
@pytest.mark.parametrize("second", [1, 2], ids=["equal-arguments", "other-arguments"])
@pytest.mark.parametrize("between", [[], [MORE]], ids=["at-once", "after-a-message"])
def test_two_uses_go_out_each_with_its_result(
    between: list[Message], second: int, kept: bool, route: str, entry: str
) -> None:
    chat = [ASK, *step("call_0", 1), *between, *step("call_0", second), NEXT]
    outcome = send(route, read_back(chat) if kept else chat, entry=entry)
    assert pairs(route, outcome) == [*use("call_0", 1), *use("call_0", second)]


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_so_do_three_beside_calls_with_other_ids(route: str, entry: str) -> None:
    both = [ToolCall("call_0", "pay", {"n": 2}), ToolCall("call_1", "pay", {"n": 3})]
    results = [ToolResult(call.id, "pay", {}, f"paid {call.arguments}") for call in both]
    chat = [
        *(ASK, *step("call_0", 1)),
        *(AssistantMessage("", both), ToolResultMessage(results[::-1])),
        *(*step("call_1", 4), *step("call_0", 5), NEXT),
    ]
    assert pairs(route, send(route, chat, entry=entry)) == [
        *use("call_0", 1),
        *(("call", call.id, call.arguments) for call in both),
        *(("result", call.id, f"paid {call.arguments}") for call in both[::-1]),
        *use("call_1", 4),
        *use("call_0", 5),
    ]


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_the_last_use_may_wait_for_its_result(route: str, entry: str) -> None:
    chat = [ASK, *step("call_0", 1), step("call_0", 2)[0]]
    assert pairs(route, send(route, chat, entry=entry)) == [
        *use("call_0", 1),
        ("call", "call_0", {"n": 2}),
    ]


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_after_a_message_is_for_the_use_before_it(route: str, entry: str) -> None:
    call, answer = step("call_0", 1)
    once = send(route, [ASK, call, MORE, answer, NEXT], entry=entry)
    again = send(route, [ASK, call, MORE, answer, *step("call_0", 2), NEXT], entry=entry)
    assert pairs(route, once) == use("call_0", 1)
    assert pairs(route, again) == [*use("call_0", 1), *use("call_0", 2)]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("named", [True, False], ids=["result-id", "no-result-id"])
def test_responses_an_item_id_used_again_goes_out_beside_its_own_call_id(
    named: bool, entry: str
) -> None:
    chat: list[Message] = [ASK, *step("fc_1", 1, "call_1"), MORE, *step("fc_1", 2, "call_2"), NEXT]
    if not named:
        for message in chat:
            if isinstance(message, ToolResultMessage):
                message.tool_results[0].tool_call_result_id = None
    outcome = send("openai", read_back(chat), entry=entry)
    assert pairs("openai", outcome) == [*use("call_1", 1), *use("call_2", 2)]
    assert outcome.body is not None
    items = [item for item in outcome.body["input"] if item.get("type") == "function_call"]
    assert [item["id"] for item in items] == ["fc_1", "fc_1"]


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_items_kept_as_the_provider_sent_them_go_out_as_they_are(entry: str) -> None:
    def kept(n: int) -> list[dict[str, Any]]:
        return [
            {"type": "reasoning", "id": f"rs_{n}", "encrypted_content": f"x{n}", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_0",
                "name": "pay",
                "arguments": f'{{"n":{n}}}',
            },
        ]

    turns = [step("fc_1", n, "call_0", output_items=kept(n)) for n in (1, 2)]
    outcome = send("openai", read_back([ASK, *turns[0], *turns[1], NEXT]), entry=entry)
    assert pairs("openai", outcome) == [*use("call_0", 1), *use("call_0", 2)]
    assert outcome.body is not None
    items = [item for item in outcome.body["input"] if item.get("type") != "function_call_output"]
    assert items[1:-1] == [*kept(1), *kept(2)]


class Stream:
    """Answers with one Responses call, its ids as given."""

    def __init__(self, item_id: str, call_id: str) -> None:
        self.item = {
            **{"type": "function_call", "id": item_id, "call_id": call_id},
            **{"name": "pay", "arguments": '{"n":2}', "status": "completed"},
        }

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        events = [
            {"type": "response.output_item.done", "output_index": 0, "item": self.item},
            {"type": "response.completed", "response": {"id": "r", "status": "completed"}},
        ]
        chunks = iter([f"data: {json.dumps(event)}\n\n" for event in events])
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_streamed_reply_that_uses_an_item_id_again_is_sent_back(entry: str) -> None:
    earlier: list[Message] = [ASK, *step("fc_1", 1, "call_1"), MORE]
    settings = {"api_key": "k", "stream_transport": Stream("fc_1", "call_2")}
    asked = Prism.text().using("openai", "m", settings).with_messages(earlier)
    [call] = [event.tool_call for event in asked.as_stream() if isinstance(event, ToolCallEvent)]
    answer = ToolResult(call.id, "pay", {}, "paid 2", call.result_id)
    chat = [*earlier, AssistantMessage("", [call]), ToolResultMessage([answer]), NEXT]
    outcome = send("openai", read_back(chat), entry=entry)
    assert outcome.body is not None, outcome.refused
    assert [item for item in outcome.body["input"] if item.get("type")] == [
        {
            **{"type": "function_call", "id": "fc_1", "call_id": "call_1"},
            **{"name": "pay", "arguments": '{"n":1}'},
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "paid 1"},
        {"type": "function_call", "call_id": "call_2", "name": "pay", "arguments": '{"n":2}'},
        {"type": "function_call_output", "call_id": "call_2", "output": "paid 2"},
    ]


# ---------------------------------------------------------------------------
# Refused, or sent as stored where the format pairs by id alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_two_calls_of_a_later_turn_under_one_id_are_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    calls = [ToolCall("call_0", "pay", {"n": 2}), ToolCall("call_0", "pay", {"n": 3})]
    answer = ToolResultMessage([ToolResult("call_0", "pay", {}, "paid")])
    chat = [ASK, *step("call_0", 1), AssistantMessage("", calls), answer]
    refused_or_as_stored(route, entry, chat, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
@pytest.mark.parametrize("which", [0, 1], ids=["first-use", "second-use"])
def test_two_results_for_one_use_are_refused_or_sent_as_stored(
    which: int, route: str, entry: str
) -> None:
    steps = [step("call_0", 1), step("call_0", 2)]
    steps[which].append(ToolResultMessage([ToolResult("call_0", "pay", {}, "again")]))
    chat = [ASK, *steps[0], *steps[1], NEXT]
    refused_or_as_stored(route, entry, chat, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_after_the_step_that_used_the_id_again_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    late = ToolResultMessage([ToolResult("call_0", "pay", {}, "late")])
    chat = [ASK, *step("call_0", 1), *step("call_0", 2), MORE, late, NEXT]
    refused_or_as_stored(route, entry, chat, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_a_result_that_fits_two_open_uses_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    chat = [ASK, step("call_0", 1)[0], MORE, *step("call_0", 2), NEXT]
    refused_or_as_stored(route, entry, chat, "duplicate_tool_call_id")


@pytest.mark.parametrize(("route", "entry"), CASES)
def test_the_refusal_of_a_second_use_shows_no_other_id(route: str, entry: str) -> None:
    unreadable = AssistantMessage("", [ToolCall("call_0", "pay", "{broken")])
    chat = [ASK, *step("call_0", 1), unreadable, NEXT]
    outcome = send(route, chat, entry=entry)
    assert (outcome.refused, outcome.requests) == ("malformed_tool_call_arguments", 0)
    provider = "openai" if route == "chat_completions" else route
    asked = Prism.text().using(provider, "m", _config(route, _Recorder())).with_messages(chat)
    with pytest.raises(PrismError) as caught:
        asked.as_text()
    error: BaseException | None = caught.value
    while error is not None:
        assert "#" not in f"{error!r} {error} {vars(error)}"
        error = error.__cause__ or error.__context__


# ---------------------------------------------------------------------------
# What the app holds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_the_messages_given_are_not_changed(route: str) -> None:
    kept = [
        {"type": "function_call", "id": "fc_1", "call_id": "call_0", "name": "pay"},
        {"type": "tool_use", "id": "call_0", "name": "pay", "input": {"n": 2}},
    ]
    kept[0]["arguments"] = '{"n":2}'
    stored = {"output_items": kept[:1], "content_blocks": kept[1:]}
    chat = [ASK, *step("call_0", 1), *step("call_0", 2, **stored), NEXT]
    before = deepcopy(chat)
    turn = chat[3]
    assert isinstance(turn, AssistantMessage)
    content = turn.additional_content
    assert send(route, chat).refused is None
    assert chat == before
    assert turn.additional_content is content
    assert content["output_items"][0] is kept[0] and content["content_blocks"][0] is kept[1]
