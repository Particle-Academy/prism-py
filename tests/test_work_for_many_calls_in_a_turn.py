"""The work for one turn grows with the number of its calls, not with its square.

Counted, like the work of a longer conversation, as the lines of the package
that run: a turn with twice the calls may run at most two and a half times the
lines. The calls are sent back with their results, or arrive in a stream.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.replay_wire import ROUTES, send
from tests.reply_fakes import Server, chat_chunk, fragment
from tests.test_request_build_work import lines_run, lines_to_send

from prism import AssistantMessage, Prism, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.streaming.events import ToolCallEvent

GIVEN = '{"q":1}'
UNREADABLE = "Tool call arguments for tool lookup are not valid JSON"


def turn(calls: list[ToolCall], answer: str = "ok", stored: dict[str, Any] | None = None) -> Any:
    results = [ToolResult(c.id, c.name, {}, answer, c.result_id) for c in calls]
    held = AssistantMessage("", calls, stored or {})
    return [UserMessage("q"), held, ToolResultMessage(results), UserMessage("e")]


def calls_of(route: str, size: int, arguments: str = GIVEN, empty_id: bool = False) -> Any:
    return [
        ToolCall(
            "" if empty_id else f"id_{n:05}",
            "lookup",
            arguments,
            f"call_{n:05}" if route == "openai" else None,
        )
        for n in range(size)
    ]


def ordinary(route: str, size: int) -> Any:
    return turn(calls_of(route, size))


def unreadable(route: str, size: int) -> Any:
    return turn(calls_of(route, size, "{bad"), UNREADABLE)


def without_ids(route: str, size: int) -> Any:
    return turn(calls_of(route, size, empty_id=True))


def stored_content(route: str, calls: list[ToolCall]) -> dict[str, Any]:
    if route == "openai":
        items = [
            {"type": "function_call", "id": c.id, "call_id": c.result_id, "name": c.name}
            for c in calls
        ]
        return {"output_items": [{**item, "arguments": GIVEN} for item in items]}
    return {
        "content_blocks": [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": json.loads(GIVEN)}
            for c in calls
        ]
    }


def stored_in_another_order(route: str, size: int) -> Any:
    calls = calls_of(route, size)
    return turn(calls, stored=stored_content(route, calls[::-1]))


def only_stored(route: str, size: int) -> Any:
    """The turn's calls are in its stored content alone, and answered."""
    calls = calls_of(route, size)
    messages = turn(calls, stored=stored_content(route, calls))
    messages[1].tool_calls = []
    return messages


def after_a_change_of_model(route: str, size: int) -> Any:
    calls = calls_of(route, size)
    blocks = stored_content(route, calls)["content_blocks"]
    return turn(calls, stored={"content_blocks": [{"type": "fallback"}, *blocks]})


def stored_under_other_item_ids(route: str, size: int) -> Any:
    """Each call is known by its call_id alone, and its stored item has an id of its own."""
    stored = stored_content(route, calls_of(route, size))
    calls = [ToolCall(i["call_id"], "lookup", GIVEN, i["call_id"]) for i in stored["output_items"]]
    return turn(calls, stored=stored)


def assert_grows_with(lines: Callable[[int], int], size: int) -> None:
    lines(1)  # What runs only once is not counted.
    small, large = lines(size), lines(2 * size)
    assert small > size
    assert large / small < 2.5


@pytest.mark.parametrize("route", ROUTES)
def test_calls_with_ordinary_results(route: str) -> None:
    assert_grows_with(lambda size: lines_to_send(route, ordinary(route, size)), 400)


@pytest.mark.parametrize("route", ROUTES)
def test_calls_whose_arguments_cannot_be_read(route: str) -> None:
    assert_grows_with(lambda size: lines_to_send(route, unreadable(route, size)), 200)


def test_responses_calls_without_an_item_id() -> None:
    assert_grows_with(lambda size: lines_to_send("openai", without_ids("openai", size)), 200)


@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_calls_stored_in_another_order(route: str) -> None:
    assert_grows_with(lambda size: lines_to_send(route, stored_in_another_order(route, size)), 200)


def lines_to_refuse(route: str, messages: list[Any]) -> int:
    def work() -> None:
        outcome = send(route, messages)
        assert (outcome.refused, outcome.requests) == ("unreplayable_stored_content", 0)

    return lines_run(work)


def test_calls_only_the_stored_content_holds_up_to_their_refusal() -> None:
    assert_grows_with(
        lambda size: lines_to_refuse("anthropic", only_stored("anthropic", size)), 200
    )


def test_calls_stored_after_a_change_of_model() -> None:
    assert_grows_with(
        lambda size: lines_to_send("anthropic", after_a_change_of_model("anthropic", size)), 200
    )


def test_responses_calls_stored_under_other_item_ids() -> None:
    assert_grows_with(
        lambda size: lines_to_send("openai", stored_under_other_item_ids("openai", size)), 200
    )


def lines_to_receive(size: int, indexed: bool) -> int:
    """A Chat Completions reply with one call a chunk, marked by an index or by its id alone."""
    pieces = [
        fragment(n if indexed else None, f"call_{n:05}", "lookup", GIVEN) for n in range(size)
    ]
    chunks = [chat_chunk([piece]) for piece in pieces]
    chunks += [chat_chunk(finish="tool_calls"), "data: [DONE]\n\n"]
    config = {
        "api_key": "k",
        "stream_transport": Server(chunks),
        "api_format": "chat_completions",
        "url": "https://llm.example.test/v1",
    }

    def work() -> None:
        stream = Prism.text().using("openai", "m", config).with_prompt("q").as_stream()
        assert sum(isinstance(event, ToolCallEvent) for event in stream) == size

    return lines_run(work)


@pytest.mark.parametrize("indexed", [True, False], ids=["by-index", "by-id"])
def test_calls_that_arrive_in_a_stream(indexed: bool) -> None:
    assert_grows_with(lambda size: lines_to_receive(size, indexed), 200)
