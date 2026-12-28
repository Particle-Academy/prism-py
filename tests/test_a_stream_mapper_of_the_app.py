"""An app's own subclass of a stream mapper can leave a tool call out.

The subclass stands in the place of the mapper the provider builds, and the
stream is read through the public API. Assertions read only the events.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from tests.reply_fakes import events, streamed

from prism.providers.anthropic.stream_events import AnthropicStreamMapper
from prism.providers.mistral.stream_events import MistralStreamMapper
from prism.providers.openai.chat_stream import ChatCompletionsStreamMapper
from prism.streaming.events import StreamEvent, ToolCallEvent

ONE, TWO = "call00001", "call00002"
FULL = '{"q":1}'
PLACES = {
    "anthropic": ("prism.providers.anthropic.provider.AnthropicStreamMapper", "tool_use"),
    "chat_completions": (
        "prism.providers.openai.provider.ChatCompletionsStreamMapper",
        "tool_calls",
    ),
    "mistral": ("prism.providers.mistral.provider.MistralStreamMapper", "tool_calls"),
}


def without_two(delta: dict[str, Any]) -> dict[str, Any]:
    pieces = delta.get("tool_calls") or []
    return {**delta, "tool_calls": [piece for piece in pieces if piece.get("id") != TWO]}


class MistralWithoutTwo(MistralStreamMapper):
    def _accumulate_tool_calls(self, delta: dict[str, Any]) -> None:
        super()._accumulate_tool_calls(without_two(delta))


class ChatWithoutTwo(ChatCompletionsStreamMapper):
    def _accumulate_tool_calls(self, delta: dict[str, Any]) -> None:
        super()._accumulate_tool_calls(without_two(delta))


class AnthropicWithoutTwo(AnthropicStreamMapper):
    def _block_stop(self, payload: dict[str, Any]) -> StreamEvent | None:
        event = super()._block_stop(payload)
        return None if isinstance(event, ToolCallEvent) and _id(event) == TWO else event


class AnthropicWithOtherArguments(AnthropicStreamMapper):
    def _block_stop(self, payload: dict[str, Any]) -> StreamEvent | None:
        event = super()._block_stop(payload)
        if isinstance(event, ToolCallEvent) and event.tool_call and _id(event) == TWO:
            return replace(event, tool_call=replace(event.tool_call, arguments='{"q":2}'))
        return event


class AnthropicMapWithoutTwo(AnthropicStreamMapper):
    def map(self, payload: dict[str, Any]) -> StreamEvent | None:
        event = super().map(payload)
        return None if isinstance(event, ToolCallEvent) and _id(event) == TWO else event


class MistralAsItIs(MistralStreamMapper):
    """Changes nothing."""


class ChatAsItIs(ChatCompletionsStreamMapper):
    """Changes nothing."""


class AnthropicAsItIs(AnthropicStreamMapper):
    """Changes nothing."""


def _id(event: ToolCallEvent) -> str:
    return event.tool_call.id if event.tool_call else ""


def read(route: str, mapper: type, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    place, finish = PLACES[route]
    monkeypatch.setattr(place, mapper)
    return events(route, streamed(route, [(ONE, FULL), (TWO, FULL)], finish))


@pytest.mark.parametrize(
    ("route", "mapper"),
    [
        ("anthropic", AnthropicWithoutTwo),
        ("chat_completions", ChatWithoutTwo),
        ("mistral", MistralWithoutTwo),
    ],
)
def test_a_call_it_leaves_out_is_not_handed_over(
    route: str, mapper: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert read(route, mapper, monkeypatch) == [("call", ONE, {"q": 1}), ("end", "tool-calls")]


def test_arguments_it_gives_a_call_are_the_ones_handed_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert read("anthropic", AnthropicWithOtherArguments, monkeypatch) == [
        ("call", ONE, {"q": 1}),
        ("call", TWO, {"q": 2}),
        ("end", "tool-calls"),
    ]


@pytest.mark.parametrize(
    ("route", "mapper"),
    [
        ("anthropic", AnthropicAsItIs),
        ("chat_completions", ChatAsItIs),
        ("mistral", MistralAsItIs),
    ],
)
def test_control_one_that_changes_nothing_gives_every_call(
    route: str, mapper: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert read(route, mapper, monkeypatch) == [
        ("call", ONE, {"q": 1}),
        ("call", TWO, {"q": 1}),
        ("end", "tool-calls"),
    ]


def test_an_anthropic_call_comes_at_the_end_and_not_from_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert read("anthropic", AnthropicMapWithoutTwo, monkeypatch) == [
        ("call", ONE, {"q": 1}),
        ("call", TWO, {"q": 1}),
        ("end", "tool-calls"),
    ]
