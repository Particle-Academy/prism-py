"""A stored tool call whose arguments are not a JSON object goes with none once it has a result.

This holds on every format and entry. Empty arguments are no arguments and go
as an empty object; an object goes as given.

Assertions read only the arguments sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

ROUTES = ("anthropic", "openai", "chat_completions", "mistral")

NOT_OBJECTS = [
    pytest.param("{bad", id="unparseable"),
    pytest.param("[1]", id="a-list"),
    pytest.param("5", id="a-number"),
    pytest.param("1", id="one"),
    pytest.param("true", id="a-bool"),
    pytest.param('"s"', id="a-string"),
    pytest.param('"null"', id="null-in-quotes"),
    pytest.param([1], id="a-list-value"),
]


def _answered(route: str, arguments: Any) -> list[Message]:
    if route == "openai":
        call = ToolCall("fc_1", "lookup", arguments, "call_1")
        result = ToolResult("fc_1", "lookup", {}, "ok", "call_1")
    else:
        call_id = "toolu_1" if route == "anthropic" else "call_1"
        call = ToolCall(call_id, "lookup", arguments)
        result = ToolResult(call_id, "lookup", {}, "ok")
    return [
        UserMessage("q"),
        AssistantMessage("", [call]),
        ToolResultMessage([result]),
        UserMessage("e"),
    ]


def _arguments_sent(route: str, body: dict[str, Any]) -> list[Any]:
    if route == "anthropic":
        return [
            block["input"]
            for message in body["messages"]
            if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "tool_use"
        ]
    if route == "openai":
        items = [item for item in body["input"] if item.get("type") == "function_call"]
        return [json.loads(item["arguments"]) for item in items]
    return [
        json.loads(call["function"]["arguments"])
        for message in body["messages"]
        for call in message.get("tool_calls") or []
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("arguments", NOT_OBJECTS)
def test_an_answered_call_whose_arguments_are_not_an_object_goes_with_none(
    route: str, entry: str, arguments: Any
) -> None:
    outcome = send(route, _answered(route, arguments), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert _arguments_sent(route, outcome.body) == [{}]


OBJECTS = [
    pytest.param("", {}, id="empty-text"),
    pytest.param("0", {}, id="the-text-0"),
    pytest.param("null", {}, id="the-text-null"),
    pytest.param("[]", {}, id="empty-list-text"),
    pytest.param([], {}, id="empty-list"),
    pytest.param("{}", {}, id="empty-object-text"),
    pytest.param({}, {}, id="empty-object"),
    pytest.param('{"q":"a"}', {"q": "a"}, id="object-text"),
    pytest.param({"q": "a"}, {"q": "a"}, id="object"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("arguments", "sent"), OBJECTS)
def test_control_an_answered_call_with_no_or_object_arguments_is_sent_with_them(
    route: str, entry: str, arguments: Any, sent: dict[str, Any]
) -> None:
    outcome = send(route, _answered(route, arguments), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert _arguments_sent(route, outcome.body) == [sent]
