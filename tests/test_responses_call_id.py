"""A Responses request never carries a ``call_id`` of null.

A call is sent under its result id, else its own id; its result under the
call's. Where no id can be had, nothing is sent. Every assertion reads the
request SENT.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.http import UrllibTransport
from prism.value_objects import Message

OPENAI_OK: dict[str, Any] = {
    "id": "resp_1",
    "model": "m",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok"}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[HttpRequest]]:
    requests: list[HttpRequest] = []

    def send(self: UrllibTransport, request: HttpRequest) -> HttpResponse:
        requests.append(request)
        return HttpResponse(status=200, body=canonical.encode(OPENAI_OK).encode("utf-8"))

    monkeypatch.setattr(UrllibTransport, "send", send)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    yield requests


def _input(sent: list[HttpRequest], messages: list[Message]) -> list[dict[str, Any]]:
    Prism.text().using("openai", "gpt-test").with_messages(messages).as_text()
    assert len(sent) == 1
    body = sent[0].body
    assert body is not None
    items: list[dict[str, Any]] = json.loads(body.decode("utf-8"))["input"]
    return items


def _tool_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if item.get("type") in ("function_call", "function_call_output")]


def test_a_call_with_no_result_id_and_its_result_are_sent_under_the_call_id(
    sent: list[HttpRequest],
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_9", "weather", {"city": "Paris"})]),
        ToolResultMessage([ToolResult("call_9", "weather", {}, "Sunny")]),
    ]
    items = _tool_items(_input(sent, messages))

    assert [(item["type"], item["call_id"]) for item in items] == [
        ("function_call", "call_9"),
        ("function_call_output", "call_9"),
    ]
    assert items[0]["id"] == "call_9"


def test_a_call_with_a_result_id_keeps_it(sent: list[HttpRequest]) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "", tool_calls=[ToolCall("fc_9", "weather", {"city": "Paris"}, result_id="call_9")]
        ),
        ToolResultMessage([ToolResult("fc_9", "weather", {}, "Sunny")]),
    ]
    items = _tool_items(_input(sent, messages))

    assert [(item["type"], item["call_id"]) for item in items] == [
        ("function_call", "call_9"),
        ("function_call_output", "call_9"),
    ]


def test_a_result_naming_no_call_is_sent_under_its_own_id(sent: list[HttpRequest]) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        ToolResultMessage([ToolResult("call_held", "weather", {}, "Sunny")]),
    ]
    items = _tool_items(_input(sent, messages))

    assert items == [{"type": "function_call_output", "call_id": "call_held", "output": "Sunny"}]


def test_a_repeated_call_with_no_result_id_is_paired_under_its_wire_id(
    sent: list[HttpRequest],
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("c1", "weather", {"city": "Paris"})]),
        ToolResultMessage([ToolResult("c1", "weather", {}, "Sunny")]),
        AssistantMessage("", tool_calls=[ToolCall("c1", "weather", {"city": "Rome"})]),
        ToolResultMessage([ToolResult("c1", "weather", {}, "Rainy")]),
    ]
    items = _tool_items(_input(sent, messages))

    assert [(item.get("id"), item["call_id"]) for item in items] == [
        ("c1", "c1"),
        (None, "c1"),
        ("c1_1", "c1_1"),
        (None, "c1_1"),
    ]


@pytest.mark.parametrize(
    "messages",
    [
        [
            UserMessage("q"),
            AssistantMessage("", tool_calls=[ToolCall("", "weather", {"city": "Paris"})]),
        ],
        [UserMessage("q"), ToolResultMessage([ToolResult("", "weather", {}, "Sunny")])],
    ],
    ids=["call", "result"],
)
def test_no_id_to_send_is_refused_and_nothing_is_sent(
    sent: list[HttpRequest], messages: list[Message]
) -> None:
    with pytest.raises(PrismError) as raised:
        Prism.text().using("openai", "gpt-test").with_messages(messages).as_text()

    assert raised.value.code == "invalid_tool_call_id"
    assert sent == []
    assert "Paris" not in str(raised.value)
    assert "Sunny" not in str(raised.value)


@pytest.mark.parametrize("stored_call_id", [None, ""], ids=["null", "empty"])
def test_a_replayed_function_call_with_no_call_id_is_sent_under_its_id(
    sent: list[HttpRequest], stored_call_id: Any
) -> None:
    item = {
        "type": "function_call",
        "id": "fc_9",
        "call_id": stored_call_id,
        "name": "weather",
        "arguments": '{"city":"Paris"}',
    }
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("fc_9", "weather", {"city": "Paris"})],
            additional_content={"output_items": [item]},
        ),
        ToolResultMessage([ToolResult("fc_9", "weather", {}, "Sunny")]),
    ]
    items = _tool_items(_input(sent, messages))

    assert [(item["type"], item["call_id"]) for item in items] == [
        ("function_call", "fc_9"),
        ("function_call_output", "fc_9"),
    ]
    assert item["call_id"] == stored_call_id


def test_a_replayed_function_call_with_no_call_id_key_is_sent_with_one(
    sent: list[HttpRequest],
) -> None:
    item = {"type": "function_call", "id": "fc_9", "name": "weather", "arguments": "{}"}
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("fc_9", "weather", {})],
            additional_content={"output_items": [item]},
        ),
        ToolResultMessage([ToolResult("fc_9", "weather", {}, "Sunny")]),
    ]
    items = _tool_items(_input(sent, messages))

    assert items[0] == {
        "type": "function_call",
        "id": "fc_9",
        "name": "weather",
        "arguments": "{}",
        "call_id": "fc_9",
    }
    assert items[1]["call_id"] == "fc_9"
    assert "call_id" not in item
