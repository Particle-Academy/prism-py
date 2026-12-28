"""The text a tool returned reaches the provider character for character.

Nothing is trimmed, decoded or written anew, also where the text is JSON itself.
Assertions read the body sent.
"""

from __future__ import annotations

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send, wire_messages

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage

TEXTS = {
    "json": '{"b": 1.0,  "a": [ ], "c": 1e2}\n',
    "a number": "1.0",
    "zero": "0",
    "null": "null",
    "space around it": " \t a \r\n",
    "an escape": r'a/b \u00e9 "quoted"',
    "signs": "\u00e9 e\u0301 \u2028 \u200b \U0001f600",
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", TEXTS)
def test_a_tools_text_is_sent_as_the_tool_wrote_it(name: str, route: str, entry: str) -> None:
    call = ToolCall("call00001", "read", {"path": "a"})
    result = ToolResult(call.id, call.name, {"path": "a"}, TEXTS[name])
    turns = [UserMessage("q"), AssistantMessage("", [call]), ToolResultMessage([result])]
    outcome = send(route, turns, entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused

    sent = []
    for item in wire_messages(route, outcome.body):
        if item.get("type") == "function_call_output":
            sent.append(item["output"])
        elif item.get("role") == "tool":
            sent.append(item["content"])
        elif isinstance(item.get("content"), list):
            sent += [b["content"] for b in item["content"] if b.get("type") == "tool_result"]
    assert sent == [TEXTS[name]]
