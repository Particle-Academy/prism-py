"""A thinking block of an Anthropic stream is not a tool call."""

from __future__ import annotations

import json

import pytest

from prism import Prism, ToolCall
from prism.http import HttpStreamResponse
from prism.streaming.events import ToolCallEvent

BLOCKS = [
    {"type": "thinking", "thinking": "", "signature": "c2ln"},
    {"type": "redacted_thinking", "data": "ZGF0YQ=="},
]
CALL = {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}}


class Replying:
    def __init__(self, blocks: list[dict[str, object]]) -> None:
        events: list[dict[str, object]] = []
        for at, block in enumerate(blocks):
            events.append({"type": "content_block_start", "index": at, "content_block": block})
            events.append({"type": "content_block_stop", "index": at})
        self._body = "".join(
            f"data: {json.dumps(e)}\n\n" for e in [*events, {"type": "message_stop"}]
        )

    def stream(self, request: object) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=iter([self._body]))


@pytest.mark.parametrize("thinking", BLOCKS, ids=lambda block: str(block["type"]))
@pytest.mark.parametrize("calls", [[], [CALL]], ids=["alone", "before a call"])
def test_a_thinking_block_does_not_arrive_as_a_tool_call(
    thinking: dict[str, object], calls: list[dict[str, object]]
) -> None:
    config = {"api_key": "k", "stream_transport": Replying([thinking, *calls, thinking])}
    events = Prism.text().using("anthropic", "m", config).with_prompt("Hi").as_stream()
    given = [e.tool_call for e in events if isinstance(e, ToolCallEvent)]
    assert given == [ToolCall("toolu_1", "weather", "")] * len(calls)
