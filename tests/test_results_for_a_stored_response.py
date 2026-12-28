"""The README's way to send only results with ``previous_response_id`` pairs each with its call.

The calls are received from OpenAI Responses, streamed and not, and only their
results are sent back. The server holds the calls, so each result must name its
call's call_id. Assertions read only the body sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import send

from prism import Prism, ToolCall, ToolResult, ToolResultMessage
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.streaming.events import ToolCallEvent

CALLS = [
    {
        "type": "function_call",
        "id": f"fc_{n}",
        "call_id": f"call_{n}",
        "name": "lookup",
        "arguments": f'{{"n":{n}}}',
    }
    for n in (1, 2)
]
RESPONSE = {
    "id": "resp_1",
    "model": "m",
    "status": "completed",
    "output": CALLS,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


class Server:
    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=json.dumps(RESPONSE).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        payloads = [
            *({"type": "response.output_item.done", "item": item} for item in CALLS),
            {"type": "response.completed", "response": RESPONSE},
        ]
        chunks = iter([f"data: {json.dumps(payload)}\n\n" for payload in payloads])
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


def received(entry: str) -> list[ToolCall]:
    settings = {"api_key": "k", "transport": Server(), "stream_transport": Server()}
    pending = Prism.text().using("openai", "m", settings).with_prompt("q")
    if entry == "stream":
        return [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    return [call for step in pending.as_text().steps for call in step.tool_calls]


def outputs(results: list[ToolResult]) -> list[tuple[Any, Any]]:
    options = {"previous_response_id": "resp_1"}
    outcome = send("openai", [ToolResultMessage(results)], provider_options=options)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    return [(item["call_id"], item["output"]) for item in outcome.body["input"]]


@pytest.mark.parametrize("entry", ["text", "stream"])
def test_a_result_sent_as_the_readme_says_goes_under_its_calls_call_id(entry: str) -> None:
    results = [
        ToolResult(
            call.id,
            call.name,
            {},
            f"answers {call.decoded_arguments()['n']}",
            tool_call_result_id=call.id if call.result_id is None else call.result_id,
        )
        for call in received(entry)
    ]
    assert outputs(results) == [("call_1", "answers 1"), ("call_2", "answers 2")]


def test_an_item_id_given_as_the_result_id_is_sent_as_given() -> None:
    call = received("text")[0]
    result = ToolResult(call.id, call.name, {}, "ok", tool_call_result_id=call.id)
    assert outputs([result]) == [("fc_1", "ok")]
