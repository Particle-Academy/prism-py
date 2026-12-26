"""A call received from OpenAI Responses with an empty call_id could not be sent back.

Its reply is refused, streamed or not, before a call reaches the app. A request that
holds such a call from an earlier version, or only its result, is refused before
anything is sent. A call with no call_id at all is sent under its item id, and a call
with a call_id is stored and sent under that.

Every call here is stored as JSON and read back. Assertions read only the call the
app gets, its stored form, the items sent and the refusal.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, Outcome, send

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import ToolCallEvent
from prism.value_objects.messages import message_from_dict

ABSENT = object()
SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("a", "The answer"),), ("a",))
REFUSED = ("invalid_tool_call_id", 0)


def item(n: int, call_id: Any) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{n}",
        **({} if call_id is ABSENT else {"call_id": call_id}),
        "name": "lookup",
        "arguments": f'{{"n":{n}}}',
        "status": "completed",
    }


class Server:
    """Answers with a call under ``call_id`` and one under ``call_2``."""

    def __init__(self, call_id: Any) -> None:
        self.calls = [item(1, call_id), item(2, "call_2")]
        message = {
            "type": "message",
            "status": "completed",
            "content": [{"type": "output_text", "text": '{"a":"x"}'}],
        }
        self.reply = {
            "id": "resp_1",
            "model": "m",
            "status": "completed",
            "output": [*self.calls, message],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=json.dumps(self.reply).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        payloads = [
            *({"type": "response.output_item.done", "item": call} for call in self.calls),
            {"type": "response.completed", "response": self.reply},
        ]
        chunks = iter([f"data: {json.dumps(payload)}\n\n" for payload in payloads])
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


def received(entry: str, call_id: Any) -> list[ToolCall]:
    """The two calls an app gets."""
    server = Server(call_id)
    pending: Any = Prism.structured() if entry == "structured" else Prism.text()
    if entry == "structured":
        pending.with_schema(SCHEMA)
    pending.using("openai", "m", {"api_key": "k", "transport": server, "stream_transport": server})
    pending.with_prompt("q")
    if entry == "stream":
        calls = [
            e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent) and e.tool_call
        ]
    else:
        reply = pending.as_structured() if entry == "structured" else pending.as_text()
        calls = [call for step in reply.steps for call in step.tool_calls]
    assert len(calls) == 2
    return calls


def from_an_earlier_version(entry: str) -> list[ToolCall]:
    """The same two calls, the first with an empty call_id, as 0.12.1 handed them over."""
    second = ("call_2", None) if entry == "stream" else ("fc_2", "call_2")
    return [
        ToolCall("fc_1", "lookup", '{"n":1}', ""),
        ToolCall(second[0], "lookup", '{"n":2}', second[1]),
    ]


def stored(calls: list[ToolCall]) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(json.dumps(AssistantMessage("", calls).to_dict()))
    return record


def read_back(calls: list[ToolCall]) -> list[ToolCall]:
    message = message_from_dict(stored(calls))
    assert isinstance(message, AssistantMessage)
    return message.tool_calls


def send_back(calls: list[ToolCall], entry: str) -> Outcome:
    results = [
        ToolResult(call.id, call.name, {}, f"r{n}", call.result_id)
        for n, call in enumerate(calls, start=1)
    ]
    messages = [
        UserMessage("q"),
        AssistantMessage("", calls),
        ToolResultMessage(results),
        UserMessage("e"),
    ]
    return send("openai", messages, entry=entry)


def items(outcome: Outcome) -> list[Any]:
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    return [i for i in outcome.body["input"] if str(i.get("type")).startswith("function_call")]


def fc(call_id: str, n: int, **extra: Any) -> dict[str, Any]:
    return {
        **extra,
        "call_id": call_id,
        "type": "function_call",
        "name": "lookup",
        "arguments": f'{{"n":{n}}}',
    }


def out(call_id: str, output: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


# ---------------------------------------------------------------------------
# An empty call_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ["stream", "text", "structured"])
def test_the_reply_is_refused_and_the_app_gets_no_call(entry: str) -> None:
    with pytest.raises(PrismError) as refused:
        received(entry, "")
    assert refused.value.code == "invalid_tool_call_id"


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_streamed_call_sent_back_is_refused(entry: str) -> None:
    outcome = send_back(read_back(from_an_earlier_version("stream")), entry)
    assert (outcome.refused, outcome.requests) == REFUSED


@pytest.mark.parametrize("receiving", ["text", "structured"])
def test_a_call_of_a_whole_reply_sent_back_is_refused(receiving: str) -> None:
    outcome = send_back(read_back(from_an_earlier_version(receiving)), "text")
    assert (outcome.refused, outcome.requests) == REFUSED


@pytest.mark.parametrize("receiving", ["stream", "text"])
@pytest.mark.parametrize("entry", ["text", "stream"])
def test_its_result_sent_alone_as_the_readme_says_is_refused(entry: str, receiving: str) -> None:
    call = read_back(from_an_earlier_version(receiving))[0]
    result_id = call.id if call.result_id is None else call.result_id
    outcome = send(
        "openai",
        [ToolResultMessage([ToolResult(call.id, call.name, {}, "r", result_id)])],
        entry=entry,
        provider_options={"previous_response_id": "resp_1"},
    )
    assert (outcome.refused, outcome.requests) == REFUSED


@pytest.mark.parametrize("entry", ENTRIES)
def test_with_that_streamed_call_removed_the_other_is_sent(entry: str) -> None:
    calls = read_back(from_an_earlier_version("stream"))
    kept = [call for call in calls if call.result_id != ""]
    assert items(send_back(kept, entry)) == [fc("call_2", 2), out("call_2", "r1")]


# ---------------------------------------------------------------------------
# No call_id, or one that is not text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("call_id", [ABSENT, None], ids=["missing", "null"])
def test_a_streamed_call_with_no_call_id_goes_with_its_result_under_its_item_id(
    call_id: Any,
) -> None:
    assert items(send_back(read_back(received("stream", call_id)), "text")) == [
        fc("fc_1", 1),
        fc("call_2", 2),
        out("fc_1", "r1"),
        out("call_2", "r2"),
    ]


@pytest.mark.parametrize("call_id", [ABSENT, None], ids=["missing", "null"])
def test_a_call_of_a_whole_reply_with_no_call_id_goes_with_its_result_under_its_item_id(
    call_id: Any,
) -> None:
    assert items(send_back(read_back(received("text", call_id)), "text")) == [
        fc("fc_1", 1),
        fc("call_2", 2, id="fc_2"),
        out("fc_1", "r1"),
        out("call_2", "r2"),
    ]


def test_a_streamed_call_whose_call_id_is_a_number_goes_under_its_item_id() -> None:
    assert items(send_back(read_back(received("stream", 3)), "text")) == [
        fc("fc_1", 1),
        fc("call_2", 2),
        out("fc_1", "r1"),
        out("call_2", "r2"),
    ]


def test_a_whole_reply_with_a_call_whose_call_id_is_a_number_is_refused() -> None:
    with pytest.raises(PrismError) as refused:
        received("text", 3)
    assert refused.value.code == "invalid_tool_call_id"


# ---------------------------------------------------------------------------
# A usual call is stored and sent as before
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("receiving", ["stream", "text"])
def test_control_usual_calls_are_stored_and_sent_under_their_call_ids(
    receiving: str, entry: str
) -> None:
    calls = received(receiving, "call_1")
    streamed = receiving == "stream"
    assert stored(calls)["tool_calls"] == [
        {
            "id": f"call_{n}" if streamed else f"fc_{n}",
            "name": "lookup",
            "arguments": f'{{"n":{n}}}',
            "result_id": None if streamed else f"call_{n}",
            "reasoning_id": None,
            "reasoning_summary": None,
        }
        for n in (1, 2)
    ]
    item_ids = [{}, {}] if streamed else [{"id": "fc_1"}, {"id": "fc_2"}]
    assert items(send_back(read_back(calls), entry)) == [
        fc("call_1", 1, **item_ids[0]),
        fc("call_2", 2, **item_ids[1]),
        out("call_1", "r1"),
        out("call_2", "r2"),
    ]
