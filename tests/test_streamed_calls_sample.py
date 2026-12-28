"""The shared sample of the ways a server can cut tool calls into a stream.

Each stream says which calls its server meant. It gives exactly those or fails,
unless it reads as something else: those are the named exceptions, and there a
person is still asked about exactly the input that runs. The sample is the same
file in every language of the ecosystem, checked here by its hash. Assertions
read only what an app gets, what its tools ran on, and the request sent.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from tests.reply_fakes import Server, chat_chunk
from tests.stream_fakes import ROUTES

from prism import Prism, PrismError, Tool, ToolCall, ToolResult
from prism.http import HttpRequest, HttpResponse
from prism.streaming.events import ErrorEvent, ToolCallEvent
from prism.value_objects.messages import AssistantMessage, ToolResultMessage, UserMessage

SAMPLE = Path(__file__).parent / "fixtures" / "streamed-calls-sample.json"
SHA256 = "86e65b25a9e54119c1965a366c493cca94c6341da32a2d43c2fffda4a8a71f82"
SHARED = json.loads(SAMPLE.read_bytes())
UNREADABLE = "Tool call arguments for tool {} are not valid JSON"

routes = pytest.mark.parametrize("route", ["chat_completions", "mistral"])


def test_the_sample_is_the_shared_file() -> None:
    assert hashlib.sha256(SAMPLE.read_bytes()).hexdigest() == SHA256


def received(route: str, chunks: Sequence[Any]) -> tuple[list[ToolCall], list[str]]:
    """The calls a stream gives, and the codes of its errors."""
    sent = []
    for pieces in chunks:
        fragments = []
        for piece in pieces:
            marks = {key: piece[key] for key in ("index", "id") if key in piece}
            function = {key: piece[key] for key in ("name", "arguments") if key in piece}
            fragments.append({**marks, "type": "function", "function": function})
        sent.append(chat_chunk(fragments))
    body = [*sent, chat_chunk(finish="tool_calls"), "data: [DONE]\n\n"]
    provider, model, extra = ROUTES[route]
    config = {"api_key": "k", "stream_transport": Server(body), **extra}
    calls: list[ToolCall] = []
    errors: list[str] = []
    try:
        for event in Prism.text().using(provider, model, config).with_prompt("p").as_stream():
            if isinstance(event, ToolCallEvent) and event.tool_call is not None:
                calls.append(event.tool_call)
            elif isinstance(event, ErrorEvent):
                errors.append(event.code)
    except PrismError as error:
        errors.append(str(error.code))
    return calls, errors


def outcome(chunks: Sequence[Any], calls: list[ToolCall], errors: list[str]) -> dict[str, Any]:
    """As the sample writes one: no argument text and ``{}`` are the same there."""
    sent = {piece.get("id") for pieces in chunks for piece in pieces}
    got = [
        {
            "id": call.id if call.id in sent else None,
            "name": call.name,
            "arguments": call.arguments or "{}",
        }
        for call in calls
    ]
    if errors:
        return {"error": " ".join(errors), **({"calls": got} if got else {})}
    return {"calls": got}


def as_read(expected: dict[str, Any]) -> dict[str, Any]:
    if "calls" not in expected:
        return expected
    return {"calls": [{**one, "arguments": one["arguments"] or "{}"} for one in expected["calls"]]}


@routes
def test_every_stream_gives_the_calls_that_were_meant_or_fails(route: str) -> None:
    other, not_meant, meant = [], [], 0
    for stream in SHARED["streams"]:
        calls, errors = received(route, stream["chunks"])
        got = outcome(stream["chunks"], calls, errors)
        if got != as_read(stream["expected"]):
            other.append((stream["chunks"], got, stream["expected"]))
        if stream["exceptions"] or (errors and not calls):
            continue
        meant += 1
        if errors or [(one.name, one.arguments) for one in calls] != [
            (one["name"], one["arguments"]) for one in stream["meant"]
        ]:
            not_meant.append((stream["chunks"], got, stream["meant"]))
    assert (other, not_meant) == ([], [])
    assert meant > 50


class Answers:
    """Answers one request and keeps its body."""

    def __init__(self) -> None:
        self.bodies: list[Any] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.bodies.append(json.loads(request.body or b"null"))
        message = {"role": "assistant", "content": "ok"}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        reply = {"id": "r2", "model": "m", "choices": [choice]}
        return HttpResponse(status=200, headers={}, body=json.dumps(reply).encode())


@routes
@pytest.mark.parametrize("row", SHARED["exception_rows"], ids=lambda row: str(row["name"]))
def test_a_person_is_shown_exactly_the_input_that_runs(route: str, row: dict[str, Any]) -> None:
    """The app here asks about every call, runs it on a yes and sends the turn back."""
    calls, errors = received(route, row["chunks"])
    assert outcome(row["chunks"], calls, errors) == as_read(row["expected"])
    shown: list[tuple[str, Any]] = []
    ran: list[tuple[str, Any]] = []
    results: list[ToolResult] = []

    def run(name: str, given: dict[str, Any]) -> str:
        ran.append((name, given))
        return "ok"

    for call in calls:
        try:
            given = call.decoded_arguments()
        except PrismError:
            results.append(ToolResult(call.id, call.name, {}, UNREADABLE.format(call.name)))
            continue
        shown.append((call.name, given))
        assert len(ran) == len(shown) - 1
        done = run(call.name, call.decoded_arguments())
        results.append(ToolResult(call.id, call.name, given, done))
    assert shown and ran == shown

    wire = Answers()
    provider, model, extra = ROUTES[route]
    pending = Prism.text().using(provider, model, {"api_key": "k", "transport": wire, **extra})
    pending.with_tools([Tool().as_(name).for_(name) for name in ("f", "g")])
    pending.with_messages(
        [UserMessage("p"), AssistantMessage("", calls), ToolResultMessage(results)]
    )
    pending.as_text()
    [body] = wire.bodies
    answered = {one.tool_call_id for one in results if one.result == "ok"}
    sent = [
        (one["function"]["name"], json.loads(one["function"]["arguments"] or "{}"))
        for message in body["messages"]
        for one in message.get("tool_calls") or []
        if one["id"] in answered
    ]
    assert sent == shown
