"""One OpenAI Responses tool call, streamed, run by an app and sent back.

The core runs no tools, so the app is here. It has two tools: ``mail`` runs at
once, and ``pay`` first asks a person, who says yes. The app keeps what it
asked as JSON and reads it back before it runs the tool.

Nothing here knows which reply is right: it records what the core handed over,
what was asked, run and stored, and what the next request sent.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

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
from prism.streaming.events import ErrorEvent, StreamEndEvent, ToolCallEvent
from prism.value_objects.messages import message_from_dict

__all__ = ["MISSING", "SHAPES", "TOOLS", "Reply", "Seen", "converse", "stream_of"]

MISSING: Any = object()
ANN = '{"to":"Ann"}'
BOB = '{"to":"Bob"}'
PIECES = (ANN[:6], ANN[6:])
TOOLS = ("mail", "pay")

#: name: the pieces, the whole form in ``arguments.done``, and the whole form in
#: the finished item and in the item of the completed response.
SHAPES: dict[str, tuple[tuple[str, ...], Any, Any]] = {
    "pieces-then-missing": (PIECES, MISSING, MISSING),
    "pieces-then-null": (PIECES, None, None),
    "pieces-then-empty-text": (PIECES, "", ""),
    "pieces-then-same-bytes": (PIECES, ANN, ANN),
    "pieces-then-other-spacing": (PIECES, '{ "to": "Ann" }', '{ "to": "Ann" }'),
    "pieces-then-another-value": (PIECES, BOB, BOB),
    "pieces-then-empty-object": (PIECES, "{}", "{}"),
    "pieces-then-unreadable": (PIECES, '{"to":', '{"to":'),
    "whole-form-only": ((), ANN, ANN),
    "two-whole-forms-that-differ": ((), ANN, BOB),
}


def stream_of(shape: str, tool: str) -> list[dict[str, Any]]:
    """The payloads of the reply, ``response.completed`` last."""
    pieces, done, finished = SHAPES[shape]
    place = {"item_id": "fc_a", "output_index": 0}
    item = {"id": "fc_a", "type": "function_call", "call_id": "call_a", "name": tool}
    whole = {**item, "status": "completed", **_arguments(finished)}
    kind = "response.function_call_arguments"
    return [
        {"type": "response.created", "response": {"id": "resp_1", "model": "m"}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**item, "status": "in_progress", "arguments": ""},
        },
        *({"type": f"{kind}.delta", **place, "delta": piece} for piece in pieces),
        {"type": f"{kind}.done", **place, **_arguments(done)},
        {"type": "response.output_item.done", "output_index": 0, "item": whole},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "status": "completed",
                "output": [whole],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
    ]


def _arguments(value: Any) -> dict[str, Any]:
    return {} if value is MISSING else {"arguments": value}


class Reply:
    """The chunks of one stream, and whether its reader took ``response.completed``.

    A reader may stop there, so this is noted before that chunk is handed over.
    """

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads
        self.completed_taken = False

    def chunks(self) -> Iterator[str]:
        for payload in self.payloads:
            if payload["type"] == "response.completed":
                self.completed_taken = True
            yield f"data: {json.dumps(payload)}\n\n"


class _Server:
    """Streams ``reply``, answers any other request with a word, and keeps every body."""

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.bodies: list[dict[str, Any]] = []

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.bodies.append(json.loads(request.body or b"{}"))
        return HttpStreamResponse(status=200, headers={}, chunks=self.reply.chunks())

    def send(self, request: HttpRequest) -> HttpResponse:
        self.bodies.append(json.loads(request.body or b"{}"))
        words = {"type": "output_text", "text": "done", "annotations": []}
        message = {"type": "message", "id": "msg_1", "role": "assistant", "content": [words]}
        body = {"id": "resp_2", "model": "m", "status": "completed", "output": [message]}
        return HttpResponse(status=200, headers={}, body=json.dumps(body).encode())


@dataclass
class Seen:
    """What one conversation showed, in plain values."""

    completed_taken: bool = False
    requests: int = 0
    ends: int = 0
    errors: list[str] = field(default_factory=list)
    #: Each call's name and arguments, as the core handed them over.
    handed: list[tuple[str, Any]] = field(default_factory=list)
    #: What the person was shown before saying yes.
    asked: list[Any] = field(default_factory=list)
    #: What the tools ran on.
    ran: list[tuple[str, Any]] = field(default_factory=list)
    #: The arguments of each call in the stored turn.
    stored: list[Any] = field(default_factory=list)
    #: The arguments of each call, and each result, in the next request.
    sent: list[Any] = field(default_factory=list)
    results: list[Any] = field(default_factory=list)


def converse(payloads: list[dict[str, Any]]) -> Seen:
    """Stream the reply, run its calls, and send the turn after it."""
    reply, seen = Reply(payloads), Seen()
    server = _Server(reply)
    config = {"api_key": "k", "transport": server, "stream_transport": server}
    calls: list[ToolCall] = []
    try:
        for event in Prism.text().using("openai", "m", config).with_prompt("go").as_stream():
            if isinstance(event, ToolCallEvent) and event.tool_call is not None:
                calls.append(event.tool_call)
            elif isinstance(event, ErrorEvent):
                seen.errors.append(event.code)
            elif isinstance(event, StreamEndEvent):
                seen.ends += 1
    except PrismError as error:
        seen.errors.append(f"raised {error.code}")
    seen.completed_taken, seen.requests = reply.completed_taken, len(server.bodies)
    seen.handed = [(call.name, call.arguments) for call in calls]
    if not calls or seen.errors:
        return seen

    kept = json.dumps(AssistantMessage("", calls).to_dict())
    seen.stored = [call["arguments"] for call in json.loads(kept)["tool_calls"]]
    if any(call.name == "pay" for call in calls):
        seen.asked = [call.arguments for call in calls if call.name == "pay"]
        # The yes comes later, so the turn is read back from what was kept.
        turn = message_from_dict(json.loads(kept))
        assert isinstance(turn, AssistantMessage)
        calls = list(turn.tool_calls)
    results = []
    for call in calls:
        try:
            arguments = call.decoded_arguments()
        except PrismError as error:
            seen.errors.append(f"not run: {error.code}")
            return seen
        seen.ran.append((call.name, arguments))
        results.append(ToolResult(call.id, call.name, arguments, f"{call.name} ok", call.result_id))

    history = [UserMessage("go"), AssistantMessage("", calls), ToolResultMessage(results)]
    try:
        Prism.text().using("openai", "m", config).with_messages(history).as_text()
    except PrismError as error:
        seen.errors.append(f"next request: {error.code}")
    seen.requests = len(server.bodies)
    if seen.requests == 2:
        items = server.bodies[1]["input"]
        seen.sent = [i["arguments"] for i in items if i.get("type") == "function_call"]
        seen.results = [i["output"] for i in items if i.get("type") == "function_call_output"]
    return seen
