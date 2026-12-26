"""Replies holding tool calls, whole or streamed, and what a caller gets from them."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any

from tests.stream_fakes import ROUTES, ev

from prism import Prism, PrismError, ToolCall
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import (
    ErrorEvent,
    StreamEndEvent,
    TextCompleteEvent,
    TextDeltaEvent,
    ToolCallEvent,
)

#: The arguments member is not sent at all.
MISSING: Any = object()
SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("answer", "The answer"),), ("answer",))
UNUSABLE = "malformed_tool_call_arguments"

#: A call as (id, arguments as the server sends them).
Sent = tuple[str, Any]


def _with(call: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    return call if value is MISSING else {**call, key: value}


def _chat_call(call: Sent) -> dict[str, Any]:
    call_id, arguments = call
    function = _with({"name": "lookup"}, "arguments", arguments)
    return {"id": call_id, "type": "function", "function": function}


def whole(route: str, calls: Sequence[Sent], finish: Any) -> dict[str, Any]:
    """A whole reply. ``finish`` is the reason as the provider spells it."""
    if route == "anthropic":
        use = {"type": "tool_use", "name": "lookup"}
        return {
            "id": "r1",
            "model": "m",
            "content": [_with({**use, "id": i}, "input", given) for i, given in calls],
            "stop_reason": finish,
            "usage": {"input_tokens": 3, "output_tokens": 4},
        }
    if route == "openai":
        item = {"type": "function_call", "name": "lookup"}
        reason = {"status": "incomplete", "incomplete_details": {"reason": finish}}
        return {
            "id": "r1",
            "model": "m",
            "output": [
                _with({**item, "id": f"fc_{i}", "call_id": i}, "arguments", given)
                for i, given in calls
            ],
            "usage": {"input_tokens": 3, "output_tokens": 4},
            **({} if finish is None else reason),
        }
    message = {"role": "assistant", "content": '{"answer":"a"}'}
    return {
        "id": "r1",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {**message, "tool_calls": [_chat_call(call) for call in calls]},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }


def chat_chunk(
    fragments: Sequence[Any] = (), finish: Any = None, text: str = "", **extra: Any
) -> str:
    """One chunk of a Chat Completions or Mistral stream."""
    delta = {"content": text, "tool_calls": list(fragments)}
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return ev({"id": "r1", "model": "m", "choices": [choice], **extra})


def fragment(index: Any, call_id: str = "", name: str = "", arguments: Any = MISSING) -> Any:
    """One tool-call fragment. An empty id or name, or a missing value, is left out."""
    function = _with({"name": name} if name else {}, "arguments", arguments)
    raw = _with({"function": function}, "index", index)
    return {**raw, "id": call_id} if call_id else raw


def streamed(route: str, calls: Sequence[Sent], finish: Any) -> list[str]:
    """A stream holding the calls, one after the other."""
    if route == "anthropic":
        chunks = [ev({"type": "message_start", "message": {"id": "r1", "model": "m"}})]
        for index, (call_id, given) in enumerate(calls):
            block = {"type": "tool_use", "id": call_id, "name": "lookup", "input": {}}
            chunks.append(
                ev({"type": "content_block_start", "index": index, "content_block": block})
            )
            if given is not MISSING:
                delta = {"type": "input_json_delta", "partial_json": given}
                chunks.append(ev({"type": "content_block_delta", "index": index, "delta": delta}))
            chunks.append(ev({"type": "content_block_stop", "index": index}))
        if finish is not None:
            chunks.append(ev({"type": "message_delta", "delta": {"stop_reason": finish}}))
        return [*chunks, ev({"type": "message_stop"})]
    chunks = [
        chat_chunk([fragment(index, call_id, "lookup", given)])
        for index, (call_id, given) in enumerate(calls)
    ]
    end = [] if finish is None else [chat_chunk(finish=finish)]
    return [*chunks, *end, "data: [DONE]\n\n"]


class Server:
    """Answers every request with one reply. ``held`` fails a read past the last chunk."""

    def __init__(self, reply: str | list[str], held: bool = False) -> None:
        self.reply = reply
        self.held = held

    def send(self, request: HttpRequest) -> HttpResponse:
        assert isinstance(self.reply, str)
        return HttpResponse(status=200, headers={}, body=self.reply.encode("utf-8"))

    def _chunks(self) -> Iterator[str]:
        yield from self.reply
        if self.held:
            raise AssertionError("the stream was read past its end")

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=self._chunks())


def read(call: ToolCall | None) -> Any:
    """What a tool would be run with, or the code that stops it."""
    assert call is not None
    try:
        return call.decoded_arguments()
    except PrismError as error:
        return error.code


def answer(route: str, reply: dict[str, Any] | str, entry: str = "text") -> Any:
    """The response to a whole reply, which is a body or the text of one."""
    server = Server(reply if isinstance(reply, str) else json.dumps(reply))
    provider, model, extra = ROUTES[route]
    config = {"api_key": "k", "transport": server, **extra}
    if entry == "structured":
        pending = Prism.structured()
        pending.with_schema(SCHEMA)
        pending.using(provider, model, config)
        pending.with_prompt("p")
        return pending.as_structured()
    return Prism.text().using(provider, model, config).with_prompt("p").as_text()


def events(route: str, chunks: list[str], held: bool = False) -> list[Any]:
    """The events of a stream as plain values, a refusal that ended it last."""
    server = Server(chunks, held)
    provider, model, extra = ROUTES[route]
    config = {"api_key": "k", "stream_transport": server, **extra}
    out: list[Any] = []
    try:
        for event in Prism.text().using(provider, model, config).with_prompt("p").as_stream():
            if isinstance(event, ToolCallEvent):
                assert event.tool_call is not None
                out.append(("call", event.tool_call.id, read(event.tool_call)))
            elif isinstance(event, ErrorEvent):
                out.append(("error", event.code))
            elif isinstance(event, StreamEndEvent):
                out.append(("end", event.finish_reason.value))
            elif isinstance(event, TextDeltaEvent):
                out.append(("text", event.delta))
            elif isinstance(event, TextCompleteEvent):
                out.append(("text-complete", event.text))
    except PrismError as error:
        out.append(("raised", error.code))
    return out
