"""An application reads what it can do when a conversation cannot go on.

When a provider refuses a request that holds a call without a result, the error
says so and keeps everything it had. On Anthropic several stored calls with an
empty id are refused before a request, and the conversation goes on once they are
removed.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import _SCHEMA, ENTRIES, ROUTES, send
from tests.stream_fakes import ROUTES as SETTINGS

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
from prism.value_objects.messages import Message

WAY_OUT = (
    "This conversation holds a tool call without a result. Store a result for it, "
    "or remove the call, then send again."
)
BODY = '{"error":{"message":"bad request"}}'
CALL = ToolCall("c_1", "lookup", {"q": "a"}, "c_1")
RESULT = ToolResult("c_1", "lookup", {}, "done", "c_1")
OPEN: list[Message] = [UserMessage("q"), AssistantMessage("", [CALL]), UserMessage("more")]
ANSWERED: list[Message] = [*OPEN[:2], ToolResultMessage([RESULT])]


class _Refusing:
    def __init__(self, status: int) -> None:
        self.status = status

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=self.status, headers={}, body=BODY.encode())

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=self.status, headers={}, chunks=iter([BODY]))


def refusal(route: str, entry: str, status: int, messages: list[Message]) -> PrismError:
    provider, model, extra = SETTINGS[route]
    server = _Refusing(status)
    pending: Any = Prism.structured() if entry == "structured" else Prism.text()
    if entry == "structured":
        pending.with_schema(_SCHEMA)
    config = {"api_key": "k", "transport": server, "stream_transport": server, **extra}
    pending.using(provider, model, config).with_messages(messages)
    ask = {"text": "as_text", "structured": "as_structured", "stream": "as_stream"}[entry]
    with pytest.raises(PrismError) as caught:
        list(getattr(pending, ask)())
    return caught.value


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_refused_request_with_an_open_call(route: str, entry: str) -> None:
    error = refusal(route, entry, 400, OPEN)
    first = error.__cause__
    assert isinstance(first, PrismError)
    assert str(error) == error.message == f"{first.message} {WAY_OUT}"
    assert (error.code, error.status, error.body) == (first.code, 400, first.body)
    assert error.stream_failure_usage() == first.stream_failure_usage()


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("status", "messages"), [(500, OPEN), (400, ANSWERED)], ids=["another-status", "no-open-call"]
)
def test_control_any_other_refusal_reads_as_before(
    route: str, entry: str, status: int, messages: list[Message]
) -> None:
    error = refusal(route, entry, status, messages)
    assert error.status == status and WAY_OUT not in error.message


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_chat_with_two_empty_ids_goes_on_once_the_calls_are_removed(entry: str) -> None:
    def chat(calls: list[ToolCall], results: list[ToolResult]) -> list[Message]:
        turn = [AssistantMessage("t", calls), ToolResultMessage(results)]
        return [UserMessage("q"), *turn, UserMessage("more")]

    empty = [ToolCall("", "lookup", {"q": each}) for each in ("a", "b")]
    answers = [ToolResult("", "lookup", {}, "r") for _ in empty]
    held = chat([*empty, CALL], [*answers, RESULT])
    assert send("anthropic", held, entry=entry).refused == "invalid_tool_call_id"
    assert send("anthropic", chat([CALL], [RESULT]), entry=entry).refused is None
