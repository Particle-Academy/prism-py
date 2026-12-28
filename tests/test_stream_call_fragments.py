"""A streamed tool call is joined from the fragments of its own index.

Every argument fragment for an index is joined in order, whatever the
fragments repeat: a fragment that repeats the call's name adds its arguments
to the ones before it. A fragment with no name keeps the call's name. A
fragment naming a different tool for the same index fails the stream as a
decode error: the error is the last event, and no call is reported.

Assertions read only the calls a caller receives and the refusal raised.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import _MODELS, _config

from prism import Prism
from prism.errors import PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ErrorEvent, ToolCallEvent

ROUTES = ("chat_completions", "mistral")


class _Fragments:
    def __init__(self, deltas: list[dict[str, Any]]) -> None:
        self.deltas = deltas

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        chunks = [
            {"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"tool_calls": [d]}}]}
            for d in self.deltas
        ]
        chunks.append(
            {
                "id": "c",
                "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }
        )
        text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return HttpStreamResponse(status=200, headers={}, chunks=iter([text]))

    def send(self, request: HttpRequest) -> Any:
        raise AssertionError("not streamed")


def _stream(route: str, deltas: list[dict[str, Any]]) -> tuple[list[Any], str | None]:
    provider = "openai" if route == "chat_completions" else route
    calls: list[Any] = []
    try:
        for event in (
            Prism.text()
            .using(provider, _MODELS[route], _config(route, _Fragments(deltas)))
            .with_prompt("p")
            .as_stream()
        ):
            if isinstance(event, ToolCallEvent):
                calls.append((event.tool_call.name, event.tool_call.arguments))
            if isinstance(event, ErrorEvent):
                return calls, event.code
    except PrismError as error:
        return calls, error.code
    return calls, None


def fragment(arguments: str, name: str | None = None, call_id: str | None = None) -> dict[str, Any]:
    function: dict[str, Any] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    out: dict[str, Any] = {"index": 0, "type": "function", "function": function}
    if call_id is not None:
        out["id"] = call_id
    return out


@pytest.mark.parametrize("route", ROUTES)
def test_a_fragment_repeating_the_name_adds_its_arguments(route: str) -> None:
    deltas = [fragment('{"q":', "lookup", "call_1"), fragment('"a"}', "lookup")]
    assert _stream(route, deltas) == ([("lookup", '{"q":"a"}')], None)


@pytest.mark.parametrize("route", ROUTES)
def test_a_fragment_with_no_name_keeps_the_calls_name(route: str) -> None:
    deltas = [fragment('{"q":', "lookup", "call_1"), fragment('"a"}')]
    assert _stream(route, deltas) == ([("lookup", '{"q":"a"}')], None)


def _events(route: str, deltas: list[dict[str, Any]]) -> list[Any]:
    provider = "openai" if route == "chat_completions" else route
    return list(
        Prism.text()
        .using(provider, _MODELS[route], _config(route, _Fragments(deltas)))
        .with_prompt("p")
        .as_stream()
    )


@pytest.mark.parametrize("route", ROUTES)
def test_a_fragment_naming_another_tool_fails_the_stream_and_reports_no_call(route: str) -> None:
    deltas = [fragment('{"q":', "lookup", "call_1"), fragment('"a"}', "search")]
    events = _events(route, deltas)
    assert [e for e in events if isinstance(e, ToolCallEvent)] == []
    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert [e.code for e in errors] == ["stream_decode_error"]
    assert events[-1] is errors[0], "nothing follows the failure"
