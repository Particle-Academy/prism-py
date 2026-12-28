"""A tool call the provider sends must name its tool.

At receipt, streamed or not, on every provider, a tool call whose name is
absent, not a string, empty, or made only of the invisible codepoints an empty
id is read by, is refused with ``invalid_tool_call_id``; it is never given a
default name. Any other name is kept exactly as sent. A streamed name is
joined only from fragments of its own call.

Assertions read only the refusal code and the calls a caller receives.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.name_fakes import ABSENT, Reply
from tests.replay_wire import _MODELS, _config

from prism import Prism
from prism.errors import PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ToolCallEvent

ROUTES = ("anthropic", "openai", "chat_completions", "mistral")
FINISH = {"anthropic": "end_turn", "openai": "stop", "chat_completions": "stop", "mistral": "stop"}
INVISIBLE = [
    0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
    0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
]  # fmt: skip
UNNAMED = [
    pytest.param(ABSENT, id="absent"),
    pytest.param(None, id="null"),
    pytest.param(5, id="number"),
    pytest.param(["lookup"], id="list"),
    pytest.param("", id="empty"),
    *[pytest.param(chr(cp), id=f"U+{cp:04X}") for cp in INVISIBLE],
    pytest.param("\u200b\u00a0 ", id="mixed-invisible"),
]
NAMED = [
    pytest.param("lookup", id="plain"),
    pytest.param(" lookup ", id="padded"),
    pytest.param("\u180e", id="U+180E"),
]


def _provider(route: str) -> str:
    return "openai" if route == "chat_completions" else route


def _text(route: str, reply: Any) -> list[str]:
    response = (
        Prism.text()
        .using(_provider(route), _MODELS[route], _config(route, reply))
        .with_prompt("p")
        .as_text()
    )
    return [call.name for call in response.tool_calls]


def _stream(route: str, reply: Any) -> tuple[list[Any], str | None]:
    names: list[Any] = []
    try:
        for event in (
            Prism.text()
            .using(_provider(route), _MODELS[route], _config(route, reply))
            .with_prompt("p")
            .as_stream()
        ):
            if isinstance(event, ToolCallEvent):
                names.append(event.tool_call.name)
    except PrismError as error:
        return names, error.code
    return names, None


@pytest.mark.parametrize("name", UNNAMED)
@pytest.mark.parametrize("route", ROUTES)
def test_a_received_call_with_no_usable_name_is_refused(route: str, name: Any) -> None:
    with pytest.raises(PrismError) as raised:
        _text(route, Reply(route, name, FINISH[route]))
    assert raised.value.code == "invalid_tool_call_id"


@pytest.mark.parametrize("route", ROUTES)
def test_the_refusal_says_that_a_call_names_no_tool(route: str) -> None:
    with pytest.raises(PrismError) as raised:
        _text(route, Reply(route, "", FINISH[route]))
    assert str(raised.value) == (
        "The model's reply holds a tool call that does not name a tool, so the reply was "
        "refused and none of its calls was handed over."
    )


@pytest.mark.parametrize("name", UNNAMED)
@pytest.mark.parametrize("route", ROUTES)
def test_a_streamed_call_with_no_usable_name_is_refused_and_never_reported(
    route: str, name: Any
) -> None:
    names, code = _stream(route, Reply(route, name))
    assert code == "invalid_tool_call_id"
    assert names == []


@pytest.mark.parametrize("name", NAMED)
@pytest.mark.parametrize("route", ROUTES)
def test_control_a_received_name_is_kept_exactly(route: str, name: str) -> None:
    assert _text(route, Reply(route, name, FINISH[route])) == [name]


@pytest.mark.parametrize("name", NAMED)
@pytest.mark.parametrize("route", ROUTES)
def test_control_a_streamed_name_is_kept_exactly(route: str, name: str) -> None:
    assert _stream(route, Reply(route, name)) == ([name], None)


class _Fragments:
    """A chat-format stream whose calls arrive in fragments."""

    def __init__(self, deltas: list[list[dict[str, Any]]]) -> None:
        self.deltas = deltas

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        chunks = [
            {"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"tool_calls": calls}}]}
            for calls in self.deltas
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


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_a_streamed_name_is_joined_from_fragments_of_its_own_call(route: str) -> None:
    reply = _Fragments(
        [
            [{"index": 0, "id": "call_1", "function": {"arguments": '{"q":'}}],
            [{"index": 0, "function": {"name": "lookup", "arguments": '"a"}'}}],
        ]
    )
    assert _stream(route, reply) == (["lookup"], None)


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_a_streamed_call_named_only_by_another_calls_fragment_is_refused(route: str) -> None:
    reply = _Fragments(
        [
            [{"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}],
            [{"index": 1, "id": "call_2", "function": {"arguments": "{}"}}],
        ]
    )
    names, code = _stream(route, reply)
    assert code == "invalid_tool_call_id"
    assert names == []
