"""On Chat Completions and Mistral a call received with no usable id gets one.

A call whose id is absent, empty or only invisible characters is given a
minted id when it is received, streamed or not, and that id is the one
stored and answered. Two such calls get two different ids. A visible id, and
an id that only looks blank in some fonts but is not in the invisible set,
are kept as received.

Assertions read only the calls a caller receives and the request sent back.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import pytest
from tests.replay_wire import send
from tests.test_an_id_used_again_in_a_later_step import pairs

from prism import AssistantMessage, Prism, ToolResult, ToolResultMessage, UserMessage
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.providers.replay_guards import is_empty_id
from prism.streaming.events import ToolCallEvent
from prism.value_objects.tool_call import ToolCall

ROUTES = {
    "chat_completions": (
        "openai",
        "gpt-5",
        {"api_format": "chat_completions", "url": "https://llm.example.test/v1"},
    ),
    "mistral": ("mistral", "mistral-large-latest", {}),
}
MODES = ("text", "stream")


class _Calls:
    def __init__(self, ids: list[str | None]) -> None:
        self.ids = ids

    def _calls(self) -> list[dict[str, Any]]:
        calls = []
        for index, call_id in enumerate(self.ids):
            call: dict[str, Any] = {
                "index": index,
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q":"a"}'},
            }
            if call_id is not None:
                call["id"] = call_id
            calls.append(call)
        return calls

    def send(self, request: HttpRequest) -> HttpResponse:
        message = {"role": "assistant", "content": "", "tool_calls": self._calls()}
        body = {
            "id": "c",
            "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return HttpResponse(status=200, headers={}, body=json.dumps(body).encode())

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        chunks: list[dict[str, Any]] = [
            {
                "id": "c",
                "model": "m",
                "choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}],
            }
            for call in self._calls()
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


def _received(route: str, mode: str, ids: list[str | None]) -> list[ToolCall]:
    provider, model, extra = ROUTES[route]
    transport = _Calls(ids)
    pending = (
        Prism.text()
        .using(
            provider,
            model,
            {"api_key": "k", "transport": transport, "stream_transport": transport, **extra},
        )
        .with_prompt("p")
    )
    if mode == "stream":
        return [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    return [call for step in pending.as_text().steps for call in step.tool_calls]


UNUSABLE = [
    pytest.param(None, id="absent"),
    pytest.param("", id="empty"),
    pytest.param(" ", id="U+0020"),
    pytest.param("​", id="U+200B"),
    pytest.param("﻿", id="U+FEFF"),
    pytest.param("　​", id="U+3000-U+200B"),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("call_id", UNUSABLE)
def test_a_call_received_with_no_usable_id_gets_one_and_it_is_answered(
    route: str, mode: str, call_id: str | None
) -> None:
    (call,) = _received(route, mode, [call_id])
    assert isinstance(call.id, str) and not is_empty_id(call.id)
    outcome = send(
        route,
        [
            UserMessage("q"),
            AssistantMessage("", [call]),
            ToolResultMessage([ToolResult(call.id, "lookup", {}, "ok")]),
            UserMessage("e"),
        ],
    )
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    sent = outcome.body["messages"]
    assert [c["id"] for m in sent for c in m.get("tool_calls") or []] == [call.id]
    assert [m["tool_call_id"] for m in sent if m["role"] == "tool"] == [call.id]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_two_calls_received_with_empty_ids_get_two_ids(route: str, mode: str) -> None:
    first, second = _received(route, mode, ["", ""])
    assert not is_empty_id(first.id) and not is_empty_id(second.id)
    assert first.id != second.id


KEPT = [pytest.param("᠎", id="U+180E"), pytest.param("call_1", id="visible")]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("call_id", KEPT)
def test_control_a_usable_id_is_kept_as_received(route: str, mode: str, call_id: str) -> None:
    assert [call.id for call in _received(route, mode, [call_id])] == [call_id]


REPLAYED_UNUSABLE = [
    pytest.param("", id="empty"),
    pytest.param(" ", id="U+0020"),
    pytest.param("\u200b", id="U+200B"),
    pytest.param("\ufeff", id="U+FEFF"),
]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("call_id", REPLAYED_UNUSABLE)
def test_replay_never_mints_an_id(route: str, call_id: str) -> None:
    for entry in ("text", "structured", "stream"):
        chat = [
            UserMessage("q"),
            AssistantMessage("", [ToolCall(call_id, "lookup", {"q": "a"})]),
            ToolResultMessage([ToolResult(call_id, "lookup", {}, "ok")]),
            UserMessage("e"),
        ]
        outcome = send(route, chat, entry=entry)
        if route == "openai" and call_id == "":
            assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)
            continue
        assert pairs(route, outcome) == [
            ("call", call_id, {"q": "a"}),
            ("result", call_id, "ok"),
        ]


MINTED_FORM = {
    "chat_completions": re.compile(r"call_[0-9a-f]{32}"),
    "mistral": re.compile(r"[A-Za-z0-9]{9}"),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("call_id", UNUSABLE)
def test_a_minted_id_has_the_form_its_provider_accepts(
    route: str, mode: str, call_id: str | None
) -> None:
    (call,) = _received(route, mode, [call_id])
    assert MINTED_FORM[route].fullmatch(call.id), call.id


class _ScriptedSource:
    """The secure source, answering from a script: the first draws collide."""

    def __init__(self, hex_draws: list[str], chars: str) -> None:
        self._hex = iter(hex_draws)
        self._chars = iter(chars)

    def token_hex(self, nbytes: int) -> str:
        return next(self._hex)

    def choice(self, alphabet: str) -> str:
        char = next(self._chars)
        assert char in alphabet
        return char


#: Per route: an id already in the conversation, the source's script, and the
#: id the source draws once the colliding draw is refused.
COLLIDING: dict[str, tuple[str, Callable[[], _ScriptedSource], str]] = {
    "chat_completions": (
        "call_" + "a" * 32,
        lambda: _ScriptedSource(["a" * 32, "b" * 32], ""),
        "call_" + "b" * 32,
    ),
    "mistral": ("A" * 9, lambda: _ScriptedSource([], "A" * 9 + "B" * 9), "B" * 9),
}


def _received_after(
    route: str, mode: str, ids: list[str | None], history_id: str
) -> list[ToolCall]:
    provider, model, extra = ROUTES[route]
    transport = _Calls(ids)
    pending = (
        Prism.text()
        .using(
            provider,
            model,
            {"api_key": "k", "transport": transport, "stream_transport": transport, **extra},
        )
        .with_messages(
            [
                UserMessage("q"),
                AssistantMessage("", [ToolCall(history_id, "lookup", {"q": "a"})]),
                ToolResultMessage([ToolResult(history_id, "lookup", {}, "ok")]),
                UserMessage("e"),
            ]
        )
    )
    if mode == "stream":
        return [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    return [call for step in pending.as_text().steps for call in step.tool_calls]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_a_minted_id_is_drawn_again_when_the_conversation_already_holds_it(
    route: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    history_id, source, expected = COLLIDING[route]
    monkeypatch.setattr("prism.providers.replay_guards.secrets", source())
    (call,) = _received_after(route, mode, [""], history_id)
    assert call.id == expected


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_control_a_minted_id_is_drawn_again_when_the_response_already_holds_it(
    route: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken, source, expected = COLLIDING[route]
    monkeypatch.setattr("prism.providers.replay_guards.secrets", source())
    assert [call.id for call in _received(route, mode, [taken, ""])] == [taken, expected]
