"""A stored reply that switched models partway is resent only when each call can be placed.

With Anthropic's server-side fallback a reply can hold a call from a model that
declined the turn, ahead of a ``fallback`` block, and the serving model's calls
after it. A stored turn that keeps every call and none of their positions does
not say which model made a call: it is refused on replay, before anything is
sent. A turn stored with no fallback
block replays exactly as before, and a reply stored now still replays with
only the serving model's calls.

The two fixtures are the conversations prism-ai-core 0.12.0 stored for these
replies, written by that version and kept byte for byte. Assertions read only
the refusal code, the request count and the bytes sent.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from tests.fallback_shapes import send
from tests.stream_fakes import (
    DELTA,
    START,
    STOP,
    Transport,
    block_json,
    block_start,
    block_stop,
    block_text,
)

from prism import AssistantMessage, Prism, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.http import HttpRequest, HttpResponse
from prism.streaming.events import StreamEvent, TextDeltaEvent, ToolCallEvent
from prism.value_objects.messages import Message, message_from_dict

ROOT = Path(__file__).resolve().parent.parent
FALLBACK = "tests/fixtures/stored-0.12.0-fallback-turn.json"
PLAIN = "tests/fixtures/stored-0.12.0-plain-turn.json"
PINS = {
    FALLBACK: "2b8a14b9ab56f19341d2e275e4c7407f4cd7985b303cfbe84f947a44f7768781",
    PLAIN: "61e4e4d0e56a6679983b7208b4803ab6bcee5ac337e95fd2001cbe0121d0affa",
}

# The messages sent for the plain stored conversation.
PLAIN_SENT = (
    '[{"role":"user","content":[{"type":"text","text":"go"}]},'
    '{"role":"assistant","content":[{"text":"hi","type":"text"},'
    '{"type":"tool_use","id":"t1","name":"first_tool","input":{"q":"a"}}]},'
    '{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]'
)

# A reply in which the first model called first_tool, then declined the turn,
# and the serving model called second_tool.
SWITCHED: list[dict[str, Any]] = [
    {"type": "thinking", "thinking": "plan", "signature": "sig-abandoned"},
    {"type": "tool_use", "id": "t1", "name": "first_tool", "input": {}},
    {"type": "fallback"},
    {"type": "text", "text": "hi"},
    {"type": "tool_use", "id": "t2", "name": "second_tool", "input": {}},
]


def _git(*args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, timeout=30
    ).stdout


def _stored(path: str) -> list[Message]:
    return [message_from_dict(item) for item in json.loads((ROOT / path).read_bytes())]


def _wire_messages(raw: str) -> list[Any]:
    messages: list[Any] = json.loads(raw)["messages"]
    return messages


def _blocks(raw: str, kind: str) -> list[Any]:
    return [
        block
        for message in _wire_messages(raw)
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == kind
    ]


class _Reply:
    def __init__(self, content: list[dict[str, Any]] = SWITCHED) -> None:
        self.content = content

    def send(self, request: HttpRequest) -> HttpResponse:
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": self.content,
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return HttpResponse(status=200, headers={}, body=json.dumps(body).encode("utf-8"))


def _received(content: list[dict[str, Any]] = SWITCHED) -> AssistantMessage:
    response = (
        Prism.text()
        .using("anthropic", "m", {"api_key": "k", "transport": _Reply(content)})
        .with_messages([UserMessage("go")])
        .as_text()
    )
    message = response.messages[-1]
    assert isinstance(message, AssistantMessage)
    return message


def _answered(message: AssistantMessage) -> list[Message]:
    return [
        UserMessage("go"),
        message,
        ToolResultMessage([ToolResult(c.id, c.name, {}, "ok") for c in message.tool_calls]),
    ]


def test_the_stored_conversations_git_holds_have_the_pinned_bytes() -> None:
    for path, pin in PINS.items():
        assert hashlib.sha256(_git("cat-file", "blob", f":{path}")).hexdigest() == pin


def test_the_stored_conversations_are_never_normalised() -> None:
    for path in PINS:
        assert _git("check-attr", "text", "--", path).decode().strip() == f"{path}: text: unset"


def test_the_stored_conversations_on_disk_have_the_pinned_bytes() -> None:
    for path, pin in PINS.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == pin


def test_a_stored_reply_that_does_not_say_which_model_made_a_call_is_refused_unsent() -> None:
    code, requests, raw = send(_stored(FALLBACK))

    assert (code, requests, raw) == ("unreplayable_stored_content", 0, "")


def test_a_stored_reply_with_no_fallback_is_sent_as_it_is_stored() -> None:
    code, requests, raw = send(_stored(PLAIN))

    assert (code, requests) == (None, 1)
    assert json.dumps(_wire_messages(raw), separators=(",", ":")) == PLAIN_SENT


def test_a_switched_reply_received_now_is_answered_with_only_the_serving_models_call() -> None:
    code, requests, raw = send(_answered(_received()))

    assert (code, requests) == (None, 1)
    assert [b["id"] for b in _blocks(raw, "tool_use")] == ["t2"]
    assert [b["tool_use_id"] for b in _blocks(raw, "tool_result")] == ["t2"]
    assistant = next(m["content"] for m in _wire_messages(raw) if m["role"] == "assistant")
    assert assistant == [
        {"type": "fallback"},
        {"type": "text", "text": "hi"},
        {"type": "tool_use", "id": "t2", "name": "second_tool", "input": {}},
    ]


def test_a_switched_reply_stored_now_and_loaded_again_sends_only_the_serving_models_call() -> None:
    stored = [message.to_dict() for message in _answered(_received())]
    loaded = [message_from_dict(item) for item in json.loads(json.dumps(stored))]

    code, requests, raw = send(loaded)

    assert (code, requests) == (None, 1)
    assert [b["id"] for b in _blocks(raw, "tool_use")] == ["t2"]
    assert [b["tool_use_id"] for b in _blocks(raw, "tool_result")] == ["t2"]


def test_a_switched_reply_received_now_is_stored_with_only_the_serving_models_call() -> None:
    stored = _received().to_dict()

    blocks = stored["additional_content"]["content_blocks"]
    assert [b["id"] for b in blocks if b["type"] == "tool_use"] == ["t2"]
    assert '"t1"' not in json.dumps(stored)


@pytest.mark.parametrize(
    "declined_id", [pytest.param("", id="empty"), pytest.param("t2", id="the-serving-calls-own")]
)
def test_a_switched_reply_received_now_replays_whatever_id_the_declined_call_had(
    declined_id: str,
) -> None:
    content = [
        {**block, "id": declined_id} if block.get("id") == "t1" else block for block in SWITCHED
    ]

    code, requests, raw = send(_answered(_received(content)))

    assert (code, requests) == (None, 1)
    assert _blocks(raw, "tool_use") == [
        {"type": "tool_use", "id": "t2", "name": "second_tool", "input": {}}
    ]
    assert [b["tool_use_id"] for b in _blocks(raw, "tool_result")] == ["t2"]


# A turn stored with [thinking, fallback, text] and the calls and results named.
_SWITCHED_STORED = [
    {"type": "thinking", "thinking": "plan", "signature": "sig-abandoned"},
    {"type": "fallback"},
    {"type": "text", "text": "hi"},
]
_NAMES = {"t1": "first_tool", "t2": "second_tool"}


def _stored_switched(calls: list[str], results: list[str]) -> list[Message]:
    return [
        UserMessage("go"),
        AssistantMessage(
            "hi",
            [ToolCall(i, _NAMES[i], {}) for i in calls],
            {"content_blocks": _SWITCHED_STORED},
        ),
        ToolResultMessage([ToolResult(i, _NAMES[i], {}, "ok") for i in results]),
    ]


@pytest.mark.parametrize(
    ("calls", "results"),
    [
        pytest.param(["t2"], ["t1", "t2"], id="serving-call-kept-both-answered"),
        pytest.param(["t2"], ["t1"], id="serving-call-kept-declined-answered"),
    ],
)
def test_a_switched_turn_holding_a_call_it_cannot_place_is_refused_whatever_answers_it(
    calls: list[str], results: list[str]
) -> None:
    assert send(_stored_switched(calls, results)) == ("unreplayable_stored_content", 0, "")


def test_a_switched_turn_holding_no_call_answered_for_one_is_refused_as_unresolved() -> None:
    assert send(_stored_switched([], ["t1"])) == ("unresolved_tool_result", 0, "")


def _switched_stream() -> list[str]:
    return [
        START,
        block_start(0, {"type": "thinking", "thinking": "", "signature": ""}),
        block_stop(0),
        block_start(1, {"type": "tool_use", "id": "t1", "name": "first_tool", "input": {}}),
        block_json(1, "{}"),
        block_stop(1),
        block_start(2, {"type": "fallback"}),
        block_stop(2),
        block_start(3, {"type": "text", "text": ""}),
        block_text(3, "hi"),
        block_stop(3),
        block_start(4, {"type": "tool_use", "id": "t2", "name": "second_tool", "input": {}}),
        block_json(4, "{}"),
        block_stop(4),
        DELTA,
        STOP,
    ]


def _streamed_events() -> list[StreamEvent]:
    return list(
        Prism.text()
        .using(
            "anthropic", "m", {"api_key": "k", "stream_transport": Transport(_switched_stream())}
        )
        .with_messages([UserMessage("go")])
        .as_stream()
    )


def test_a_switched_reply_streamed_now_never_yields_the_declined_call_as_any_event() -> None:
    events = _streamed_events()

    assert [e.tool_call.id for e in events if isinstance(e, ToolCallEvent)] == ["t2"]
    assert not any('"t1"' in json.dumps(e.to_dict()) for e in events)


def test_a_message_built_from_a_switched_stream_replays_only_the_serving_models_call() -> None:
    events = _streamed_events()
    text = "".join(e.delta for e in events if isinstance(e, TextDeltaEvent))
    calls = [e.tool_call for e in events if isinstance(e, ToolCallEvent)]
    built = AssistantMessage(text, calls, {})

    code, requests, raw = send(_answered(built))

    assert (code, requests) == (None, 1)
    assert [b["id"] for b in _blocks(raw, "tool_use")] == ["t2"]
    assert [b["tool_use_id"] for b in _blocks(raw, "tool_result")] == ["t2"]


REFUSAL_TEXT = (
    "A stored reply switched models partway, and a tool call stored with it cannot be "
    "placed after the switch, so it cannot be told apart from a call of the model that "
    "declined the turn. Nothing was sent."
)


def test_the_refusal_of_a_switched_turn_names_the_case_and_sends_nothing() -> None:
    from prism.errors import PrismError

    sent: list[HttpRequest] = []

    class Recorder:
        def send(self, request: HttpRequest) -> HttpResponse:
            sent.append(request)
            return _Reply().send(request)

    try:
        (
            Prism.text()
            .using("anthropic", "m", {"api_key": "k", "transport": Recorder()})
            .with_messages(_stored(FALLBACK))
            .as_text()
        )
        refusal = None
    except PrismError as error:
        refusal = (error.code, str(error))

    assert (refusal, len(sent)) == (("unreplayable_stored_content", REFUSAL_TEXT), 0)
