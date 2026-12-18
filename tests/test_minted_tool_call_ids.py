"""A provider response whose tool call has no id, or an empty one, gets a minted id.

The id is random, so it is checked by shape: ``<provider>_`` and a ULID (26
uppercase Crockford base-32 characters), or for Mistral the last nine
characters of one. Driven through the public send, complete and streamed, by
the shared vectors' ``core.minted`` section and by the Responses and Anthropic
cases below; each response is then replayed as history, and that request is
sent carrying the minted ids.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Prism,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.http import HttpStreamResponse
from prism.streaming.events import ToolCallEvent
from prism.value_objects import Message

VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "wire-id-vectors.json").read_bytes().decode("utf-8")
)
MINTED = VECTORS["core"]["minted"]["vectors"]

ULID = "[0-9A-HJKMNP-TV-Z]{26}"

#: route -> (provider, config)
ROUTES: dict[str, tuple[str, dict[str, Any]]] = {
    "openai-chat": ("openai", {"api_format": "chat_completions"}),
    "mistral": ("mistral", {}),
    "openai-responses": ("openai", {}),
    "anthropic": ("anthropic", {}),
}

USAGE_CHAT = {"prompt_tokens": 1, "completion_tokens": 1}
OK = {
    "openai-chat": {
        "id": "c",
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": USAGE_CHAT,
    },
    "openai-responses": {
        "id": "r",
        "model": "m",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "anthropic": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
}
OK["mistral"] = OK["openai-chat"]


class Transport:
    """Answers with the bodies given, in turn; records each request."""

    def __init__(self, *bodies: dict[str, Any]) -> None:
        self.bodies = list(bodies)
        self.requests: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        return HttpResponse(status=200, body=canonical.encode(self.bodies.pop(0)).encode("utf-8"))


class StreamTransport:
    def __init__(self, frames: list[str]) -> None:
        self.frames = frames

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(status=200, headers={}, chunks=iter(["".join(self.frames)]))


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    yield


def _data(events: list[dict[str, Any]]) -> list[str]:
    return [f"data: {canonical.encode(event)}\n\n" for event in events]


def _chat_complete(calls: list[dict[str, Any]]) -> dict[str, Any]:
    # A reply carrying tool calls that finished on "stop", as compatible
    # servers send it; one finishing on tool calls is refused before any call
    # is returned.
    return {
        "id": "c",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "tool_calls": calls},
                "finish_reason": "stop",
            }
        ],
        "usage": USAGE_CHAT,
    }


def _chat_streamed(calls: list[dict[str, Any]]) -> list[str]:
    deltas = [{**call, "index": at} for at, call in enumerate(calls)]
    return [
        *_data(
            [
                {
                    "id": "c",
                    "model": "m",
                    "choices": [
                        {"index": 0, "delta": {"tool_calls": deltas}, "finish_reason": None}
                    ],
                },
                {
                    "id": "c",
                    "model": "m",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                },
            ]
        ),
        "data: [DONE]\n\n",
    ]


def _received(route: str, delivery: str, complete: Any, streamed: list[str]) -> list[ToolCall]:
    provider, config = ROUTES[route]
    if delivery == "complete":
        response = (
            Prism.text()
            .using(provider, "m", {**config, "transport": Transport(complete)})
            .with_prompt("go")
            .as_text()
        )
        return list(response.tool_calls)
    return [
        event.tool_call
        for event in Prism.text()
        .using(provider, "m", {**config, "stream_transport": StreamTransport(streamed)})
        .with_prompt("go")
        .as_stream()
        if isinstance(event, ToolCallEvent)
    ]


def _replayed(route: str, calls: list[ToolCall]) -> dict[str, Any]:
    """The calls replayed as history, each answered: the next request, which is sent."""
    provider, config = ROUTES[route]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=calls),
        ToolResultMessage(
            [
                ToolResult(call.id, call.name, {}, f"ok {at}", tool_call_result_id=call.result_id)
                for at, call in enumerate(calls)
            ]
        ),
    ]
    transport = Transport(OK[route])
    Prism.text().using(provider, "m", {**config, "transport": transport}).with_messages(
        messages
    ).as_text()
    assert len(transport.requests) == 1
    body = transport.requests[0].body
    assert body is not None
    sent: dict[str, Any] = json.loads(body.decode("utf-8"))
    return sent


def _check(route: str, calls: list[ToolCall], pattern: str, expected: int) -> dict[str, Any]:
    ids = [call.id for call in calls]
    assert len(ids) == expected
    assert all(re.fullmatch(pattern, each) for each in ids), ids
    assert len(set(ids)) == len(ids)
    return _replayed(route, calls)


def _responses_complete_of(items: list[dict[str, Any]]) -> dict[str, Any]:
    """A Responses reply holding these function_call items, then a message."""
    return {
        "id": "r",
        "model": "m",
        "status": "completed",
        "output": [*items, *OK["openai-responses"]["output"]],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _responses_streamed_of(items: list[dict[str, Any]]) -> list[str]:
    return _data(
        [
            *(
                {"type": "response.output_item.done", "output_index": at, "item": item}
                for at, item in enumerate(items)
            ),
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            },
        ]
    )


def _anthropic_complete_of(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": blocks,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _anthropic_streamed_of(blocks: list[dict[str, Any]]) -> list[str]:
    return _data(
        [
            {"type": "message_start", "message": {"id": "msg_1", "model": "m", "usage": {}}},
            *[
                event
                for at, block in enumerate(blocks)
                for event in (
                    {
                        "type": "content_block_start",
                        "index": at,
                        "content_block": {**block, "input": {}},
                    },
                    {
                        "type": "content_block_delta",
                        "index": at,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block["input"]),
                        },
                    },
                    {"type": "content_block_stop", "index": at},
                )
            ],
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        ]
    )


def _vector_bodies(route: str, given: list[dict[str, Any]]) -> tuple[Any, list[str]]:
    """The complete reply and the stream frames carrying a vector's tool calls."""
    if route == "openai-responses":
        return _responses_complete_of(given), _responses_streamed_of(given)
    if route == "anthropic":
        return _anthropic_complete_of(given), _anthropic_streamed_of(given)
    return _chat_complete(given), _chat_streamed(given)


def _sent_ids(route: str, body: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """The call ids and the result ids a replayed request carries, in order."""
    if route == "openai-responses":
        items = body["input"]
        return (
            [i["call_id"] for i in items if i.get("type") == "function_call"],
            [i["call_id"] for i in items if i.get("type") == "function_call_output"],
        )
    if route == "anthropic":
        blocks = [
            b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]
        ]
        return (
            [b["id"] for b in blocks if b.get("type") == "tool_use"],
            [b["tool_use_id"] for b in blocks if b.get("type") == "tool_result"],
        )
    return (
        [call["id"] for call in body["messages"][1]["tool_calls"]],
        [m["tool_call_id"] for m in body["messages"] if m["role"] == "tool"],
    )


def test_every_minted_vector_in_the_fixture_is_run() -> None:
    assert sorted(vector["provider"] for vector in MINTED) == sorted(ROUTES)
    for vector in MINTED:
        assert sorted(vector["delivery"]) == ["complete", "streamed"], vector["id"]


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
@pytest.mark.parametrize("vector", MINTED, ids=[vector["id"] for vector in MINTED])
def test_every_minted_vector_mints_ids_of_its_shape_and_replays_them(
    vector: dict[str, Any], delivery: str
) -> None:
    assert delivery in vector["delivery"]
    route = vector["provider"]
    shape = vector["expected"]["shape"]
    assert shape["unique_in_step"] is True
    assert shape["replay"] == "sent"
    given = vector["response"]["tool_calls"]

    complete, streamed = _vector_bodies(route, given)
    calls = _received(route, delivery, complete, streamed)
    assert len(calls) == len(given)

    if route == "openai-responses":
        # The minted id is the call id results pair by; the item id is kept.
        call_ids = [call.result_id for call in calls]
        assert all(
            isinstance(each, str) and re.fullmatch(shape["call_id_pattern"], each)
            for each in call_ids
        ), call_ids
        assert len(set(call_ids)) == len(call_ids)
        assert [call.id for call in calls] == shape["item_ids"]
        body = _replayed(route, calls)
        assert [i["id"] for i in body["input"] if i.get("type") == "function_call"] == shape[
            "item_ids"
        ]
    else:
        body = _check(route, calls, shape["id_pattern"], len(given))
        call_ids = [call.id for call in calls]

    sent_calls, sent_results = _sent_ids(route, body)
    assert sent_calls == call_ids
    assert sent_results == call_ids


def test_a_provider_id_is_kept_as_given() -> None:
    given = [{"id": "call_1", "type": "function", "function": {"name": "p", "arguments": "{}"}}]
    for delivery in ("complete", "streamed"):
        calls = _received("openai-chat", delivery, _chat_complete(given), _chat_streamed(given))
        assert [call.id for call in calls] == ["call_1"]


def test_two_minted_mistral_ids_differ_from_any_derived_from_step_or_place() -> None:
    given = [{"type": "function", "function": {"name": "p", "arguments": "{}"}}]
    first = _received("mistral", "streamed", None, _chat_streamed(given))
    second = _received("mistral", "streamed", None, _chat_streamed(given))
    assert first[0].id != second[0].id


# ---------------------------------------------------------------------------
# Responses and Anthropic
# ---------------------------------------------------------------------------

RESPONSES_ITEMS = [
    {"type": "function_call", "call_id": "c1", "name": "probe", "arguments": "{}"},
    {"type": "function_call", "id": "", "call_id": "c2", "name": "probe", "arguments": "{}"},
]


def _responses_complete() -> dict[str, Any]:
    return {
        "id": "r",
        "model": "m",
        "status": "completed",
        # The calls followed by a message: a reply that finished on its text.
        "output": [
            *({**item, "status": "completed"} for item in RESPONSES_ITEMS),
            *OK["openai-responses"]["output"],
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _responses_check(calls: list[ToolCall], expected: int) -> dict[str, Any]:
    """A Responses call received with no item id goes by its call id, minted when
    missing: distinct ids, so parallel calls stay apart, and no item id."""
    assert len(calls) == expected
    call_ids = [call.result_id for call in calls]
    assert all(isinstance(each, str) and each for each in call_ids), call_ids
    assert len(set(call_ids)) == len(call_ids)
    assert [call.id for call in calls] == call_ids
    assert [call.provider_item_id for call in calls] == [None] * expected
    body = _replayed("openai-responses", calls)
    assert all("id" not in item for item in _function_calls(body))
    return body


def _function_calls(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in body["input"] if item.get("type") == "function_call"]


def _outputs(body: dict[str, Any]) -> dict[str, Any]:
    return {
        item["output"]: item["call_id"]
        for item in body["input"]
        if item.get("type") == "function_call_output"
    }


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
def test_parallel_responses_calls_with_no_item_id_go_by_their_call_ids(delivery: str) -> None:
    frames = _responses_streamed_of([dict(item) for item in RESPONSES_ITEMS])
    calls = _received("openai-responses", delivery, _responses_complete(), frames)
    body = _responses_check(calls, 2)

    assert [(call.id, call.result_id) for call in calls] == [("c1", "c1"), ("c2", "c2")]
    sent = _function_calls(body)
    assert [item["call_id"] for item in sent] == ["c1", "c2"]
    # Each answered separately, each result on its own call.
    assert _outputs(body) == {"ok 0": "c1", "ok 1": "c2"}


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
def test_parallel_responses_calls_with_no_ids_at_all_stay_apart(delivery: str) -> None:
    items = [
        {"type": "function_call", "name": "probe", "arguments": '{"q":"a"}'},
        {"type": "function_call", "name": "probe", "arguments": '{"q":"b"}'},
    ]
    complete = {
        **_responses_complete(),
        "output": [
            *({**item, "status": "completed"} for item in items),
            *OK["openai-responses"]["output"],
        ],
    }
    calls = _received("openai-responses", delivery, complete, _responses_streamed_of(items))
    body = _responses_check(calls, 2)

    assert all(re.fullmatch(f"openai_{ULID}", call.result_id or "") for call in calls)
    sent = _function_calls(body)
    assert [item["call_id"] for item in sent] == [call.result_id for call in calls]
    assert _outputs(body) == {"ok 0": calls[0].result_id, "ok 1": calls[1].result_id}


@pytest.mark.parametrize("call_id", [None, ""])
def test_a_responses_call_with_no_call_id_gets_a_minted_one(call_id: str | None) -> None:
    item: dict[str, Any] = {"type": "function_call", "name": "probe", "arguments": "{}"}
    if call_id is not None:
        item["call_id"] = call_id
    complete = {
        **_responses_complete(),
        "output": [{**item, "status": "completed"}, *OK["openai-responses"]["output"]],
    }

    calls = _received("openai-responses", "complete", complete, [])
    body = _responses_check(calls, 1)

    assert re.fullmatch(f"openai_{ULID}", calls[0].result_id or "")
    assert calls[0].id == calls[0].result_id
    outputs = [i["call_id"] for i in body["input"] if i.get("type") == "function_call_output"]
    assert outputs == [calls[0].result_id]


ANTHROPIC_BLOCKS = [
    {"type": "tool_use", "name": "probe", "input": {"q": "a"}},
    {"type": "tool_use", "id": "", "name": "probe", "input": {"q": "b"}},
]


def test_an_anthropic_call_with_no_id_gets_a_minted_one() -> None:
    complete = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": ANTHROPIC_BLOCKS,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    calls = _received("anthropic", "complete", complete, [])
    body = _check("anthropic", calls, f"anthropic_{ULID}", 2)

    sent = [b["id"] for b in body["messages"][1]["content"] if b.get("type") == "tool_use"]
    assert sent == [call.id for call in calls]


def test_a_streamed_anthropic_call_with_no_id_gets_a_minted_one() -> None:
    frames = _data(
        [
            {"type": "message_start", "message": {"id": "msg_1", "model": "m", "usage": {}}},
            *[
                event
                for at, block in enumerate(ANTHROPIC_BLOCKS)
                for event in (
                    {
                        "type": "content_block_start",
                        "index": at,
                        "content_block": {**block, "input": {}},
                    },
                    {
                        "type": "content_block_delta",
                        "index": at,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block["input"]),
                        },
                    },
                    {"type": "content_block_stop", "index": at},
                )
            ],
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "message_stop"},
        ]
    )
    calls = _received("anthropic", "streamed", None, frames)
    _check("anthropic", calls, f"anthropic_{ULID}", 2)


# ---------------------------------------------------------------------------
# An id that is not text is minted, and one minted id is the call's everywhere
# ---------------------------------------------------------------------------


def _one_call(route: str, given_id: Any) -> list[dict[str, Any]]:
    """One tool call, in the route's received form, under this id."""
    if route == "openai-responses":
        return [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": given_id,
                "name": "p",
                "arguments": '{"q":1}',
            }
        ]
    if route == "anthropic":
        return [{"type": "tool_use", "id": given_id, "name": "p", "input": {"q": 1}}]
    return [{"id": given_id, "type": "function", "function": {"name": "p", "arguments": '{"q":1}'}}]


def _model_id(route: str, call: ToolCall) -> Any:
    return call.result_id if route == "openai-responses" else call.id


@pytest.mark.parametrize("delivery", ["complete", "streamed"])
@pytest.mark.parametrize("given_id", [5, 0, 5.0, True, ["c"], {"id": "c"}], ids=repr)
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_an_id_that_is_not_text_is_minted_and_never_written_as_text(
    route: str, given_id: Any, delivery: str
) -> None:
    complete, streamed = _vector_bodies(route, _one_call(route, given_id))
    calls = _received(route, delivery, complete, streamed)

    assert len(calls) == 1
    minted = _model_id(route, calls[0])
    assert isinstance(minted, str)
    assert minted != str(given_id)
    pattern = "[0-9A-Za-z]{9}" if route == "mistral" else f"{ROUTES[route][0]}_{ULID}"
    assert re.fullmatch(pattern, minted), minted


def _assistant_ids(route: str, messages: list[Message]) -> list[Any]:
    return [
        _model_id(route, call)
        for message in messages
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls
    ]


@pytest.mark.parametrize("given_id", [None, "", 7], ids=["missing", "empty", "number"])
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_one_minted_id_is_the_calls_in_the_response_its_steps_and_its_replay(
    route: str, given_id: Any
) -> None:
    complete, _streamed = _vector_bodies(route, _one_call(route, given_id))
    provider, config = ROUTES[route]
    response = (
        Prism.text()
        .using(provider, "m", {**config, "transport": Transport(complete)})
        .with_prompt("go")
        .as_text()
    )

    minted = _model_id(route, response.tool_calls[0])
    assert [_model_id(route, call) for call in response.tool_calls] == [minted]
    assert [_model_id(route, c) for step in response.steps for c in step.tool_calls] == [minted]
    assert set(_assistant_ids(route, response.messages)) <= {minted}

    sent_calls, sent_results = _sent_ids(route, _replayed(route, list(response.tool_calls)))
    assert sent_calls == [minted]
    assert sent_results == [minted]


@pytest.mark.parametrize("given_id", [None, "", 7], ids=["missing", "empty", "number"])
@pytest.mark.parametrize("route", sorted(ROUTES))
def test_one_minted_id_is_the_streamed_calls_in_its_event_and_its_replay(
    route: str, given_id: Any
) -> None:
    _complete, streamed = _vector_bodies(route, _one_call(route, given_id))
    calls = _received(route, "streamed", None, streamed)

    assert len(calls) == 1
    minted = _model_id(route, calls[0])
    sent_calls, sent_results = _sent_ids(route, _replayed(route, calls))
    assert sent_calls == [minted]
    assert sent_results == [minted]
