"""A streamed piece that carries another id than its call is not a piece of it.

Assertions read only the calls and the error codes an app gets from the stream.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.reply_fakes import Server, read
from tests.stream_fakes import ROUTES

from prism import Prism
from prism.streaming.events import ErrorEvent, ToolCallEvent

KINDS = ["chat_completions", "mistral"]


def chunk(pieces: list[dict[str, Any]]) -> str:
    delta = {"tool_calls": pieces}
    choice = {"index": 0, "delta": delta, "finish_reason": None}
    return "data: " + json.dumps({"id": "c", "model": "m", "choices": [choice]}) + "\n\n"


END = (
    "data: "
    + json.dumps(
        {
            "id": "c",
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
    )
    + "\n\ndata: [DONE]\n\n"
)


def piece(
    index: int | None, call_id: str | None, name: str | None, arguments: str
) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "function", "function": {"arguments": arguments}}
    if index is not None:
        out["index"] = index
    if call_id is not None:
        out["id"] = call_id
    if name is not None:
        out["function"]["name"] = name
    return out


def reply(kind: str, chunks: list[list[dict[str, Any]]]) -> tuple[list[Any], list[str]]:
    provider, model, extra = ROUTES[kind]
    body = "".join(chunk(pieces) for pieces in chunks) + END
    config = {"api_key": "k", "stream_transport": Server([body]), **extra}
    events = list(Prism.text().using(provider, model, config).with_prompt("p").as_stream())
    calls = [
        (event.tool_call.id, event.tool_call.name, read(event.tool_call))
        for event in events
        if isinstance(event, ToolCallEvent) and event.tool_call is not None
    ]
    return calls, [event.code for event in events if isinstance(event, ErrorEvent)]


REFUSED = [
    pytest.param(
        [[piece(0, "call_a", "pay", "")], [piece(0, "call_b", None, '{"to":"Bob"}')]],
        id="empty arguments, then another id at the same index",
    ),
    pytest.param(
        [[piece(0, "call_a", "pay", '{"to":')], [piece(0, "call_b", None, '"Bob"}')]],
        id="the same index, part of the arguments, then another id with the rest",
    ),
    pytest.param(
        [
            [piece(0, "call_a", "pay", "")],
            [piece(0, "call_b", None, '{"to":')],
            [piece(0, None, None, '"Bob"}')],
        ],
        id="the same index, another id, then a piece with no id",
    ),
    pytest.param(
        [
            [piece(0, "call_a", "pay", '{"to":')],
            [piece(0, "call_b", None, '"Bob"}')],
            [piece(0, "call_c", None, "")],
        ],
        id="the same index, a new id with every piece",
    ),
    pytest.param(
        [[piece(None, "call_a", "pay", "")], [piece(None, "call_b", None, '{"to":"Bob"}')]],
        id="no index, empty arguments, then another id",
    ),
    pytest.param(
        [[piece(0, None, "pay", "")], [piece(0, "call_b", None, '{"to":"Bob"}')]],
        id="the same index, a first piece with no id, then a piece with an id",
    ),
    pytest.param(
        [[piece(0, "\u200b", "pay", '{"to":')], [piece(0, "call_b", None, '"Bob"}')]],
        id="the same index, a first piece with an invisible id, then a piece with an id",
    ),
]

KEPT = [
    pytest.param(
        [[piece(0, "call_a", "pay", '{"to":')], [piece(0, "call_a", None, '"Bob"}')]],
        [("call_a", "pay", {"to": "Bob"})],
        id="the same index and the same id",
    ),
    pytest.param(
        [[piece(0, "call_a", "pay", '{"to":')], [piece(0, None, None, '"Bob"}')]],
        [("call_a", "pay", {"to": "Bob"})],
        id="the same index and no id",
    ),
    pytest.param(
        [[piece(None, "call_a", "pay", '{"to":')], [piece(None, "call_a", None, '"Bob"}')]],
        [("call_a", "pay", {"to": "Bob"})],
        id="no index and the same id",
    ),
    pytest.param(
        [[piece(0, "call_a", "pay", '{"to":"Ann"}')], [piece(1, "call_b", "mail", '{"to":"Bob"}')]],
        [("call_a", "pay", {"to": "Ann"}), ("call_b", "mail", {"to": "Bob"})],
        id="another index and another id",
    ),
    pytest.param(
        [[piece(0, "call_a", "pay", '{"to":')], [piece(0, "\u200b", None, '"Bob"}')]],
        [("call_a", "pay", {"to": "Bob"})],
        id="the same index, then a piece with an invisible id",
    ),
]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("chunks", REFUSED)
def test_a_piece_with_another_id_fails_the_stream(
    kind: str, chunks: list[list[dict[str, Any]]]
) -> None:
    assert reply(kind, chunks) == ([], ["stream_decode_error"])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("chunks", "calls"), KEPT)
def test_a_piece_with_its_call_id_or_none_continues_it(
    kind: str, chunks: list[list[dict[str, Any]]], calls: list[Any]
) -> None:
    assert reply(kind, chunks) == (calls, [])
