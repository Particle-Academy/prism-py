"""The shared cases of how a reply's tool calls are put together.

The fixture is the same file in every language of the ecosystem, checked here
by its hash. Assertions read only the calls and the error an app gets.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from tests.reply_fakes import UNUSABLE, Server, answer, read
from tests.stream_fakes import ROUTES

from prism import Prism, ToolCall
from prism.streaming.events import ErrorEvent, ToolCallEvent

FIXTURE = Path(__file__).parent / "fixtures" / "streamed-calls.json"
SHA256 = "93d4108bab53212283a71b5e256200f2c8fe15f351878ed9dfd8fb0f087bf870"
CASES = [
    pytest.param(kind, case, id=f"{kind}: {case['name']}")
    for case in json.loads(FIXTURE.read_bytes())["cases"]
    for kind in case["formats"]
]


def test_the_fixture_is_the_shared_file() -> None:
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == SHA256


def reply(kind: str, body: str) -> tuple[list[ToolCall | None], list[str]]:
    if kind == "anthropic_whole":
        return list(answer("anthropic", body).tool_calls), []
    provider, model, extra = ROUTES[kind]
    config = {"api_key": "k", "stream_transport": Server([body]), **extra}
    events = list(Prism.text().using(provider, model, config).with_prompt("p").as_stream())
    calls = [event.tool_call for event in events if isinstance(event, ToolCallEvent)]
    return calls, [event.code for event in events if isinstance(event, ErrorEvent)]


@pytest.mark.parametrize(("kind", "case"), CASES)
def test_a_reply_gives_the_calls_of_the_shared_case(kind: str, case: dict[str, Any]) -> None:
    calls, errors = reply(kind, case["body"])
    expected = case["expected"]
    wanted = expected.get("calls", [])
    # An id the case leaves open is one Prism makes.
    made = [at < len(wanted) and wanted[at]["id"] is None for at in range(len(calls))]
    got = [
        (None if own else call.id, call.name, read(call))
        for own, call in zip(made, calls, strict=True)
        if call is not None
    ]
    assert (got, errors) == (
        [
            (call["id"], call["name"], UNUSABLE if call.get("unusable") else call["arguments"])
            for call in wanted
        ],
        [expected["error"]] if "error" in expected else [],
    )
    ids = {call.id for call in calls if call is not None}
    assert "" not in ids and len(ids) == len(calls)
