"""On OpenAI Responses a stored call with one of its two ids missing still goes with its result.

A call has an item id and a call_id, and a server may leave either out. A stored
call with no item id is paired by its call_id. A stored call with no call_id is
sent under the id it was stored with, and so is its result. With neither id a
call is refused. The other formats have one id, and are sent such a call and its
result with an empty one.

The records are the ones version 0.12.0 stored. Assertions read only the body
sent and the refusal code.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send
from tests.test_an_id_used_again_in_a_later_step import pairs

from prism.value_objects.messages import message_from_dict

ABSENT = object()


def conversation(call_id: Any, result_id: str | None) -> list[Any]:
    """What 0.12.0 stored for one call and its result, with ``call_id`` as the call's own id."""
    call = {
        "id": call_id,
        "name": "lookup",
        "arguments": '{"q": "a"}',
        "result_id": result_id,
        "reasoning_id": None,
        "reasoning_summary": None,
    }
    result = {
        "tool_call_id": call_id,
        "tool_name": "lookup",
        "args": {},
        "result": "ok",
        "tool_call_result_id": result_id,
        "artifacts": [],
    }
    if call_id is ABSENT:
        del call["id"], result["tool_call_id"]
    records: list[dict[str, Any]] = [
        {"type": "user", "content": "q", "additional_content": [], "additional_attributes": {}},
        {
            "type": "assistant",
            "content": "",
            "tool_calls": [call],
            "additional_content": {"reasoningSummaries": []},
            "tool_approval_requests": [],
        },
        {"type": "tool_result", "tool_results": [result], "tool_approval_responses": []},
    ]
    return [message_from_dict(record) for record in records]


def sent_items(body: dict[str, Any] | None) -> list[dict[str, Any]]:
    assert body is not None
    return [item for item in body["input"] if str(item.get("type")).startswith("function_call")]


def pair(call_id: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function_call",
            "call_id": call_id,
            "name": "lookup",
            "arguments": '{"q":"a"}',
        },
        {"type": "function_call_output", "call_id": call_id, "output": "ok"},
    ]


NO_ID = [
    pytest.param(None, id="null"),
    pytest.param(ABSENT, id="missing"),
    pytest.param("", id="empty"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("item_id", NO_ID)
def test_a_stored_call_with_no_item_id_is_paired_by_its_call_id(item_id: Any, entry: str) -> None:
    outcome = send("openai", conversation(item_id, "call_1"), entry=entry)
    assert outcome.refused is None, outcome.refused
    assert sent_items(outcome.body) == pair("call_1")


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_stored_call_with_no_call_id_is_sent_with_its_result_under_its_stored_id(
    entry: str,
) -> None:
    outcome = send("openai", conversation("fc_1", None), entry=entry)
    assert outcome.refused is None, outcome.refused
    assert sent_items(outcome.body) == pair("fc_1")


@pytest.mark.parametrize("route", ["openai", "anthropic", "chat_completions", "mistral"])
@pytest.mark.parametrize("call_id", NO_ID)
def test_control_a_stored_call_with_no_id_at_all(call_id: Any, route: str) -> None:
    outcome = send(route, conversation(call_id, None))
    if route != "openai":
        assert pairs(route, outcome) == [("call", "", {"q": "a"}), ("result", "", "ok")]
        return
    assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)
