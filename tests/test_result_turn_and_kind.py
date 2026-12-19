"""A result answers a call only within its own request turn, and only a call of its kind.

A tool result after a later user message is late, whether or not the call was
answered before it, and is refused with ``duplicate_tool_call_id`` on every
provider and path. Stored Anthropic blocks pair by kind: a provider-run call
(``server_tool_use``) and a client call (``tool_use``) sharing an id, or a
result block naming only a call of the other kind, cannot say which call a
result answers, and are refused the same way. Every assertion reads what was
sent, or the refusal raised before anything was.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects import Message


def _call(route: str) -> ToolCall:
    return ToolCall("c1", "probe", {"q": "a"}, "c1" if route == "openai" else None)


def _result(route: str, content: str) -> ToolResult:
    return ToolResult(
        "c1", "probe", {}, content, tool_call_result_id="c1" if route == "openai" else None
    )


def _answered_then_answered_again(route: str) -> list[Message]:
    return [
        UserMessage("go"),
        AssistantMessage("", tool_calls=[_call(route)]),
        ToolResultMessage([_result(route, "ok")]),
        UserMessage("next"),
        ToolResultMessage([_result(route, "late")]),
    ]


def _answered_after_the_user_spoke(route: str) -> list[Message]:
    return [
        UserMessage("go"),
        AssistantMessage("", tool_calls=[_call(route)]),
        UserMessage("never mind"),
        ToolResultMessage([_result(route, "late")]),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "history",
    [_answered_then_answered_again, _answered_after_the_user_spoke],
    ids=["answered-again", "answered-after-the-user-spoke"],
)
def test_a_result_after_a_later_user_message_is_late(route: str, entry: str, history: Any) -> None:
    outcome = send(route, history(route), entry=entry)

    assert outcome.refused == "duplicate_tool_call_id"
    assert outcome.requests == 0


def test_the_same_result_inside_its_own_turn_is_sent() -> None:
    for route in ROUTES:
        outcome = send(
            route,
            [
                UserMessage("go"),
                AssistantMessage("", tool_calls=[_call(route)]),
                ToolResultMessage([_result(route, "ok")]),
                UserMessage("next"),
            ],
        )
        assert outcome.refused is None


SERVER_CALL = {"type": "server_tool_use", "id": "x1", "name": "web_search", "input": {"q": "a"}}
SERVER_RESULT = {"type": "web_search_tool_result", "tool_use_id": "x1", "content": []}
CLIENT_CALL = {"type": "tool_use", "id": "x1", "name": "probe", "input": {"q": "a"}}


def _stored(blocks: list[dict[str, Any]]) -> list[Message]:
    return [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("x1", "probe", {"q": "a"})],
            additional_content={"content_blocks": [dict(block) for block in blocks]},
        ),
        ToolResultMessage([ToolResult("x1", "probe", {}, "ok")]),
        UserMessage("next"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "blocks",
    [
        [SERVER_CALL, SERVER_RESULT, CLIENT_CALL],
        [CLIENT_CALL, SERVER_CALL, SERVER_RESULT],
        [CLIENT_CALL, SERVER_RESULT],
    ],
    ids=[
        "server-call-before-client-call",
        "client-call-before-server-call",
        "server-result-naming-a-client-call",
    ],
)
def test_calls_of_two_kinds_under_one_id_are_refused(
    blocks: list[dict[str, Any]], entry: str
) -> None:
    outcome = send("anthropic", _stored(blocks), entry=entry)

    assert outcome.refused == "duplicate_tool_call_id"
    assert outcome.requests == 0


def test_a_client_call_and_a_server_call_under_their_own_ids_are_sent() -> None:
    server = {**SERVER_CALL, "id": "s1"}
    result = {**SERVER_RESULT, "tool_use_id": "s1"}
    outcome = send("anthropic", _stored([server, result, CLIENT_CALL]))

    assert outcome.refused is None
