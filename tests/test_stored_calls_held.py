"""On OpenAI Responses every stored function_call holds a call of its turn.

A stored function_call holds a call only when it IS that call (the same name
and canonical arguments). One that holds none of the turn's calls would send a
call the turn never made, so it is refused with
``unreplayable_stored_content``, answered or not, before anything is sent.

A call whose id is empty, or is its result id, names no provider item. A
stored item holds it under the item id it carries only when no other item of
the request carries that id (of any type, in any turn, sent or not) and no
other call of the request has it as its id or result id. A call answered in an
earlier turn does not count: its ids are free again. Otherwise the item holds
nothing and is refused as above.

Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

NO_ITEM = [
    pytest.param(ToolCall("call_2", "lookup", {"q": "b"}, "call_2"), id="its-id-is-its-result-id"),
    pytest.param(ToolCall("", "lookup", {"q": "b"}, "call_2"), id="its-id-is-empty"),
]


def user(text: str = "q") -> UserMessage:
    return UserMessage(text)


def answer(call: ToolCall) -> ToolResult:
    return ToolResult(call.id, call.name, {}, "ok", call.result_id)


def stored(item_id: str, call_id: str = "call_2", args: str = '{"q":"b"}') -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": item_id,
        "call_id": call_id,
        "name": "lookup",
        "arguments": args,
    }


def refused(messages: list[Message], entry: str = "text") -> tuple[str | None, int]:
    outcome = send("openai", messages, entry=entry)
    return outcome.refused, outcome.requests


def two_calls(second: ToolCall, items: list[dict[str, Any]]) -> list[Message]:
    first = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    return [
        user(),
        AssistantMessage("", [first, second], {"output_items": items}),
        ToolResultMessage([answer(first), answer(second)]),
        user("e"),
    ]


def turn(call: ToolCall, items: list[dict[str, Any]]) -> list[Message]:
    return [
        user(),
        AssistantMessage("", [call], {"output_items": items}),
        ToolResultMessage([answer(call)]),
        user("e"),
    ]


def earlier(items: list[dict[str, Any]]) -> list[Message]:
    call = ToolCall("fc_0", "lookup", {"q": "z"}, "call_0")
    return [
        user("first"),
        AssistantMessage(
            "", [call], {"output_items": [*items, stored("fc_0", "call_0", '{"q":"z"}')]}
        ),
        ToolResultMessage([answer(call)]),
    ]


# ---------------------------------------------------------------------------
# A stored function_call that holds no call of its turn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("answered", [True, False], ids=["answered", "unanswered"])
def test_a_stored_function_call_that_is_no_call_of_its_turn_is_refused(
    entry: str, answered: bool
) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    items = [stored("fc_1", "call_1", '{"q":"a"}'), stored("fc_9", "call_9", '{"q":"x"}')]
    messages: list[Message] = [user(), AssistantMessage("", [call], {"output_items": items})]
    results = [answer(call)]
    if answered:
        results.append(ToolResult("call_9", "lookup", {}, "ok", "call_9"))
    messages += [ToolResultMessage(results), user("e")]
    assert refused(messages, entry) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_stored_function_call_of_another_name_or_arguments_holds_nothing_and_is_refused(
    entry: str,
) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    assert refused(turn(call, [stored("fc_1", "call_1", '{"q":"other"}')]), entry) == (
        "unreplayable_stored_content",
        0,
    )


def test_a_stored_function_call_carrying_another_items_id_for_a_call_with_a_result_id_is_refused() -> (
    None
):
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    assert refused(turn(call, [stored("fc_2", "call_1", '{"q":"a"}')])) == (
        "unreplayable_stored_content",
        0,
    )


@pytest.mark.parametrize(
    ("item", "sent"),
    [
        pytest.param(
            stored("fc_1", "call_1", '{"q":"a"}'),
            stored("fc_1", "call_1", '{"q":"a"}'),
            id="own-item-id",
        ),
        pytest.param(
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": '{"q":"a"}',
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": '{"q":"a"}',
            },
            id="no-item-id",
        ),
        pytest.param(
            stored("", "call_1", '{"q":"a"}'),
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": '{"q":"a"}',
            },
            id="empty-item-id",
        ),
    ],
)
def test_control_a_stored_function_call_that_is_its_turns_call_is_sent_as_stored(
    item: dict[str, Any], sent: dict[str, Any]
) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    outcome = send("openai", turn(call, [item]))
    assert outcome.refused is None and outcome.body is not None
    assert wire_messages("openai", outcome.body)[1] == sent
    assert '"fc_1"' in outcome.raw or "id" not in sent


# ---------------------------------------------------------------------------
# A call that names no provider item
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_that_is_another_calls_id_holds_it_not(call: ToolCall) -> None:
    assert refused(two_calls(call, [stored("fc_1")])) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_that_is_another_calls_result_id_holds_it_not(call: ToolCall) -> None:
    assert refused(two_calls(call, [stored("call_1")])) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_another_stored_item_of_the_turn_carries_holds_it_not(call: ToolCall) -> None:
    items = [{"type": "reasoning", "id": "rs_1", "summary": []}, stored("rs_1")]
    assert refused(two_calls(call, items)) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_another_calls_stored_function_call_carries_holds_it_not(
    call: ToolCall,
) -> None:
    first = ToolCall("x", "lookup", {"q": "a"})
    messages: list[Message] = [
        user(),
        AssistantMessage(
            "",
            [first, call],
            {"output_items": [stored("fc_x", "x", '{"q":"a"}'), stored("fc_x")]},
        ),
        ToolResultMessage([answer(first), answer(call)]),
        user("e"),
    ]
    assert refused(messages) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_a_provider_run_item_of_the_turn_carries_holds_it_not(call: ToolCall) -> None:
    items = [{"type": "web_search_call", "id": "ws_1", "status": "completed"}, stored("ws_1")]
    assert refused(turn(call, items)) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_an_earlier_turns_reasoning_item_carries_holds_it_not(call: ToolCall) -> None:
    messages = earlier([{"type": "reasoning", "id": "rs_0", "summary": []}]) + turn(
        call, [stored("rs_0")]
    )
    assert refused(messages) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_an_earlier_turns_message_item_carries_holds_it_not(call: ToolCall) -> None:
    message_item = {
        "type": "message",
        "id": "msg_0",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "a"}],
    }
    messages = earlier([message_item]) + turn(call, [stored("msg_0")])
    assert refused(messages) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_that_was_the_call_id_of_an_answered_call_is_sent_as_stored(
    call: ToolCall, entry: str
) -> None:
    outcome = send("openai", earlier([]) + turn(call, [stored("call_0")]), entry=entry)
    assert outcome.refused is None and outcome.body is not None
    sent = wire_messages("openai", outcome.body)
    assert [m for m in sent if m.get("type") == "function_call"] == [
        stored("fc_0", "call_0", '{"q":"z"}'),
        stored("call_0"),
    ]
    outputs = [m["call_id"] for m in sent if m.get("type") == "function_call_output"]
    assert outputs == ["call_0", "call_2"]


@pytest.mark.parametrize("call", NO_ITEM)
def test_an_item_id_that_is_the_call_id_of_an_unanswered_call_is_refused(call: ToolCall) -> None:
    code, requests = refused(earlier([])[:-1] + turn(call, [stored("call_0")]))
    assert code is not None and requests == 0


@pytest.mark.parametrize("call", NO_ITEM)
def test_control_an_item_id_of_its_own_is_sent_as_stored(call: ToolCall) -> None:
    outcome = send("openai", two_calls(call, [stored("fc_own")]))
    assert outcome.refused is None and outcome.body is not None
    assert wire_messages("openai", outcome.body)[1] == stored("fc_own")


@pytest.mark.parametrize("call", NO_ITEM)
def test_control_an_item_id_of_its_own_beside_an_earlier_turn_is_sent_as_stored(
    call: ToolCall,
) -> None:
    messages = earlier([{"type": "reasoning", "id": "rs_0", "summary": []}]) + turn(
        call, [stored("fc_own")]
    )
    outcome = send("openai", messages)
    assert outcome.refused is None and outcome.body is not None
    assert stored("fc_own") in wire_messages("openai", outcome.body)
