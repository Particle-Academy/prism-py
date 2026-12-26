"""OpenAI Responses pairs a result with its call by call_id.

The call_id is the result id, else the id. An id that is empty, or made only
of the invisible codepoints an empty id is read by, is never a pairing key and
is never sent: not as a function_call item id, and not as the id of any other
stored item. A conversation whose server omits the function_call item id keeps
working from its second step on. On a call a host builds, a reasoning id that
is not a string adds no reasoning item, and nothing raises.

Assertions read only the refusal code, the request count and the items sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, Outcome, send

from prism import AssistantMessage, Prism, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.http import HttpRequest, HttpResponse
from prism.value_objects.messages import Message

INVISIBLE = [
    0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
    0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
]  # fmt: skip
INVISIBLE_IDS = [pytest.param(chr(cp), id=f"U+{cp:04X}") for cp in INVISIBLE]
EMPTY_IDS = [pytest.param("", id="empty"), *INVISIBLE_IDS]


def user(text: str = "q") -> UserMessage:
    return UserMessage(text)


def fc(call_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "type": "function_call",
        **extra,
        "call_id": call_id,
        "name": "lookup",
        "arguments": '{"q":"a"}',
    }


def out(call_id: str, output: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def items(outcome: Outcome) -> list[Any]:
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    return [item for item in outcome.body["input"] if "type" in item]


def two_steps(call_id: str, stored: Any = None) -> list[Message]:
    messages: list[Message] = [user()]
    for n in (1, 2):
        key = f"call_{n}"
        item = stored(key) if stored is not None else None
        messages += [
            AssistantMessage(
                "",
                [ToolCall(call_id, "lookup", {"q": "a"}, key)],
                {} if item is None else {"output_items": [item]},
            ),
            ToolResultMessage([ToolResult(call_id, "lookup", {}, f"r{n}", key)]),
        ]
        messages.append(user("m" if n == 1 else "e"))
    return messages


EXPECTED_TWO_STEPS = [fc("call_1"), out("call_1", "r1"), fc("call_2"), out("call_2", "r2")]


# ---------------------------------------------------------------------------
# An empty id is no pairing key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
def test_two_steps_whose_calls_and_results_have_an_empty_id_are_sent_under_their_call_ids(
    entry: str,
) -> None:
    assert items(send("openai", two_steps(""), entry=entry)) == EXPECTED_TWO_STEPS


@pytest.mark.parametrize("call_id", INVISIBLE_IDS)
def test_two_steps_whose_calls_and_results_have_an_invisible_only_id_are_sent_under_their_call_ids(
    call_id: str,
) -> None:
    assert items(send("openai", two_steps(call_id))) == EXPECTED_TWO_STEPS


@pytest.mark.parametrize(
    "item_id", [pytest.param("", id="empty"), pytest.param("\u200b", id="U+200B")]
)
def test_stored_function_calls_with_an_empty_item_id_are_sent_without_it(item_id: str) -> None:
    outcome = send("openai", two_steps("", lambda key: fc(key, id=item_id)))
    assert items(outcome) == EXPECTED_TWO_STEPS


def test_stored_function_calls_with_item_ids_are_sent_with_them() -> None:
    outcome = send("openai", two_steps("", lambda key: fc(key, id=f"fc_{key}")))
    assert items(outcome) == [
        fc("call_1", id="fc_call_1"),
        out("call_1", "r1"),
        fc("call_2", id="fc_call_2"),
        out("call_2", "r2"),
    ]


class _Reply:
    def __init__(self, call_id: str) -> None:
        self.body = (
            '{"id":"resp","model":"m","status":"completed","output":[{"type":"function_call",'
            f'"call_id":"{call_id}","name":"lookup","arguments":"{{\\"q\\":\\"a\\"}}"}}],'
            '"usage":{"input_tokens":1,"output_tokens":1}}'
        )

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=self.body.encode("utf-8"))


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_conversation_built_from_parsed_replies_with_no_item_id_keeps_working(
    entry: str,
) -> None:
    history: list[Message] = [user()]
    for n in (1, 2):
        response = (
            Prism.text()
            .using("openai", "m", {"api_key": "k", "transport": _Reply(f"call_{n}")})
            .with_messages(history)
            .as_text()
        )
        call = response.tool_calls[0]
        history = [
            *response.messages,
            ToolResultMessage([ToolResult(call.id, call.name, {}, f"r{n}", call.result_id)]),
            user(f"m{n}"),
        ]
    sent = [
        item
        for item in items(send("openai", history, entry=entry))
        if item.get("type") != "message"
    ]
    assert sent == EXPECTED_TWO_STEPS


def test_control_a_result_whose_own_id_names_another_call_is_refused() -> None:
    messages: list[Message] = [
        user(),
        AssistantMessage("", [ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")]),
        ToolResultMessage([ToolResult("fc_other", "lookup", {}, "r", "call_1")]),
        user("e"),
    ]
    outcome = send("openai", messages)
    assert (outcome.refused, outcome.requests) == ("unresolved_tool_result", 0)


def test_control_an_empty_id_result_with_no_result_id_is_refused() -> None:
    messages: list[Message] = [
        user(),
        AssistantMessage("", [ToolCall("", "lookup", {"q": "a"}, "call_1")]),
        ToolResultMessage([ToolResult("", "lookup", {}, "r")]),
        user("e"),
    ]
    outcome = send("openai", messages)
    assert (outcome.refused, outcome.requests) == ("invalid_tool_call_id", 0)


# ---------------------------------------------------------------------------
# An empty item id is never sent, on any item type
# ---------------------------------------------------------------------------


def message_item(**extra: Any) -> dict[str, Any]:
    return {
        "type": "message",
        **extra,
        "role": "assistant",
        "content": [{"type": "output_text", "text": "hi"}],
    }


def reasoning_item(**extra: Any) -> dict[str, Any]:
    return {"type": "reasoning", **extra, "summary": []}


def answered(call: ToolCall, stored: list[dict[str, Any]] | None = None) -> list[Message]:
    return [
        user(),
        AssistantMessage("", [call], {} if stored is None else {"output_items": stored}),
        ToolResultMessage([ToolResult("fc_1", "lookup", {}, "r1", "call_1")]),
        user("e"),
    ]


@pytest.mark.parametrize("item_id", EMPTY_IDS)
def test_a_stored_message_item_with_an_empty_id_is_sent_without_it(item_id: str) -> None:
    messages: list[Message] = [
        user(),
        AssistantMessage("hi", [], {"output_items": [message_item(id=item_id)]}),
        user("e"),
    ]
    assert items(send("openai", messages)) == [message_item()]


@pytest.mark.parametrize("item_id", EMPTY_IDS)
def test_a_stored_reasoning_item_with_an_empty_id_is_sent_without_it(item_id: str) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    outcome = send("openai", answered(call, [reasoning_item(id=item_id), fc("call_1", id="fc_1")]))
    assert items(outcome) == [reasoning_item(), fc("call_1", id="fc_1"), out("call_1", "r1")]


@pytest.mark.parametrize("item_id", EMPTY_IDS)
def test_a_stored_item_of_another_type_with_an_empty_id_is_sent_without_it(item_id: str) -> None:
    stored = {"type": "web_search_call", "id": item_id, "status": "completed"}
    messages: list[Message] = [
        user(),
        AssistantMessage("hi", [], {"output_items": [message_item(id="msg_1"), stored]}),
        user("e"),
    ]
    assert items(send("openai", messages)) == [
        message_item(id="msg_1"),
        {"type": "web_search_call", "status": "completed"},
    ]


@pytest.mark.parametrize("reasoning_id", EMPTY_IDS)
def test_a_call_whose_reasoning_id_is_empty_adds_no_reasoning_item(reasoning_id: str) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1", reasoning_id, [])
    assert items(send("openai", answered(call))) == [fc("call_1", id="fc_1"), out("call_1", "r1")]


def test_control_stored_message_and_reasoning_items_keep_their_ids() -> None:
    messages: list[Message] = [
        user(),
        AssistantMessage(
            "hi", [], {"output_items": [reasoning_item(id="rs_1"), message_item(id="msg_1")]}
        ),
        user("e"),
    ]
    assert items(send("openai", messages)) == [reasoning_item(id="rs_1"), message_item(id="msg_1")]


def test_control_a_reasoning_id_adds_its_item() -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1", "rs_2", [])
    assert items(send("openai", answered(call))) == [
        {"type": "reasoning", "id": "rs_2", "summary": []},
        fc("call_1", id="fc_1"),
        out("call_1", "r1"),
    ]


# ---------------------------------------------------------------------------
# A host-built call with a non-string id field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [5, None, {"id": "rs_1"}, ["rs_1"], True],
    ids=["number", "null", "object", "list", "bool"],
)
def test_a_non_string_reasoning_id_adds_no_reasoning_item_and_nothing_raises(value: Any) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1", value, [])
    assert items(send("openai", answered(call))) == [fc("call_1", id="fc_1"), out("call_1", "r1")]
