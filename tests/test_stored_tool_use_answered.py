"""On Anthropic a stored tool_use no call holds must be answered in its step.

A stored tool_use that holds none of its turn's calls is sent as stored only
when the user turn straight after it answers it by id. One that nothing there
answers would send a call with no result, so it is refused with
``unreplayable_stored_content``, sending nothing, streamed or not.

Assertions read only the refusal code, the request count and the blocks sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

THINKING = {"type": "thinking", "thinking": "t", "signature": "sig"}


def tool_use(block_id: str, query: str = "a") -> dict[str, Any]:
    return {"type": "tool_use", "id": block_id, "name": "lookup", "input": {"q": query}}


def result(block_id: str) -> ToolResult:
    return ToolResult(block_id, "lookup", {}, "ok")


def sent_tool_blocks(body: dict[str, Any]) -> list[tuple[str, str]]:
    out = []
    for message in body["messages"]:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if block.get("type") in ("tool_use", "tool_result"):
                out.append((block["type"], block.get("id") or block.get("tool_use_id")))
    return out


@pytest.mark.parametrize("entry", ENTRIES)
def test_an_unheld_stored_tool_use_nothing_answers_is_refused(entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [], {"content_blocks": [THINKING, tool_use("toolu_s")]}),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("entry", ENTRIES)
def test_an_unheld_stored_tool_use_beside_a_held_call_and_unanswered_is_refused(
    entry: str,
) -> None:
    call = ToolCall("toolu_1", "lookup", {"q": "a"})
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "", [call], {"content_blocks": [tool_use("toolu_1"), tool_use("toolu_x", "x")]}
        ),
        ToolResultMessage([result("toolu_1")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("unreplayable_stored_content", 0)


@pytest.mark.parametrize("entry", ENTRIES)
def test_an_unheld_stored_tool_use_answered_only_in_a_later_turn_is_refused(entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [], {"content_blocks": [tool_use("toolu_s")]}),
        UserMessage("later"),
        ToolResultMessage([result("toolu_s")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert outcome.refused is not None and outcome.requests == 0


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_an_unheld_stored_tool_use_answered_in_the_next_user_turn_is_sent(
    entry: str,
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [], {"content_blocks": [THINKING, tool_use("toolu_s")]}),
        ToolResultMessage([result("toolu_s")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert outcome.refused is None and outcome.body is not None
    assert sent_tool_blocks(outcome.body) == [("tool_use", "toolu_s"), ("tool_result", "toolu_s")]


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_tool_use_before_the_last_fallback_is_never_sent_and_its_result_answers_nothing(
    entry: str,
) -> None:
    blocks = [tool_use("toolu_pre"), {"type": "fallback"}, {"type": "text", "text": "x"}]
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [], {"content_blocks": blocks}),
        ToolResultMessage([result("toolu_pre")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("unresolved_tool_result", 0)


# The code a switched turn holding a call of the declining model is refused with.
SWITCHED_TURN_REFUSAL = "unreplayable_stored_content"
FALLBACK = {"type": "fallback"}
TEXT = {"type": "text", "text": "x"}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "blocks",
    [
        pytest.param([THINKING, FALLBACK, TEXT], id="no-tool_use-stored"),
        pytest.param(
            [THINKING, tool_use("toolu_1"), FALLBACK, TEXT, tool_use("toolu_2", "b")],
            id="both-stored-where-they-arrived",
        ),
        pytest.param(
            [THINKING, FALLBACK, TEXT, tool_use("toolu_2", "b")], id="only-the-serving-call-stored"
        ),
    ],
)
def test_a_switched_turn_given_with_both_calls_and_both_results_is_never_sent(
    entry: str, blocks: list[dict[str, Any]]
) -> None:
    calls = [ToolCall("toolu_1", "lookup", {"q": "a"}), ToolCall("toolu_2", "lookup", {"q": "b"})]
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("x", calls, {"content_blocks": blocks}),
        ToolResultMessage([result("toolu_1"), result("toolu_2")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.body, outcome.requests) == (None, 0)
    assert outcome.refused == SWITCHED_TURN_REFUSAL


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_switched_turn_whose_calls_no_block_holds_is_never_sent_when_nothing_answers_them(
    entry: str,
) -> None:
    calls = [ToolCall("toolu_1", "lookup", {"q": "a"}), ToolCall("toolu_2", "lookup", {"q": "b"})]
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("x", calls, {"content_blocks": [THINKING, FALLBACK, TEXT]}),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.body) == (SWITCHED_TURN_REFUSAL, None)


@pytest.mark.parametrize("entry", ENTRIES)
def test_control_a_stored_tool_use_reusing_a_step_call_id_is_refused(entry: str) -> None:
    call = ToolCall("toolu_1", "lookup", {"q": "a"})
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "", [call], {"content_blocks": [tool_use("toolu_1"), tool_use("toolu_1", "b")]}
        ),
        ToolResultMessage([result("toolu_1")]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages, entry=entry)
    assert (outcome.refused, outcome.requests) == ("duplicate_tool_call_id", 0)


_MISSING = object()
MALFORMED_INPUTS = [
    pytest.param(_MISSING, id="missing"),
    pytest.param(None, id="null"),
    pytest.param('{"q":"a"}', id="a-string"),
    pytest.param("{not json", id="unparseable-text"),
    pytest.param(5, id="a-number"),
    pytest.param(True, id="a-bool"),
    pytest.param([1], id="an-array"),
]


def _answered_unheld(stored_input: Any) -> list[Message]:
    block: dict[str, Any] = {"type": "tool_use", "id": "toolu_s", "name": "lookup"}
    if stored_input is not _MISSING:
        block["input"] = stored_input
    return [
        UserMessage("q"),
        AssistantMessage("", [], {"content_blocks": [block]}),
        ToolResultMessage([result("toolu_s")]),
        UserMessage("e"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("stored_input", MALFORMED_INPUTS)
def test_an_answered_unheld_stored_tool_use_whose_input_is_not_an_object_is_refused(
    entry: str, stored_input: Any
) -> None:
    outcome = send("anthropic", _answered_unheld(stored_input), entry=entry)
    assert (outcome.refused, outcome.requests) == ("unreplayable_stored_content", 0)


def _sent_tool_use(body: dict[str, Any]) -> dict[str, Any]:
    (block,) = [
        block
        for message in body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_use"
    ]
    return {key: value for key, value in block.items() if key != "cache_control"}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "stored_input", [{}, {"q": "a", "n": [1, {"k": None}]}], ids=["empty", "nested"]
)
def test_an_answered_unheld_stored_tool_use_with_an_object_input_is_sent_as_stored(
    entry: str, stored_input: dict[str, Any]
) -> None:
    outcome = send("anthropic", _answered_unheld(stored_input), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert _sent_tool_use(outcome.body) == {
        "type": "tool_use",
        "id": "toolu_s",
        "name": "lookup",
        "input": stored_input,
    }
