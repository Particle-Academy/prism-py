"""On Anthropic a result that stands after a user message goes out beside its call.

A tool result answers its call only in the turn directly after it. The user's
messages keep their text and their order, and stand after the result. A result
is never moved past an assistant message, nor when its call has another one.

Assertions read only the refusal, the body sent, and the messages given.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.media_file import Image
from prism.value_objects.messages import Message

ASK, WAIT, HURRY, NEXT = (UserMessage(text) for text in ("ask", " wait  ", "hurry", "next"))


def calls(*ids: str) -> AssistantMessage:
    return AssistantMessage("", [ToolCall(each, "pay", {"of": each}) for each in ids])


def results(*ids: str, text: str = "paid") -> ToolResultMessage:
    return ToolResultMessage([ToolResult(each, "pay", {}, f"{text} {each}") for each in ids])


def said(body: dict[str, Any]) -> list[str]:
    """Every text, call and result of the body in order."""
    out = []
    for item in wire_messages("anthropic", body):
        for block in item["content"]:
            if block["type"] == "text":
                out.append(block["text"])
            elif block["type"] == "tool_use":
                out.append(f"call {block['id']}")
            elif block["type"] == "tool_result":
                out.append(f"result {block['tool_use_id']}: {block['content']}")
    return out


SENT: dict[str, tuple[list[Message], list[str]]] = {
    "one message between": (
        [calls("a"), WAIT, results("a")],
        ["call a", "result a: paid a", " wait  "],
    ),
    "two messages between": (
        [calls("a"), WAIT, HURRY, results("a")],
        ["call a", "result a: paid a", " wait  ", "hurry"],
    ),
    "one of two calls answered late": (
        [calls("a", "b"), results("a"), WAIT, results("b")],
        ["call a", "call b", "result a: paid a", "result b: paid b", " wait  "],
    ),
    "both answered late, apart": (
        [calls("a", "b"), WAIT, results("b"), HURRY, results("a")],
        ["call a", "call b", "result b: paid b", "result a: paid a", " wait  ", "hurry"],
    ),
    "the id used again after it": (
        [calls("a"), WAIT, results("a"), calls("a"), results("a", text="again")],
        ["call a", "result a: paid a", " wait  ", "call a", "result a: again a"],
    ),
    "its second use answered late": (
        [calls("a"), results("a"), calls("a"), WAIT, results("a", text="again")],
        ["call a", "result a: paid a", "call a", "result a: again a", " wait  "],
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("held", "sent"), SENT.values(), ids=SENT)
def test_it_goes_out_beside_its_call(held: list[Message], sent: list[str], entry: str) -> None:
    chat = [ASK, *held, NEXT]
    before = deepcopy(chat)
    outcome = send("anthropic", chat, entry=entry)
    assert outcome.body is not None, outcome.refused
    assert said(outcome.body) == ["ask", *sent, "next"]
    assert chat == before


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_users_picture_stays_with_its_text(entry: str) -> None:
    shown = UserMessage("look", [Image.from_raw_content(b"png", "image/png")])
    late = send("anthropic", [ASK, calls("a"), shown, results("a"), NEXT], entry=entry)
    direct = send("anthropic", [ASK, calls("a"), results("a"), shown, NEXT], entry=entry)
    assert late.refused is None
    assert late.raw == direct.raw


REFUSED: dict[str, tuple[list[Message], str]] = {
    "two results, one of them late": (
        [calls("a"), results("a"), WAIT, results("a", text="again")],
        "duplicate_tool_call_id",
    ),
    "two late results": (
        [calls("a"), WAIT, results("a"), results("a", text="again")],
        "duplicate_tool_call_id",
    ),
    "a late result of an id used twice in the turn": (
        [calls("a", "a"), WAIT, results("a")],
        "duplicate_tool_call_id",
    ),
    "a late result after the id was used again": (
        [calls("a"), WAIT, calls("a"), HURRY, results("a")],
        "duplicate_tool_call_id",
    ),
    "past a later call": (
        [calls("a", "c"), results("c"), calls("b"), results("b"), WAIT, results("a")],
        "unresolved_tool_result",
    ),
    "past a later call, beside its result": (
        [calls("a"), calls("b"), WAIT, results("a", "b")],
        "unresolved_tool_result",
    ),
    "past an assistant's text": (
        [calls("a"), WAIT, AssistantMessage("well"), HURRY, results("a")],
        "unresolved_tool_result",
    ),
    "a late result of no call": (
        [calls("a"), results("a"), WAIT, results("z")],
        "unresolved_tool_result",
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(("held", "code"), REFUSED.values(), ids=REFUSED)
def test_any_other_late_result_is_refused(held: list[Message], code: str, entry: str) -> None:
    outcome = send("anthropic", [ASK, *held, NEXT], entry=entry)
    assert (outcome.refused, outcome.requests) == (code, 0)
