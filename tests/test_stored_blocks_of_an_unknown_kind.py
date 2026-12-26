"""A stored Anthropic block of a kind that is not documented goes back as it came,
unless it could hold a call or a result, at any depth."""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages

from prism import AssistantMessage, UserMessage

KIND = "new_note"
USE = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "a"}}


def deep(value: Any, depth: int) -> Any:
    for _ in range(depth):
        value = [value]
    return value


COULD_HOLD_A_CALL = [
    pytest.param({"content": [USE]}, id="a-tool-use-inside"),
    pytest.param({"tool_use_id": "toolu_1"}, id="a-result"),
    pytest.param({"parts": {"one": {"id": "x", "name": "lookup"}}}, id="an-id-and-a-name"),
    pytest.param({"parts": [{"ID": "x", "Input": {}}]}, id="other-case"),
    pytest.param({"parts": [{"type": "function-call"}]}, id="another-word-for-a-call"),
    pytest.param({"parts": [{"\u0456d": "x"}]}, id="a-key-in-another-alphabet"),
    pytest.param({"parts": deep(USE, 2000)}, id="deeper-than-python-calls-go"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("held", COULD_HOLD_A_CALL)
def test_one_that_could_hold_a_call_is_refused(entry: str, held: dict[str, Any]) -> None:
    turn = AssistantMessage("t", [], {"content_blocks": [{"type": KIND, **held}]})
    seen = send("anthropic", [UserMessage("q"), turn, UserMessage("e")], entry=entry)
    assert (seen.refused, seen.requests) == ("unreplayable_stored_content", 0)


PASSES = [
    pytest.param({"type": KIND, "id": "x", "parts": [{"text": "gr\u00f6\u00dfe"}]}, id="unknown"),
    pytest.param(
        {"type": "text", "text": "t", "citations": [{"id": "x", "name": "n"}]}, id="documented"
    ),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("block", PASSES)
def test_control_any_other_goes_back_as_it_came(entry: str, block: dict[str, Any]) -> None:
    turn = AssistantMessage("t", [], {"content_blocks": [block]})
    seen = send("anthropic", [UserMessage("q"), turn, UserMessage("e")], entry=entry)
    assert seen.refused is None and seen.body is not None, seen.refused
    assert block in wire_messages("anthropic", seen.body)[1]["content"]
