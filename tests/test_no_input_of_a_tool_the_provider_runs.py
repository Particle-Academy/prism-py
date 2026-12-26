"""A stored block of a tool the provider ran goes back with the input it was given.

Given none, stored as "" or [], it goes back as an object that is empty. Anything
else that is not an object is refused, since the model never gave it.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages

from prism import AssistantMessage, UserMessage

KINDS = {"server_tool_use": "web_search_tool_result", "mcp_tool_use": "mcp_tool_result"}


def stored(kind: str, given: Any) -> list[dict[str, Any]]:
    return [
        {"type": kind, "id": "srvtoolu_1", "name": "look", "input": given},
        {"type": KINDS[kind], "tool_use_id": "srvtoolu_1", "content": []},
        {"type": "text", "text": "found"},
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("given", "sent"),
    [("", {}), ([], {}), ({}, {}), ({"q": ""}, {"q": ""})],
    ids=["empty-text", "empty-list", "empty-object", "an-object"],
)
def test_no_input_goes_back_as_an_empty_object(
    given: Any, sent: dict[str, Any], kind: str, entry: str
) -> None:
    blocks = stored(kind, given)
    turn = AssistantMessage("found", [], {"content_blocks": blocks})
    outcome = send("anthropic", [UserMessage("q"), turn, UserMessage("e")], entry=entry)
    assert outcome.body is not None, outcome.refused
    assert wire_messages("anthropic", outcome.body)[1]["content"] == stored(kind, sent)
    assert blocks == stored(kind, given)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("given", [" ", "0", "{}", ["a"], 0, False, None], ids=repr)
def test_other_input_that_is_no_object_is_refused(given: Any, kind: str, entry: str) -> None:
    turn = AssistantMessage("found", [], {"content_blocks": stored(kind, given)})
    outcome = send("anthropic", [UserMessage("q"), turn, UserMessage("e")], entry=entry)
    assert (outcome.refused, outcome.requests) == ("malformed_tool_call_arguments", 0)
