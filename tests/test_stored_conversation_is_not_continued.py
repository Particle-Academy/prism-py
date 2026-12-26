"""``conversation`` is not an option of OpenAI Responses here, so it continues nothing.

Only ``previous_response_id`` continues what the server holds. A request that
names a ``conversation`` is sent without it, and results whose calls the request
does not carry are refused, since the server would hold no call for them.
Assertions read only the body sent, or the refusal.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send

from prism import ToolResult, ToolResultMessage, UserMessage

OPTIONS: list[Any] = ["conv_1", {"id": "conv_1"}]
RESULT = ToolResultMessage([ToolResult("fc_1", "lookup", {}, "ok", tool_call_result_id="call_1")])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("value", OPTIONS, ids=["id", "object"])
def test_a_conversation_option_is_never_sent(value: Any, entry: str) -> None:
    outcome = send(
        "openai", [UserMessage("q")], entry=entry, provider_options={"conversation": value}
    )
    assert outcome.body is not None
    assert "conversation" not in outcome.raw and "conv_1" not in outcome.raw


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("value", OPTIONS, ids=["id", "object"])
def test_only_results_with_a_conversation_option_are_refused(value: Any, entry: str) -> None:
    outcome = send("openai", [RESULT], entry=entry, provider_options={"conversation": value})
    assert (outcome.refused, outcome.body) == ("unresolved_tool_result", None)
