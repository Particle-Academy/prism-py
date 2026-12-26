"""A reply is read beside what the app stored.

An app may store an earlier turn with ``None`` in place of its calls: a turn
without calls. An app that reads a stored reply itself, beside messages that
cannot be sent, gets the refusal a request made of them would get.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from tests.replay_wire import send
from tests.two_replies import Seen, _whole, converse

from prism import AssistantMessage, PrismError, ToolCall, UserMessage
from prism.providers.anthropic.response import parse_text_response as parse_anthropic
from prism.providers.mistral.response import parse_text_response as parse_mistral
from prism.providers.openai.chat_completions import parse_chat_response
from prism.providers.openai.response import parse_text_response as parse_responses
from prism.text.request import Request
from prism.value_objects.messages import Message

PARSERS: dict[str, Callable[..., Any]] = {
    "anthropic": parse_anthropic,
    "responses": parse_responses,
    "chat": parse_chat_response,
    "mistral": parse_mistral,
}


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", list(PARSERS))
def test_a_reply_after_a_stored_turn_whose_calls_are_none_is_given(route: str, form: str) -> None:
    turn = AssistantMessage("hello", None)  # type: ignore[arg-type]
    history: list[Message] = [UserMessage("p"), turn, UserMessage("more")]
    seen = converse(route, form, history, "fc_00002", "call00002")
    sent = [("second", "call00002"), ("second done", "call00002")]
    assert seen == Seen(refused=[], ran=["second"], sent=sent), seen


@pytest.mark.parametrize("route", list(PARSERS))
def test_a_reply_beside_messages_with_another_fault_is_refused(route: str) -> None:
    unreadable = AssistantMessage("", [ToolCall("call00001", "first", '{"q":')])
    messages: list[Message] = [UserMessage("p"), unreadable, UserMessage("more")]
    name = {"responses": "openai", "chat": "chat_completions"}.get(route, route)
    assert send(name, messages).refused == "malformed_tool_call_arguments"
    body = _whole(route, "fc_00002", "call00002")
    with pytest.raises(PrismError) as refused:
        PARSERS[route](Request(model="m", messages=messages), body)
    assert refused.value.code == "malformed_tool_call_arguments"
