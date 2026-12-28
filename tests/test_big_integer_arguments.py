"""An integer in a call's arguments is sent with exactly the digits it was stored with.

Within the double range, no integer is ever rounded through a float, on any
format, whether the arguments were stored as text or as a mapping.

Assertions read only the bytes sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

INTEGERS = [
    pytest.param(2**53 + 1, id="2^53+1"),
    pytest.param(2**64, id="2^64"),
    pytest.param(-(2**63) - 1, id="-2^63-1"),
    pytest.param(10**308 + 1, id="10^308+1"),
]
ROUTES = ("anthropic", "openai", "chat_completions", "mistral")


def _turn(route: str, arguments: Any) -> list[Message]:
    result_id = "call_1" if route == "openai" else None
    return [
        UserMessage("q"),
        AssistantMessage("", [ToolCall("call_1", "lookup", arguments, result_id)]),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, "ok", result_id)]),
        UserMessage("e"),
    ]


@pytest.mark.parametrize("form", ["text", "mapping"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("number", INTEGERS)
def test_an_integer_argument_is_sent_with_its_exact_digits(
    route: str, form: str, number: int
) -> None:
    arguments: Any = f'{{"n":{number}}}' if form == "text" else {"n": number}
    outcome = send(route, _turn(route, arguments))
    assert outcome.refused is None, outcome.refused
    digits = str(number)
    # Anthropic carries the input as an object; the others carry the arguments
    # as a JSON string inside the body, so its quotes are escaped once.
    expected = f'"n":{digits}' if route == "anthropic" else f'\\"n\\":{digits}'
    assert expected in outcome.raw
