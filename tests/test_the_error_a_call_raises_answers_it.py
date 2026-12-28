"""The text of the error a tool call raises, sent back as that call's result.

An app that hands on ``str(error)`` has answered the call: it then goes with no
arguments beside that text. Each accepted text is an entry of its own in the
published table and is matched byte for byte, so the same text with its last
character removed being an entry does not make it one.

The texts are spelled here, not read from the code under test. Except for the
two rows on the table, assertions read only the refusal code, the request count
and the request sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.replay_wire import ROUTES, send
from tests.reply_fakes import Server, streamed
from tests.stream_fakes import ev
from tests.test_answers_that_record_an_arguments_error import sent

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.streaming.events import ToolCallEvent
from prism.value_objects.messages import message_from_dict

NOT_JSON = "Tool call arguments for tool {name} are not valid JSON."
NOT_AN_OBJECT = "Tool call arguments for tool {name} are not a JSON object."
#: The arguments a model sent, and the text of the error they raise.
CASES = [
    pytest.param('{"to":', NOT_JSON, id="not-valid-json"),
    pytest.param("[1]", NOT_AN_OBJECT, id="not-an-object"),
]
HELD = ["live", "stored"]
FINISH = {"anthropic": "tool_use", "chat_completions": "tool_calls", "mistral": "tool_calls"}


def stream(route: str, arguments: str) -> list[str]:
    if route != "openai":
        return streamed(route, [("call_a", arguments)], FINISH[route])
    item = {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "lookup"}
    done = {**item, "arguments": arguments}
    return [
        ev({"type": "response.output_item.done", "output_index": 0, "item": done}),
        ev(
            {
                "type": "response.completed",
                "response": {"id": "r1", "status": "completed", "output": [done]},
            }
        ),
    ]


def received(route: str, arguments: str) -> tuple[ToolCall, str]:
    """The call a stream gave, and the text of the error reading its arguments raises."""
    provider = "openai" if route == "chat_completions" else route
    config: dict[str, Any] = {"api_key": "k", "stream_transport": Server(stream(route, arguments))}
    if route == "chat_completions":
        config |= {"api_format": "chat_completions", "url": "https://llm.example.test/v1"}
    pending = Prism.text().using(provider, "m", config).with_prompt("q")
    [call] = [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    assert call is not None and call.id == "call_a"
    with pytest.raises(PrismError) as raised:
        call.decoded_arguments()
    return call, str(raised.value)


def answered(route: str, held: str, arguments: str, answer: str | None = None) -> Any:
    """The next request, once the call is answered with ``answer`` or its own error's text."""
    call, error = received(route, arguments)
    text = error if answer is None else answer
    turn = [
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult(call.id, call.name, {}, text, call.result_id)]),
    ]
    if held == "stored":
        turn = [message_from_dict(json.loads(json.dumps(m.to_dict()))) for m in turn]
    return send(route, [UserMessage("q"), *turn])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("held", HELD)
@pytest.mark.parametrize(("arguments", "text"), CASES)
def test_the_call_answered_with_its_own_error_goes_with_no_arguments(
    arguments: str, text: str, held: str, route: str
) -> None:
    outcome = answered(route, held, arguments)
    assert sent(route, outcome) == ([{}], [text.replace("{name}", "lookup")])


OTHER_ANSWERS = [
    pytest.param(NOT_JSON.replace("{name}", "search"), id="another-tools-name"),
    pytest.param(NOT_JSON.replace("{name}", "lookup") + ".", id="one-character-more"),
    pytest.param("mail ok", id="an-ordinary-answer"),
]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("held", HELD)
@pytest.mark.parametrize("answer", OTHER_ANSWERS)
def test_so_it_goes_with_any_other_answer(answer: str, held: str, route: str) -> None:
    outcome = answered(route, held, '{"to":', answer)
    assert sent(route, outcome) == ([{}], [answer])
