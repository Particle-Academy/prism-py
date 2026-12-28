"""On OpenAI Responses a result id alone never names a call.

A result whose own id is empty, or made only of the invisible codepoints an
empty id is read by, names the calls whose id is empty too, and no other: it is
sent under its result id only when that is the call_id of one of them. A result
id is never matched against a call's own id: a result whose result id is the
call_id, or the own id, of a call its own id does not name is refused with
``unresolved_tool_result`` and nothing is sent. Two calls of one tool are drawn
so that a result put under the wrong one would still look plausible.

Assertions read only the refusal code, the request count and the items sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, Outcome, send

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

EMPTY_IDS = [
    pytest.param("", id="empty"),
    pytest.param("​", id="U+200B"),
    pytest.param(" ", id="U+0020"),
    pytest.param("﻿", id="U+FEFF"),
]

#: The other call, sent under call_id "c": by its own id, or by its result id.
OTHER = {
    "by-its-id": ToolCall("c", "g", {"q": "1"}),
    "by-its-result-id": ToolCall("fc_1", "g", {"q": "1"}, "c"),
}


def refused(outcome: Outcome) -> bool:
    return (outcome.refused, outcome.requests, outcome.body) == ("unresolved_tool_result", 0, None)


def sent_calls_and_outputs(outcome: Outcome) -> list[Any]:
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    return [
        (item["type"], item["call_id"], item.get("name"), item.get("arguments"), item.get("output"))
        for item in outcome.body["input"]
        if item.get("type") in ("function_call", "function_call_output")
    ]


def one_step(calls: list[ToolCall], result: ToolResult) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", calls),
        ToolResultMessage([result]),
        UserMessage("e"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_conversation_a_property_seed_found_is_refused(entry: str) -> None:
    # Seed 418917, conversation 18: the result of the call with an empty id
    # carries "c", the own id the other call of the same tool is sent under.
    messages = one_step(
        [ToolCall("", "g", {"q": "0.0.2"}, "fc_b"), ToolCall("c", "g", {"q": "0.1.1"})],
        ToolResult("", "g", {"q": "0.0.2"}, "res 18.0.0", "c"),
    )
    assert refused(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("first", ["own", "other"])
@pytest.mark.parametrize("other", list(OTHER), ids=list(OTHER))
@pytest.mark.parametrize("own", EMPTY_IDS)
def test_a_result_with_an_empty_id_naming_another_calls_call_id_is_refused(
    own: str, other: str, first: str, entry: str
) -> None:
    call0 = ToolCall(own, "g", {"q": "0"}, "call_0")
    calls = [call0, OTHER[other]] if first == "own" else [OTHER[other], call0]
    messages = one_step(calls, ToolResult(own, "g", {"q": "0"}, "r0", "c"))
    assert refused(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "other",
    [
        pytest.param(ToolCall("c", "g", {"q": "1"}), id="sent-under-its-own-id"),
        pytest.param(ToolCall("c", "g", {"q": "1"}, "call_9"), id="sent-under-another-result-id"),
    ],
)
@pytest.mark.parametrize(
    "own",
    [pytest.param("", id="own-id-empty"), pytest.param("x", id="own-id-x")],
)
def test_a_result_id_equal_to_another_calls_own_id_names_no_call(
    own: str, other: ToolCall, entry: str
) -> None:
    messages = one_step(
        [ToolCall(own, "g", {"q": "0"}, "call_0"), other],
        ToolResult(own, "g", {"q": "0"}, "r0", "c"),
    )
    assert refused(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("result_own", EMPTY_IDS)
@pytest.mark.parametrize(
    "call_own", [pytest.param("", id="call-empty"), pytest.param("​", id="call-U+200B")]
)
def test_control_a_result_with_an_empty_id_is_sent_under_a_call_with_an_empty_id(
    call_own: str, result_own: str, entry: str
) -> None:
    messages = one_step(
        [ToolCall("fc_1", "g", {"q": "1"}), ToolCall(call_own, "g", {"q": "0"}, "c")],
        ToolResult(result_own, "g", {"q": "0"}, "r0", "c"),
    )
    assert sent_calls_and_outputs(send("openai", messages, entry=entry)) == [
        ("function_call", "fc_1", "g", '{"q":"1"}', None),
        ("function_call", "c", "g", '{"q":"0"}', None),
        ("function_call_output", "c", None, None, "r0"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("own", [pytest.param("", id="empty"), pytest.param("\u200b", id="U+200B")])
def test_a_result_with_an_empty_id_naming_no_call_of_the_request_is_refused(
    own: str, entry: str
) -> None:
    messages: list[Message] = [ToolResultMessage([ToolResult(own, "g", {}, "r", "call_held")])]
    assert refused(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("own", [pytest.param("", id="empty"), pytest.param("\u200b", id="U+200B")])
def test_control_continuing_a_stored_response_it_is_sent_under_its_result_id(
    own: str, entry: str
) -> None:
    messages: list[Message] = [ToolResultMessage([ToolResult(own, "g", {}, "r", "call_held")])]
    outcome = send(
        "openai", messages, entry=entry, provider_options={"previous_response_id": "resp_0"}
    )
    assert outcome.refused is None and outcome.body is not None
    assert outcome.body["input"] == [
        {"type": "function_call_output", "call_id": "call_held", "output": "r"}
    ]
