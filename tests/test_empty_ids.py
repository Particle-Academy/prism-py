"""An empty id that could pair nothing is refused with ``invalid_tool_call_id``.

This holds on Anthropic and OpenAI Responses, before anything is sent. Chat
Completions and Mistral are sent the ids of a stored conversation as they are.

An id is EMPTY when it is the empty string or is made only of the thirty
codepoints below, one vector each. A call and its result that both have one of
those codepoints go out as stored, and on Anthropic also the one call with no
id at all. An empty id pairs nothing on a result that no call goes with, and on
a stored function_call or tool_use that holds no call. A provider-run tool use
and its result keep one of those codepoints, and are refused with no id at all.
Any other id is compared exactly as given, never stripped. A
``previous_response_id`` made only of these codepoints continues no stored
response, and a stored Responses item id made only of them is no item id.

Assertions read only the refusal code, the request count and the body sent.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, Outcome, send
from tests.test_an_id_used_again_in_a_later_step import refused_or_as_stored

from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message

INVISIBLE = [
    0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
    0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
]  # fmt: skip
# Just outside the set: visible to no one either, but not in it.
OUTSIDE = [0x00AD, 0x180E, 0x200E, 0x200F, 0x2060, 0x2061]
CHAT_SHAPED = ("anthropic", "chat_completions", "mistral")


def label(codepoint: int) -> str:
    return f"U+{codepoint:04X}"


def user(text: str = "q") -> UserMessage:
    return UserMessage(text)


def answered(id_: str) -> list[Message]:
    return [
        user(),
        AssistantMessage("", [ToolCall(id_, "lookup", {"q": "a"})]),
        ToolResultMessage([ToolResult(id_, "lookup", {}, "r")]),
        user("e"),
    ]


def invalid(outcome: Outcome) -> bool:
    return outcome.refused == "invalid_tool_call_id" and outcome.requests == 0


def sent_keys(route: str, body: dict[str, Any]) -> list[Any]:
    """Every call key and result key the body carries, as sent."""
    keys: list[Any] = []
    if route == "openai":
        for item in body["input"]:
            if item.get("type") in ("function_call", "function_call_output"):
                keys.append(item.get("call_id"))
        return keys
    for message in body["messages"]:
        if route == "anthropic":
            content = message.get("content")
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_use":
                    keys.append(block.get("id"))
                if block.get("type") == "tool_result":
                    keys.append(block.get("tool_use_id"))
        else:
            for call in message.get("tool_calls") or []:
                keys.append(call.get("id"))
            if message.get("role") == "tool":
                keys.append(message.get("tool_call_id"))
    return keys


# ---------------------------------------------------------------------------
# the empty string, by pairing key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", CHAT_SHAPED)
def test_the_one_call_with_an_empty_id_answered_is_sent(route: str, entry: str) -> None:
    outcome = send(route, answered(""), entry=entry)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert sent_keys(route, outcome.body) == ["", ""]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", CHAT_SHAPED)
def test_a_call_with_an_empty_id_unanswered_is_refused_or_sent_as_stored(
    route: str, entry: str
) -> None:
    messages = [user(), AssistantMessage("", [ToolCall("", "lookup", {"q": "a"})]), user("e")]
    refused_or_as_stored(route, entry, messages, "invalid_tool_call_id")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", CHAT_SHAPED)
def test_a_result_with_an_empty_id_is_refused_or_sent_as_stored(route: str, entry: str) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("x", "lookup", {"q": "x"})]),
        ToolResultMessage([ToolResult("x", "lookup", {}, "r"), ToolResult("", "lookup", {}, "r")]),
        user("e"),
    ]
    refused_or_as_stored(route, entry, messages, "invalid_tool_call_id")


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_call_whose_call_id_would_be_empty_is_refused(entry: str) -> None:
    messages = [user(), AssistantMessage("", [ToolCall("", "lookup", {"q": "a"})]), user("e")]
    assert invalid(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_result_with_an_empty_result_id_is_refused(entry: str) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("x", "lookup", {"q": "x"}, "call_x")]),
        ToolResultMessage([ToolResult("x", "lookup", {}, "r", "")]),
        user("e"),
    ]
    assert invalid(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_stored_function_call_with_an_empty_call_id_beside_its_call_is_refused(
    entry: str,
) -> None:
    stored = {
        "output_items": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "",
                "name": "lookup",
                "arguments": '{"q":"a"}',
            }
        ]
    }
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})], stored),
        ToolResultMessage([ToolResult("c1", "lookup", {}, "r")]),
        user("e"),
    ]
    assert invalid(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_a_stored_function_call_with_an_empty_call_id_holding_no_call_is_refused(
    entry: str,
) -> None:
    stored = {
        "output_items": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "",
                "name": "lookup",
                "arguments": "{}",
            }
        ]
    }
    assert invalid(
        send("openai", [user(), AssistantMessage("", [], stored), user("e")], entry=entry)
    )


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_an_empty_stored_call_id_is_refused_before_a_repeated_one(entry: str) -> None:
    shared = {
        "output_items": [
            {
                "type": "function_call",
                "id": "fc_a",
                "call_id": "k",
                "name": "lookup",
                "arguments": "{}",
            },
            {
                "type": "function_call",
                "id": "fc_b",
                "call_id": "k",
                "name": "lookup",
                "arguments": "{}",
            },
        ]
    }
    empty = {
        "output_items": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "",
                "name": "lookup",
                "arguments": "{}",
            }
        ]
    }
    messages = [
        user(),
        AssistantMessage("", [], shared),
        user("n"),
        AssistantMessage("", [], empty),
        user("e"),
    ]
    assert invalid(send("openai", messages, entry=entry))


@pytest.mark.parametrize("entry", ENTRIES)
def test_responses_control_a_call_with_an_empty_id_and_a_result_id_pairs_by_that_result_id(
    entry: str,
) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("", "lookup", {"q": "a"}, "call_1")]),
        ToolResultMessage([ToolResult("", "lookup", {}, "r", "call_1")]),
        user("e"),
    ]
    outcome = send("openai", messages, entry=entry)
    assert outcome.refused is None and outcome.body is not None
    items = outcome.body["input"]
    assert [i["call_id"] for i in items if i.get("type") == "function_call"] == ["call_1"]
    assert [i for i in items if i.get("type") == "function_call_output"] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "r"}
    ]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "assistant",
    [
        AssistantMessage("", [ToolCall("", "lookup", {"q": "a"}, "call_1")]),
        AssistantMessage("hi", []),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})]),
    ],
    ids=["beside-a-call-with-a-result-id", "answering-no-call", "beside-a-call-it-could-answer"],
)
def test_responses_a_result_with_an_empty_id_and_no_result_id_is_refused(
    entry: str, assistant: AssistantMessage
) -> None:
    messages = [
        user(),
        assistant,
        ToolResultMessage([ToolResult("", "lookup", {}, "r")]),
        user("e"),
    ]
    assert invalid(send("openai", messages, entry=entry))


# ---------------------------------------------------------------------------
# every invisible codepoint, alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_alone_it_is_sent_as_given_for_a_call_and_its_result(codepoint: int, route: str) -> None:
    outcome = send(route, answered(chr(codepoint)))
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert sent_keys(route, outcome.body) == [chr(codepoint), chr(codepoint)]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_alone_it_is_an_empty_id_for_a_result_beside_a_call(codepoint: int, route: str) -> None:
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {})]),
        ToolResultMessage(
            [ToolResult("c1", "lookup", {}, "r"), ToolResult(chr(codepoint), "lookup", {}, "r")]
        ),
        user("e"),
    ]
    refused_or_as_stored(route, "text", messages, "invalid_tool_call_id")


@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_responses_alone_it_is_a_call_id_only_for_a_call_that_has_it(codepoint: int) -> None:
    id_ = chr(codepoint)
    both = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {}, id_)]),
        ToolResultMessage([ToolResult("c1", "lookup", {}, "r", id_)]),
        user("e"),
    ]
    outcome = send("openai", both)
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert sent_keys("openai", outcome.body) == [id_, id_]
    result_only = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {}, "call_1")]),
        ToolResultMessage([ToolResult("c1", "lookup", {}, "r", id_)]),
        user("e"),
    ]
    assert invalid(send("openai", result_only))


@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_anthropic_alone_it_is_an_empty_stored_tool_use_id(codepoint: int) -> None:
    blocks = {
        "content_blocks": [
            {"type": "tool_use", "id": chr(codepoint), "name": "lookup", "input": {}}
        ]
    }
    assert invalid(send("anthropic", [user(), AssistantMessage("", [], blocks), user("e")]))


@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_anthropic_a_provider_run_tool_use_and_its_result_keep_it(codepoint: int) -> None:
    id_ = chr(codepoint)
    for use_id, result_id in ((id_, id_), (id_, "srvtoolu_1"), ("srvtoolu_1", id_)):
        blocks = {
            "content_blocks": [
                {"type": "server_tool_use", "id": use_id, "name": "web_search", "input": {}},
                {"type": "web_search_tool_result", "tool_use_id": result_id, "content": []},
                {"type": "text", "text": "x"},
            ]
        }
        outcome = send("anthropic", [user(), AssistantMessage("", [], blocks), user("e")])
        assert outcome.refused is None and outcome.body is not None, outcome.refused
        assert outcome.body["messages"][1]["content"] == blocks["content_blocks"]


@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_responses_alone_it_is_an_empty_stored_call_id(codepoint: int) -> None:
    stored = {
        "output_items": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": chr(codepoint),
                "name": "lookup",
                "arguments": "{}",
            }
        ]
    }
    assert invalid(send("openai", [user(), AssistantMessage("", [], stored), user("e")]))


@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_responses_a_stored_item_id_made_of_it_is_no_item_id(codepoint: int) -> None:
    stored = {
        "output_items": [
            {
                "type": "function_call",
                "id": chr(codepoint),
                "call_id": "c1",
                "name": "lookup",
                "arguments": '{"q":"a"}',
            }
        ]
    }
    messages = [
        user(),
        AssistantMessage("", [ToolCall("c1", "lookup", {"q": "a"})], stored),
        ToolResultMessage([ToolResult("c1", "lookup", {}, "r")]),
        user("e"),
    ]
    outcome = send("openai", messages)
    assert outcome.refused is None and outcome.body is not None
    calls = [item for item in outcome.body["input"] if item.get("type") == "function_call"]
    assert calls == [
        {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"q":"a"}'}
    ]


@pytest.mark.parametrize("codepoint", INVISIBLE, ids=label)
def test_responses_a_previous_response_id_made_of_it_continues_no_stored_response(
    codepoint: int,
) -> None:
    outcome = send(
        "openai",
        [ToolResultMessage([ToolResult("held", "lookup", {}, "r", "call_held")])],
        provider_options={"previous_response_id": chr(codepoint)},
    )
    assert outcome.refused == "unresolved_tool_result" and outcome.requests == 0


# ---------------------------------------------------------------------------
# provider-run tool uses and their results, on Anthropic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "blocks",
    [
        [
            {"type": "server_tool_use", "id": "", "name": "web_search", "input": {}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
        ],
        [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
            {"type": "web_search_tool_result", "tool_use_id": "", "content": []},
        ],
        [
            {"type": "server_tool_use", "id": "", "name": "web_search", "input": {}},
            {"type": "web_search_tool_result", "tool_use_id": "", "content": []},
        ],
        [
            {"type": "mcp_tool_use", "id": "", "name": "search", "server_name": "s", "input": {}},
            {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": []},
        ],
        [
            {"type": "server_tool_use", "id": "", "name": "web_search", "input": {}},
            {"type": "fallback"},
            {"type": "text", "text": "again"},
        ],
    ],
    ids=["server_tool_use-id", "its-result", "both", "mcp_tool_use-id", "ahead-of-a-fallback"],
)
def test_anthropic_a_provider_run_tool_use_or_its_result_with_an_empty_id_is_refused(
    blocks: list[dict[str, Any]],
) -> None:
    stored = {"content_blocks": [*blocks, {"type": "text", "text": "x"}]}
    assert invalid(send("anthropic", [user(), AssistantMessage("", [], stored), user("e")]))


# ---------------------------------------------------------------------------
# several invisible codepoints, and every other id
# ---------------------------------------------------------------------------

ALL_INVISIBLE = "".join(chr(codepoint) for codepoint in INVISIBLE)


@pytest.mark.parametrize("route", ROUTES)
def test_an_id_of_every_invisible_codepoint_is_sent_as_given(route: str) -> None:
    outcome = send(route, answered(ALL_INVISIBLE))
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    assert sent_keys(route, outcome.body) == [ALL_INVISIBLE, ALL_INVISIBLE]


def test_responses_a_previous_response_id_of_every_invisible_codepoint_continues_nothing() -> None:
    outcome = send(
        "openai",
        [ToolResultMessage([ToolResult("held", "lookup", {}, "r", "call_held")])],
        provider_options={"previous_response_id": ALL_INVISIBLE},
    )
    assert outcome.refused == "unresolved_tool_result" and outcome.requests == 0


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("codepoint", OUTSIDE, ids=label)
def test_any_other_codepoint_alone_is_an_id_sent_as_given(codepoint: int, route: str) -> None:
    outcome = send(route, answered(chr(codepoint)))
    assert outcome.refused is None and outcome.body is not None
    assert sent_keys(route, outcome.body) == [chr(codepoint), chr(codepoint)]


@pytest.mark.parametrize("route", ROUTES)
def test_an_id_with_invisible_codepoints_around_a_visible_one_is_not_stripped(route: str) -> None:
    id_ = " c1﻿"
    outcome = send(route, answered(id_))
    assert outcome.refused is None and outcome.body is not None
    assert sent_keys(route, outcome.body) == [id_, id_]


@pytest.mark.parametrize("route", ROUTES)
def test_a_padded_id_is_sent_unchanged_and_is_another_id(route: str) -> None:
    outcome = send(route, answered(" id "))
    assert outcome.refused is None and outcome.body is not None
    assert sent_keys(route, outcome.body) == [" id ", " id "]
    for other in ("id", " id", "id "):
        messages = [
            user(),
            AssistantMessage("", [ToolCall(" id ", "lookup", {"q": "a"})]),
            ToolResultMessage([ToolResult(other, "lookup", {}, "r")]),
            user("e"),
        ]
        refused_or_as_stored(route, "text", messages, "unresolved_tool_result")


def test_responses_a_previous_response_id_with_a_visible_codepoint_continues_it() -> None:
    outcome = send(
        "openai",
        [ToolResultMessage([ToolResult("held", "lookup", {}, "r", "call_held")])],
        provider_options={"previous_response_id": " r"},
    )
    assert outcome.refused is None and outcome.body is not None
    assert outcome.body["previous_response_id"] == " r"


def test_anthropic_control_a_provider_run_tool_use_with_a_visible_id_is_sent() -> None:
    stored = {
        "content_blocks": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
            {"type": "text", "text": "x"},
        ]
    }
    outcome = send("anthropic", [user(), AssistantMessage("", [], stored), user("e")])
    assert outcome.refused is None and outcome.body is not None
    assert "srvtoolu_1" in outcome.raw


# ---------------------------------------------------------------------------
# the pairing key of every wire format
# ---------------------------------------------------------------------------


def test_every_built_in_provider_is_classified_by_the_key_its_wire_format_pairs_by() -> None:
    from prism import registry
    from prism.providers.replay_guards import PAIRING_KEYS

    # A wire format that pairs results by tool NAME must be added to
    # PAIRING_KEYS as such, and its mapper must pair by that key under the same
    # empty-id rule: an empty or repeated id says nothing on such a wire.
    assert sorted(PAIRING_KEYS) == sorted(registry._BUILT_INS)
    assert all(keys and set(keys) <= {"id", "call_id"} for keys in PAIRING_KEYS.values())
