"""A stored call whose arguments are not a JSON object goes with ``{}`` once it has a result.

What the result says does not matter. Without a result the conversation is
refused with ``malformed_tool_call_arguments`` and nothing is sent.

Assertions read only the refusal code, the request count, the stored record and
the arguments and answers sent.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, Outcome, send, wire_messages

from prism import AssistantMessage, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage
from prism.value_objects.messages import Message, message_from_dict

REFUSED = ("malformed_tool_call_arguments", 0)
NOT_JSON: Callable[[str], str] = "Tool call arguments for tool {} are not valid JSON".format
NOT_AN_OBJECT: Callable[[str], str] = "Tool call arguments for tool {} are not a JSON object".format
NOT_RUN: Callable[[str], str] = "Not run: the arguments for {} are not a JSON object.".format
TEXTS = [
    pytest.param(NOT_JSON, id="not-valid-json"),
    pytest.param(NOT_AN_OBJECT, id="not-an-object"),
    pytest.param(NOT_RUN, id="not-run"),
]
NOT_OBJECTS = [
    pytest.param("{bad", id="unparseable"),
    pytest.param("1", id="the-text-1"),
    pytest.param('"null"', id="null-in-quotes"),
    pytest.param(5, id="a-number"),
    pytest.param([1], id="a-list"),
]


def pair(route: str, n: int, name: str, arguments: Any, answer: Any) -> tuple[ToolCall, ToolResult]:
    result_id = f"call_{n}" if route == "openai" else None
    return (
        ToolCall(f"id_{n}", name, arguments, result_id),
        ToolResult(f"id_{n}", name, {}, answer, result_id),
    )


def turn(
    pairs: list[tuple[ToolCall, ToolResult]], stored: dict[str, Any] | None = None
) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", [call for call, _ in pairs], stored or {}),
        ToolResultMessage([result for _, result in pairs]),
        UserMessage("e"),
    ]


def sent(route: str, outcome: Outcome) -> tuple[list[Any], list[Any]]:
    """The arguments of every call and the content of every answer of the request."""
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    if route == "openai":
        items = outcome.body["input"]
        return (
            [json.loads(i["arguments"]) for i in items if i.get("type") == "function_call"],
            [i["output"] for i in items if i.get("type") == "function_call_output"],
        )
    messages = wire_messages(route, outcome.body)
    if route == "anthropic":
        blocks = [b for m in messages if isinstance(m["content"], list) for b in m["content"]]
        return (
            [b["input"] for b in blocks if b["type"] == "tool_use"],
            [b["content"] for b in blocks if b["type"] == "tool_result"],
        )
    calls = [call for m in messages for call in m.get("tool_calls") or []]
    return (
        [json.loads(call["function"]["arguments"]) for call in calls],
        [m["content"] for m in messages if m["role"] == "tool"],
    )


# ---------------------------------------------------------------------------
# An answer that records the error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("arguments", NOT_OBJECTS)
def test_a_call_answered_with_a_published_text_goes_with_no_arguments(
    arguments: Any, text: Callable[[str], str], route: str
) -> None:
    answer = text("lookup")
    outcome = send(route, turn([pair(route, 1, "lookup", arguments, answer)]))
    assert sent(route, outcome) == ([{}], [answer])


@pytest.mark.parametrize("entry", ["structured", "stream"])
@pytest.mark.parametrize("route", ROUTES)
def test_the_same_holds_for_structured_and_stream(route: str, entry: str) -> None:
    answer = NOT_JSON("lookup")
    outcome = send(route, turn([pair(route, 1, "lookup", "{bad", answer)]), entry=entry)
    assert sent(route, outcome) == ([{}], [answer])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("text", TEXTS[:2])
def test_one_period_may_follow_a_text_that_has_none(text: Callable[[str], str], route: str) -> None:
    answer = f"{text('lookup')}."
    outcome = send(route, turn([pair(route, 1, "lookup", "{bad", answer)]))
    assert sent(route, outcome) == ([{}], [answer])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("arguments", ["{bad", "[1]"], ids=["unparseable", "a-list"])
def test_the_message_of_the_error_a_call_raises_records_it(arguments: str, route: str) -> None:
    with pytest.raises(PrismError) as raised:
        ToolCall("id_1", "lookup", arguments).decoded_arguments()
    answer = str(raised.value)
    outcome = send(route, turn([pair(route, 1, "lookup", arguments, answer)]))
    assert sent(route, outcome) == ([{}], [answer])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name", ["a{name}b", "a\\1b"], ids=["the-placeholder", "a-group-number"])
def test_a_tool_name_is_matched_as_it_is_written(name: str, route: str) -> None:
    outcome = send(route, turn([pair(route, 1, name, "{bad", NOT_JSON(name))]))
    assert sent(route, outcome) == ([{}], [NOT_JSON(name)])


# ---------------------------------------------------------------------------
# Any other answer
# ---------------------------------------------------------------------------

OTHER_ANSWERS = [
    pytest.param(NOT_JSON("other"), id="another-tools-name"),
    pytest.param(NOT_AN_OBJECT("{name}"), id="the-placeholder"),
    pytest.param("Not run", id="a-bare-not-run"),
    pytest.param(f"{NOT_RUN('lookup')} ", id="a-trailing-space"),
    pytest.param(f"{NOT_RUN('lookup')}\n", id="a-trailing-newline"),
    pytest.param(f" {NOT_JSON('lookup')}", id="a-leading-space"),
    pytest.param(NOT_RUN("lookup")[:-1], id="its-own-period-missing"),
    pytest.param(f"{NOT_JSON('lookup')}..", id="two-periods"),
    pytest.param(f"{NOT_RUN('lookup')}.", id="a-second-period"),
    pytest.param(f"{NOT_JSON('lookup')}!", id="another-character"),
    pytest.param(NOT_AN_OBJECT("lookup").lower(), id="another-case"),
    pytest.param([NOT_JSON("lookup")], id="in-a-list"),
    pytest.param({"text": NOT_JSON("lookup")}, id="in-an-object"),
    pytest.param("r", id="an-ordinary-answer"),
    pytest.param("", id="an-empty-answer"),
]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("answer", OTHER_ANSWERS)
def test_a_call_answered_with_anything_else_goes_with_no_arguments(answer: Any, route: str) -> None:
    outcome = send(route, turn([pair(route, 1, "lookup", "{bad", answer)]))
    # Chat Completions and Mistral are sent a stored result as it is stored.
    text = answer
    if not isinstance(answer, str) and route in ("anthropic", "openai"):
        text = json.dumps(answer, separators=(",", ":"))
    assert sent(route, outcome) == ([{}], [text])


@pytest.mark.parametrize("route", ROUTES)
def test_two_such_calls_go_with_no_arguments_beside_their_results(route: str) -> None:
    pairs = [
        pair(route, 1, "lookup", "{bad", NOT_JSON("lookup")),
        pair(route, 2, "search", "{bad", "r"),
    ]
    outcome = send(route, turn(pairs))
    assert sent(route, outcome) == ([{}, {}], [NOT_JSON("lookup"), "r"])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("arguments", NOT_OBJECTS)
def test_without_a_result_it_is_refused(arguments: Any, route: str, entry: str) -> None:
    asked, called, _, more = turn([pair(route, 1, "lookup", arguments, "r")])
    outcome = send(route, [asked, called, more], entry=entry)
    assert (outcome.refused, outcome.requests) == REFUSED


# ---------------------------------------------------------------------------
# Calls the turn's stored content holds
# ---------------------------------------------------------------------------


def stored_content(route: str) -> dict[str, Any]:
    if route == "anthropic":
        block = {"type": "tool_use", "id": "id_1", "name": "lookup", "input": "{bad"}
        return {"content_blocks": [block]}
    item = {
        "type": "function_call",
        "id": "id_1",
        "call_id": "call_1",
        "name": "lookup",
        "arguments": "{bad",
    }
    return {"output_items": [item]}


@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_a_stored_copy_of_the_call_goes_with_no_arguments_beside_a_published_text(
    route: str,
) -> None:
    answer = NOT_JSON("lookup")
    pairs = [pair(route, 1, "lookup", "{bad", answer)]
    outcome = send(route, turn(pairs, stored_content(route)))
    assert sent(route, outcome) == ([{}], [answer])


@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_a_stored_copy_of_the_call_goes_with_no_arguments_beside_any_answer(route: str) -> None:
    pairs = [pair(route, 1, "lookup", "{bad", "r")]
    outcome = send(route, turn(pairs, stored_content(route)))
    assert sent(route, outcome) == ([{}], ["r"])


def test_a_stored_tool_use_no_call_holds_is_refused_whatever_answers_it() -> None:
    _, result = pair("anthropic", 1, "lookup", "{bad", NOT_JSON("lookup"))
    messages = [
        UserMessage("q"),
        AssistantMessage("", [], stored_content("anthropic")),
        ToolResultMessage([result]),
        UserMessage("e"),
    ]
    outcome = send("anthropic", messages)
    assert (outcome.refused, outcome.requests) == ("unreplayable_stored_content", 0)


# ---------------------------------------------------------------------------
# The store, and how to go on
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["0", "null"])
def test_the_texts_0_and_null_are_stored_as_given_and_mean_no_arguments(text: str) -> None:
    record = json.loads(json.dumps(AssistantMessage("", [ToolCall("a", "f", text)]).to_dict()))
    assert record["tool_calls"][0]["arguments"] == text
    assert "arguments_malformed" not in record["tool_calls"][0]
    read = message_from_dict(record)
    assert isinstance(read, AssistantMessage)
    assert read.tool_calls[0].decoded_arguments() == {}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("answered", [False, True], ids=["no-result", "a-result"])
@pytest.mark.parametrize("text", ["0", "null"])
def test_a_stored_call_with_the_text_0_or_null_goes_with_no_arguments(
    text: str, answered: bool, route: str, entry: str
) -> None:
    asked, called, result, more = turn([pair(route, 1, "lookup", text, "r")])
    chat = [asked, called, *([result] if answered else []), more]
    outcome = send(route, chat, entry=entry)
    assert sent(route, outcome) == ([{}], ["r"] if answered else [])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
def test_with_the_call_and_its_result_removed_the_others_are_sent(route: str, entry: str) -> None:
    pairs = [
        pair(route, 1, "lookup", "{bad", "r1"),
        pair(route, 2, "search", {"q": "b"}, "r2"),
    ]
    both = send(route, turn(pairs), entry=entry)
    assert sent(route, both) == ([{}, {"q": "b"}], ["r1", "r2"])
    assert sent(route, send(route, turn(pairs[1:]), entry=entry)) == ([{"q": "b"}], ["r2"])
