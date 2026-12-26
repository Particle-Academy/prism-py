"""A whole reply whose outer keys, or whose calls, cannot be read is refused, not read as empty.

Read as empty, its calls or its text would be lost without a word.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import answer, whole

from prism import PrismError

ROUTES = ("chat_completions", "mistral", "anthropic", "openai")


def body(route: str) -> dict[str, Any]:
    return whole(route, [("c_1", {} if route == "anthropic" else "{}")], None)


def said(route: str) -> dict[str, Any]:
    """A reply without a call. Its text is in the object this returns, under ``content``."""
    reply = body(route)
    if route == "openai":
        part = {"type": "output_text", "text": "hello"}
        reply["output"] = [{"type": "message", "id": "m_1", "role": "assistant", "content": [part]}]
    elif route == "anthropic":
        reply["content"] = [{"type": "text", "text": "hello"}]
    else:
        reply["choices"][0] = {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    return reply


def holder(route: str, reply: dict[str, Any], key: str) -> dict[str, Any]:
    """The object of the reply that holds this key."""
    if route in ("chat_completions", "mistral"):
        choice = reply["choices"][0]
        places = {"choices": reply, "message": choice, "content": choice["message"]}
        found: dict[str, Any] = places[key]
    else:
        found = reply["output"][0] if (route, key) == ("openai", "content") else reply
    assert key in found
    return found


KEYS = [
    ("chat_completions", "choices"),
    ("chat_completions", "message"),
    ("chat_completions", "content"),
    ("mistral", "choices"),
    ("mistral", "message"),
    ("mistral", "content"),
    ("anthropic", "content"),
    ("openai", "output"),
    ("openai", "content"),
]


@pytest.mark.parametrize(("route", "key"), KEYS)
@pytest.mark.parametrize("written", [str.capitalize, str.upper, lambda key: f"{key} "])
def test_the_reply_is_refused(route: str, key: str, written: Any) -> None:
    reply = said(route)
    held = holder(route, reply, key)
    held[written(key)] = held.pop(key)
    with pytest.raises(PrismError) as refused:
        answer(route, reply)
    assert refused.value.code == "unreplayable_stored_content"


CALL = {"id": "c_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
UNREADABLE: list[Any] = [{"0": CALL}, "x", 0, 1, False, True, [CALL, None], [CALL, "x"], [[CALL]]]


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize("calls", UNREADABLE)
def test_calls_that_are_no_list_of_objects_are_refused(route: str, calls: Any) -> None:
    reply = said(route)
    reply["choices"][0]["message"]["tool_calls"] = calls
    with pytest.raises(PrismError) as refused:
        answer(route, reply)
    assert refused.value.code == "unreplayable_stored_content"


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize("calls", [None, "", {}, []], ids=["null", "text", "object", "list"])
def test_control_empty_calls_are_none(route: str, calls: Any) -> None:
    reply = said(route)
    reply["choices"][0]["message"]["tool_calls"] = calls
    assert answer(route, reply).text == "hello"


@pytest.mark.parametrize("route", ROUTES)
def test_control_a_key_outside_ascii_on_the_reply_and_a_second_spelling(route: str) -> None:
    reply = said(route)
    outer = {"openai": "Output", "anthropic": "Content"}.get(route, "Choices")
    assert answer(route, {**reply, "gr\u00f6\u00dfe": 1, outer: []}).text == "hello"
