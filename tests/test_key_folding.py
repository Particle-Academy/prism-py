"""Keys that read as a reserved or structural key once case and form are folded.

A user message's attribute keys and the top-level keys of replayed stored
blocks and items are compared with the keys the request's structure rests on
after a fold: NFKC, full case folding, the Turkic dotted and dotless i read as
``i``, then NFKC again. A key that is not pure ASCII and folds onto such a key
is refused with the code that check already uses. Pure-ASCII keys are judged as
before. Every case goes in through the public API and is judged on what
reached the transport.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, ROUTES, send

from prism.value_objects import ToolCall, ToolResult
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    ToolResultMessage,
    UserMessage,
)

DOTLESS_I = chr(0x0131)
CAPITAL_I_DOT = chr(0x0130)
COMBINING_DOT = chr(0x0307)
LONG_S = chr(0x017F)
KELVIN = chr(0x212A)
SHARP_S = chr(0x00DF)
CAPITAL_SHARP_S = chr(0x1E9E)


def _fullwidth(text: str) -> str:
    return "".join(chr(0xFEE0 + ord(char)) for char in text)


def _turn(
    calls: list[ToolCall], results: list[ToolResult], additional: dict[str, Any] | None = None
) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", calls, additional or {}),
        ToolResultMessage(results),
        UserMessage("go on"),
    ]


def _call(call_id: str, result_id: str | None = None, q: int = 1) -> ToolCall:
    return ToolCall(call_id, "f", {"q": q}, result_id)


def _result(call_id: str, result_id: str | None = None) -> ToolResult:
    return ToolResult(call_id, "f", {"q": 1}, "r", result_id)


def _refused(outcome: Any, code: str) -> None:
    assert outcome.refused == code, f"expected {code}, got {outcome.refused or outcome.body}"
    assert outcome.requests == 0, "nothing is sent before a refusal"


# ---------------------------------------------------------------------------
# user message attributes
# ---------------------------------------------------------------------------

ATTRIBUTE_KEYS: list[tuple[str, str]] = [
    ("dotless i", DOTLESS_I + "nput"),
    ("dotless i inside", "tool_call_" + DOTLESS_I + "d"),
    ("dotless i upper case", "FUNCT" + DOTLESS_I + "ON"),
    ("capital i with dot", CAPITAL_I_DOT + "nput"),
    ("capital i with dot inside", "TOOL_USE_" + CAPITAL_I_DOT + "D"),
    ("i and a combining dot", "i" + COMBINING_DOT + "nput"),
    ("long s", "argument" + LONG_S),
    ("long s upper case", "TOOL_CALL" + LONG_S),
    ("fullwidth", _fullwidth("Role")),
    ("fullwidth with dotless i", _fullwidth("call_") + DOTLESS_I + "d"),
    # Compatibility forms of a capital letter with no lower-case mapping of
    # their own: only NFKC before case folding brings them to the key.
    ("script capital r", "\u211bole"),
    ("modifier capital r", "\u1d3fole"),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("label", "key"), ATTRIBUTE_KEYS, ids=[label for label, _ in ATTRIBUTE_KEYS]
)
def test_an_attribute_key_that_differs_from_a_reserved_key_only_by_case_or_form_is_refused(
    route: str, entry: str, label: str, key: str
) -> None:
    messages: list[Message] = [UserMessage("hi", [], {key: "x"})]
    _refused(send(route, messages, entry=entry), "reserved_message_attribute")


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "key", [DOTLESS_I + "tem", "n" + SHARP_S, KELVIN + "ind", "na" + CAPITAL_I_DOT + "ve"]
)
def test_a_non_ascii_attribute_key_folding_onto_no_reserved_key_is_still_sent(
    route: str, key: str
) -> None:
    outcome = send(route, [UserMessage("hi", [], {key: "x"})])
    assert outcome.body is not None, outcome.refused


# ---------------------------------------------------------------------------
# replayed stored content
# ---------------------------------------------------------------------------

STRUCTURAL_KEYS: list[tuple[str, str]] = [
    ("dotless i", DOTLESS_I + "d"),
    ("dotless i inside", "call_" + DOTLESS_I + "d"),
    ("capital i with dot", CAPITAL_I_DOT + "NPUT"),
    ("capital i with dot inside", "tool_use_" + CAPITAL_I_DOT + "d"),
    ("i and a combining dot", "i" + COMBINING_DOT + "d"),
    ("long s", "argument" + LONG_S),
    ("fullwidth", _fullwidth("type")),
    ("fullwidth with capital i with dot", _fullwidth("CALL_") + CAPITAL_I_DOT + "D"),
    ("fullwidth upper case", _fullwidth("ROLE")),
    ("modifier capital i", "\u1d35d"),
    ("script capital i", "\u2110NPUT"),
]

#: Two keys of one block or item that fold alike.
FOLDING_ALIKE: list[tuple[str, dict[str, Any]]] = [
    ("sharp s", {"class": 1, "cla" + SHARP_S: 2}),
    ("capital sharp s", {"class": 1, "CLA" + CAPITAL_SHARP_S: 2}),
    ("kelvin sign", {"key": 1, KELVIN + "ey": 2}),
    ("dotless i", {"limit": 1, "l" + DOTLESS_I + "mit": 2}),
    ("capital i with dot", {"limit": 1, "L" + CAPITAL_I_DOT + "MIT": 2}),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("label", "key"), STRUCTURAL_KEYS, ids=[label for label, _ in STRUCTURAL_KEYS]
)
def test_anthropic_a_stored_block_key_that_differs_from_a_structural_key_only_by_case_or_form_is_refused(
    entry: str, label: str, key: str
) -> None:
    block = {"type": "text", "text": "t", key: "x"}
    messages = _turn([_call("toolu_1")], [_result("toolu_1")], {"content_blocks": [block]})
    _refused(send("anthropic", messages, entry=entry), "unreplayable_stored_content")


@pytest.mark.parametrize(
    ("label", "key"), STRUCTURAL_KEYS, ids=[label for label, _ in STRUCTURAL_KEYS]
)
def test_anthropic_a_second_id_on_a_stored_tool_use_that_folds_onto_id_is_refused(
    label: str, key: str
) -> None:
    block = {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"q": 1}, key: "toolu_2"}
    messages = _turn([_call("toolu_1")], [_result("toolu_1")], {"content_blocks": [block]})
    _refused(send("anthropic", messages), "unreplayable_stored_content")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("label", "key"), STRUCTURAL_KEYS, ids=[label for label, _ in STRUCTURAL_KEYS]
)
def test_openai_a_stored_item_key_that_differs_from_a_structural_key_only_by_case_or_form_is_refused(
    entry: str, label: str, key: str
) -> None:
    item = {"type": "reasoning", "id": "rs_1", "summary": [], key: "x"}
    messages = _turn(
        [_call("fc_1", "call_1")], [_result("fc_1", "call_1")], {"output_items": [item]}
    )
    _refused(send("openai", messages, entry=entry), "unreplayable_stored_content")


def test_openai_a_second_call_id_on_a_stored_function_call_that_folds_onto_call_id_is_refused() -> (
    None
):
    item = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "call_" + DOTLESS_I + "d": "call_2",
        "name": "f",
        "arguments": '{"q":1}',
    }
    messages = _turn(
        [_call("fc_1", "call_1")], [_result("fc_1", "call_1")], {"output_items": [item]}
    )
    _refused(send("openai", messages), "unreplayable_stored_content")


@pytest.mark.parametrize(
    ("label", "keys"), FOLDING_ALIKE, ids=[label for label, _ in FOLDING_ALIKE]
)
def test_anthropic_two_stored_block_keys_that_fold_alike_are_refused(
    label: str, keys: dict[str, Any]
) -> None:
    block = {"type": "text", "text": "t", **keys}
    messages = _turn([_call("toolu_1")], [_result("toolu_1")], {"content_blocks": [block]})
    _refused(send("anthropic", messages), "unreplayable_stored_content")


@pytest.mark.parametrize(
    ("label", "keys"), FOLDING_ALIKE, ids=[label for label, _ in FOLDING_ALIKE]
)
def test_openai_two_stored_item_keys_that_fold_alike_are_refused(
    label: str, keys: dict[str, Any]
) -> None:
    item = {"type": "reasoning", "id": "rs_1", "summary": [], **keys}
    messages = _turn(
        [_call("fc_1", "call_1")], [_result("fc_1", "call_1")], {"output_items": [item]}
    )
    _refused(send("openai", messages), "unreplayable_stored_content")


@pytest.mark.parametrize(
    "key", [DOTLESS_I + "tem", "cla" + SHARP_S, KELVIN + "ind", "na" + CAPITAL_I_DOT + "ve"]
)
def test_anthropic_a_non_ascii_stored_key_folding_onto_no_other_key_goes_out_unchanged(
    key: str,
) -> None:
    blocks = [{"type": "text", "text": "t", key: "x"}]
    outcome = send(
        "anthropic", _turn([_call("toolu_1")], [_result("toolu_1")], {"content_blocks": blocks})
    )
    assert outcome.body is not None, outcome.refused
    assistant = next(m for m in outcome.body["messages"] if m["role"] == "assistant")
    assert assistant["content"][0] == blocks[0]


# ---------------------------------------------------------------------------
# OpenAI Responses: a result with no result id names exactly one call
# ---------------------------------------------------------------------------

EMPTY_ID_SHARED: list[tuple[str, list[Message]]] = [
    (
        "after both calls are answered",
        _turn(
            [_call("", "r1", 1), _call("", "r2", 2)],
            [_result("", "r1"), _result("", "r2"), _result("")],
        ),
    ),
    ("alone", _turn([_call("", "r1", 1), _call("", "r2", 2)], [_result("")])),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("label", "messages"), EMPTY_ID_SHARED, ids=[label for label, _ in EMPTY_ID_SHARED]
)
def test_openai_a_result_without_a_result_id_naming_an_id_two_calls_share_is_refused(
    entry: str, label: str, messages: list[Message]
) -> None:
    _refused(send("openai", messages, entry=entry), "unresolved_tool_result")


# ---------------------------------------------------------------------------
# keys are compared and sent as plain strings
# ---------------------------------------------------------------------------


class _Key(str, Enum):
    ROLE = "role"
    NAME = "name"


class _Spelled(str):
    """Text whose ``str()`` and case methods differ from the text it holds."""

    def __str__(self) -> str:
        return "label"

    def lower(self) -> str:  # type: ignore[override]
        return "label"

    def casefold(self) -> str:  # type: ignore[override]
        return "label"

    def isascii(self) -> bool:
        return False


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "key", [_Key.ROLE, _Spelled("role"), _Spelled("ROLE")], ids=["enum", "subclass", "upper"]
)
def test_an_attribute_key_holding_reserved_text_is_refused_whatever_its_type(
    route: str, key: str
) -> None:
    messages: list[Message] = [UserMessage("hi", [], {key: "system"})]
    _refused(send(route, messages), "reserved_message_attribute")


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("key", [1, None, 1.5, True, ("role",)])
def test_an_attribute_key_that_is_not_text_is_refused(route: str, key: Any) -> None:
    messages: list[Message] = [UserMessage("hi", [], {key: "x"})]
    _refused(send(route, messages), "reserved_message_attribute")


@pytest.mark.parametrize("route", ["anthropic", "openai", "mistral"])
@pytest.mark.parametrize(
    "key", ["name", _Key.NAME, _Spelled("name")], ids=["plain", "enum", "subclass"]
)
def test_attribute_keys_are_compared_and_sent_as_plain_strings(route: str, key: str) -> None:
    from prism.providers.anthropic.maps import map_messages
    from prism.providers.mistral.maps import _map_message
    from prism.providers.openai.maps import _map_user_message

    message = UserMessage("hi", [], {key: "bob"})
    if route == "anthropic":
        (mapped,) = map_messages([message])
    elif route == "openai":
        mapped = _map_user_message(message)
    else:
        (mapped,) = _map_message(message)
    assert mapped["name"] == "bob"
    assert mapped["role"] == "user"
    assert all(type(name) is str for name in mapped)
    outcome = send(route, [message])
    assert outcome.body is not None, outcome.refused


@pytest.mark.parametrize("key", [_Spelled("ID"), _Spelled("Type"), _Spelled("CALL_ID")])
def test_anthropic_a_stored_block_key_is_judged_by_the_text_it_holds(key: str) -> None:
    block = {"type": "text", "text": "t", key: "x"}
    messages = _turn([_call("toolu_1")], [_result("toolu_1")], {"content_blocks": [block]})
    _refused(send("anthropic", messages), "unreplayable_stored_content")


@pytest.mark.parametrize("key", [_Spelled("ID"), _Spelled("Call_Id"), _Spelled("ROLE")])
def test_openai_a_stored_item_key_is_judged_by_the_text_it_holds(key: str) -> None:
    item = {"type": "reasoning", "id": "rs_1", "summary": [], key: "x"}
    messages = _turn(
        [_call("fc_1", "call_1")], [_result("fc_1", "call_1")], {"output_items": [item]}
    )
    _refused(send("openai", messages), "unreplayable_stored_content")


class _Distinct(str):
    """Text that a mapping keeps apart from other keys holding the same text."""

    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        return self is other

    def __ne__(self, other: object) -> bool:
        return self is not other


@pytest.mark.parametrize("route", ROUTES)
def test_two_attribute_keys_holding_the_same_text_are_refused(route: str) -> None:
    attributes: dict[str, Any] = {"name": "bob", _Distinct("name"): "eve"}
    assert len(attributes) == 2
    _refused(send(route, [UserMessage("hi", [], attributes)]), "reserved_message_attribute")
