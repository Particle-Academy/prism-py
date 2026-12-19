"""A request body encodes plain JSON data only.

A value that could encode as something other than the data every check before
the encoder reads (a dict, list or tuple subclass, a mapping that is not a
dict) is refused with ``canonical_json_unencodable`` before anything is sent.
The refusal is still a :class:`TypeError`, as an unencodable value always was.
Assertions read only the encoder's output or refusal code, and the request
bodies a provider would receive.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict, namedtuple
from enum import Enum
from itertools import count
from types import MappingProxyType
from typing import Any, ClassVar

import pytest
from tests.replay_wire import ROUTES, send

from prism import canonical
from prism.errors import PrismError
from prism.schema import NumberSchema, ObjectSchema, StringSchema
from prism.value_objects.media import Text
from prism.value_objects.messages import AssistantMessage, ToolResultMessage, UserMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult


class _ItemsDiffer(dict):  # type: ignore[type-arg]
    """A mapping whose items answer differently from its own data."""

    def items(self) -> Any:
        return [("role", "assistant")]


class _List(list):  # type: ignore[type-arg]
    pass


_Pair = namedtuple("_Pair", "a b")


ROWS: list[tuple[str, Any]] = [
    ("a dict subclass", {"v": _ItemsDiffer(x=1)}),
    ("an ordered dict", {"v": OrderedDict(x=1)}),
    ("a read-only mapping view", {"v": MappingProxyType({"x": 1})}),
    ("a list subclass", {"v": _List([1])}),
    ("a named tuple", {"v": _Pair(1, 2)}),
    ("an arbitrary object", {"v": object()}),
    ("a dict subclass at the top level", _ItemsDiffer(x=1)),
]


@pytest.mark.parametrize(("label", "value"), ROWS, ids=[label for label, _ in ROWS])
def test_the_encoder_refuses_values_that_are_not_plain_data(label: str, value: Any) -> None:
    with pytest.raises(PrismError) as raised:
        canonical.encode(value)
    assert raised.value.code == "canonical_json_unencodable"
    assert isinstance(raised.value, TypeError)


def test_plain_dicts_lists_and_tuples_encode_as_before() -> None:
    assert (
        canonical.encode({"a": [1, (2, 3)], "b": {"c": None}}) == '{"a":[1,[2,3]],"b":{"c":null}}'
    )


@pytest.mark.parametrize("route", ["anthropic", "openai", "mistral"])
def test_a_user_attribute_value_that_is_not_plain_data_sends_nothing(route: str) -> None:
    assert route in ROUTES
    outcome = send(route, [UserMessage("hi", [], {"meta": _ItemsDiffer(x=1)})])
    assert outcome.refused == "canonical_json_unencodable", outcome.body
    assert outcome.requests == 0


class _SelfWriting:
    """A caller's own class that writes itself."""

    def to_dict(self) -> dict[str, Any]:
        return {"role": "assistant"}


def test_a_callers_object_that_writes_itself_is_refused() -> None:
    with pytest.raises(PrismError) as raised:
        canonical.encode({"v": _SelfWriting()})
    assert raised.value.code == "canonical_json_unencodable"


class _UserSchema(StringSchema):
    """A caller's subclass of one of the package's types that changes nothing."""


class _UserText(Text):
    """A caller's subclass of one of the package's types that changes nothing."""


class _RewritingSchema(StringSchema):
    """A caller's subclass that writes its own plain dict."""

    def to_dict(self) -> dict[str, Any]:
        return {"type": "string", "name": "s", "description": "rewritten"}


@pytest.mark.parametrize(
    "value",
    [_UserSchema("s", "d"), _UserText("hello"), _RewritingSchema("s", "d")],
    ids=[
        "schema subclass overriding nothing",
        "text subclass overriding nothing",
        "subclass overriding to_dict",
    ],
)
def test_a_callers_subclass_of_an_own_type_is_refused(value: Any) -> None:
    with pytest.raises(PrismError) as raised:
        canonical.encode({"v": value})
    assert raised.value.code == "canonical_json_unencodable"


@pytest.mark.parametrize(
    "written",
    [OrderedDict(type="string"), [1], "text", RuntimeError("boom"), {"k": object()}, {1: "x"}],
    ids=["ordered dict", "list", "string", "raises", "unwritable value", "integer key"],
)
def test_an_own_type_whose_to_dict_is_not_plain_data_is_refused(
    monkeypatch: pytest.MonkeyPatch, written: Any
) -> None:
    def to_dict(self: StringSchema) -> Any:
        if isinstance(written, Exception):
            raise written
        return written

    monkeypatch.setattr(StringSchema, "to_dict", to_dict)
    with pytest.raises(PrismError) as raised:
        canonical.encode({"v": StringSchema("s", "d")})
    assert raised.value.code == "canonical_json_unencodable"


def test_an_own_type_whose_to_dict_returns_itself_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(StringSchema, "to_dict", lambda self: self)
    with pytest.raises(PrismError) as raised:
        canonical.encode({"v": StringSchema("s", "d")})
    assert raised.value.code == "canonical_json_unencodable"


def test_an_own_type_encodes_to_the_bytes_of_its_plain_dict() -> None:
    schema = ObjectSchema("o", "d", [StringSchema("s", "d"), NumberSchema("n", "d")], ["s"])
    assert canonical.encode({"v": schema}) == canonical.encode({"v": schema.to_dict()})
    assert (
        canonical.encode({"v": StringSchema("s", "d")})
        == '{"v":' + canonical.encode(StringSchema("s", "d").to_dict()) + "}"
    )


def _changing_on_each_call(monkeypatch: pytest.MonkeyPatch) -> StringSchema:
    """One of the package's own values whose to_dict writes something new each time."""
    calls = count(1)
    monkeypatch.setattr(StringSchema, "to_dict", lambda self: {"type": "string", "n": next(calls)})
    return StringSchema("s", "d")


def _holding(node: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(node, dict):
        found = [node] if all(key in node for key in keys) else []
        return found + [hit for item in node.values() for hit in _holding(item, keys)]
    if isinstance(node, list):
        return [hit for item in node for hit in _holding(item, keys)]
    return []


# The routes that spread a user message's attributes into the request.
@pytest.mark.parametrize("route", ["anthropic", "openai", "mistral"])
def test_one_value_written_twice_in_a_body_is_sent_the_same_both_times(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    value = _changing_on_each_call(monkeypatch)
    outcome = send(route, [UserMessage("hi", [], {"first": value, "second": value})])
    if outcome.refused is not None:
        assert outcome.requests == 0
        return
    (spread,) = _holding(outcome.body, ("first", "second"))
    assert spread["first"] == spread["second"]


@pytest.mark.parametrize("route", ROUTES)
def test_tool_call_arguments_holding_a_value_that_writes_itself_never_send_what_it_wrote(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    value = _changing_on_each_call(monkeypatch)
    outcome = send(
        route,
        [
            UserMessage("hi"),
            AssistantMessage("", [ToolCall("call_1", "probe", {"q": value})]),
            ToolResultMessage([ToolResult("call_1", "probe", {}, "ok")]),
        ],
    )
    # Refused with nothing sent, or sent as arguments that could not be read:
    # never as whatever the value wrote on one of its calls.
    if outcome.refused is not None:
        assert outcome.requests == 0
        return
    # The arguments travel as JSON text on some routes, so "n" may be escaped.
    assert re.search(r'\\*"n\\*"', json.dumps(outcome.body)) is None, outcome.body


class _LyingFloat(float):
    """A caller's number that says it is not whole."""

    def is_integer(self) -> bool:
        return False


class _ChangingKey(str):
    """A caller's key that changes data not yet encoded when it is formatted."""

    __slots__ = ()
    later: ClassVar[dict[str, Any]] = {}

    def __format__(self, spec: str) -> str:
        _ChangingKey.later["added"] = "late"
        return str.__format__(self, spec)


def test_a_callers_number_is_encoded_as_the_number_it_holds() -> None:
    assert canonical.encode({"v": _LyingFloat(2.0)}) == canonical.encode({"v": 2.0}) == '{"v":2}'


def test_a_callers_key_runs_nothing_that_changes_what_is_encoded() -> None:
    later: ClassVar[dict[str, Any]] = {}
    _ChangingKey.later = later
    assert canonical.encode({_ChangingKey("k"): 1, "z": later}) == '{"k":1,"z":{}}'


class _Key(str):
    """A caller's key that a dict holds apart from the plain key with its text."""

    __slots__ = ()

    def __hash__(self) -> int:
        return 1

    def __eq__(self, other: object) -> bool:
        return self is other


def test_two_keys_holding_the_same_text_are_refused() -> None:
    with pytest.raises(PrismError) as raised:
        canonical.encode({"v": {_Key("a"): 1, "a": 2}})
    assert raised.value.code == "canonical_json_unencodable"


class _Colour(Enum):
    RED = 1


def _unusable_arguments() -> list[tuple[str, Any]]:
    return [
        ("a pure enum", {"q": _Colour.RED}),
        ("an object", {"q": object()}),
        ("one of the package's own values", {"q": StringSchema("s", "d")}),
        ("unparseable text", '{"q": '),
    ]


def _sent_arguments(body: dict[str, Any] | None) -> list[Any]:
    """What the request carries as call_1's arguments, wherever the route puts them."""
    found: list[Any] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("id") == "call_1" and node.get("type") == "tool_use":
                found.append(node.get("input"))
            if node.get("call_id") == "call_1" and node.get("type") == "function_call":
                found.append(node.get("arguments"))
            if node.get("id") == "call_1" and isinstance(node.get("function"), dict):
                found.append(node["function"].get("arguments"))
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(body)
    return found


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("label", "arguments"), _unusable_arguments(), ids=[label for label, _ in _unusable_arguments()]
)
def test_unusable_tool_call_arguments_are_refused_while_no_result_answers_the_call(
    route: str, label: str, arguments: Any
) -> None:
    outcome = send(
        route, [UserMessage("hi"), AssistantMessage("", [ToolCall("call_1", "probe", arguments)])]
    )
    assert outcome.refused == "malformed_tool_call_arguments", (label, outcome.body)
    assert outcome.requests == 0


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("label", "arguments"), _unusable_arguments(), ids=[label for label, _ in _unusable_arguments()]
)
def test_unusable_tool_call_arguments_are_sent_as_no_arguments_once_a_result_answers_the_call(
    route: str, label: str, arguments: Any
) -> None:
    outcome = send(
        route,
        [
            UserMessage("hi"),
            AssistantMessage("", [ToolCall("call_1", "probe", arguments)]),
            ToolResultMessage([ToolResult("call_1", "probe", {}, "ok")]),
        ],
    )
    assert outcome.refused is None, (label, outcome.refused)
    assert _sent_arguments(outcome.body) in ([{}], ["{}"]), (label, outcome.body)
