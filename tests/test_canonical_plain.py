"""A request body encodes plain JSON data only.

A value that could encode as something other than the data every check before
the encoder reads (a dict, list or tuple subclass, a mapping that is not a
dict) is refused with ``canonical_json_unencodable`` before anything is sent.
The refusal is still a :class:`TypeError`, as an unencodable value always was.
Assertions read only the encoder's output or refusal code, and the request
bodies a provider would receive.
"""

from __future__ import annotations

from collections import OrderedDict, namedtuple
from types import MappingProxyType
from typing import Any

import pytest
from tests.replay_wire import ROUTES, send

from prism import canonical
from prism.errors import PrismError
from prism.value_objects.messages import UserMessage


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
