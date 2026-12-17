"""Tool output the JSON encoder resolves is walked as the encoder resolves it.

``canonical.normalize`` sends an object with ``to_dict()`` as what that
returns. A walk that did not resolve it as well would never see a
``cache_control`` inside it, and the encoder would put it on the wire, live and
unlogged (a pandas ``DataFrame.to_dict()`` with a ``cache_control`` column is
enough). Both now read one resolver, ``canonical.json_form``, and what the walk
returns holds nothing left to resolve, so the encoder sends exactly what was
walked. The property test below holds them to that on generated values.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import random
import time
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.cache_marks import without_cache_marks
from test_tool_output_marks import (
    ANTHROPIC_OK,
    ROUTES,
    Recorder,
    _line,
    _marks,
    _stripped_lines,
    recorder,
)

_REFUSAL = (
    "Prism: tool output nests deeper than 480 levels, or refers to itself, so it cannot be sent."
)
_MARK = {"type": "ephemeral"}


class Row:
    """An object JSON encodes through ``to_dict()``, as a DataFrame row is."""

    def __init__(self, data: Any) -> None:
        self.data = data
        self.calls = 0

    def to_dict(self) -> Any:
        self.calls += 1
        return self.data


__all__ = ["recorder"]


def _conversation(output: Any) -> list[Any]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, output)]),
    ]


def _send(recorder: Recorder, route: Any, output: Any, mode: str) -> str:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = Prism.text().using(provider, model, dict(config)).with_messages(_conversation(output))
    if mode == "stream":
        with contextlib.suppress(PrismError):
            for _event in pending.as_stream():
                pass
    else:
        pending.as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    return body.decode("utf-8")


_PLACES = {
    "root": lambda: Row({"cache_control": dict(_MARK), "a": 1}),
    "nested": lambda: {"rows": [Row({"cache_control": dict(_MARK), "a": 1})]},
    "to_dict returning a to_dict object": lambda: Row(Row({"cache_control": dict(_MARK)})),
    "inside what to_dict returned": lambda: Row({"inner": {"cache_control": dict(_MARK)}}),
}


@pytest.mark.parametrize("place", list(_PLACES), ids=list(_PLACES))
@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_mark_inside_a_to_dict_object_never_reaches_the_wire(
    recorder: Recorder, route: Any, mode: str, place: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="prism"):
        body = _send(recorder, route, _PLACES[place](), mode)

    assert "cache_control" not in body
    assert _marks(body) == 0
    assert _stripped_lines(caplog) == [_line(1, "tool_result", "call_1")]


def test_to_dict_is_asked_once_per_walk_however_often_the_object_is_held(
    recorder: Recorder,
) -> None:
    row = Row({"a": 1, "cache_control": dict(_MARK)})
    removed = [0]

    walked = without_cache_marks({"x": row, "y": [row, row]}, removed)

    assert row.calls == 1
    assert walked == {"x": {"a": 1}, "y": [{"a": 1}, {"a": 1}]}
    # Counted once per place it is sent, as every shared value is.
    assert removed == [3]
    assert _marks(_send(recorder, ROUTES[5], {"x": row, "y": [row, row]}, "text")) == 0


def test_a_chain_many_objects_share_is_resolved_once_in_linear_time() -> None:
    # 2,000 objects each resolving into the same 478-long chain: each link is
    # asked once, and the walk does not compare every link against every
    # other (that was quadratic per object, and per object again).
    tail: Any = Row({"a": 1})
    links = [tail]
    for _ in range(477):
        tail = Row(tail)
        links.append(tail)
    heads = [Row(tail) for _ in range(2000)]

    started = time.perf_counter()
    walked = without_cache_marks(heads, [0])
    elapsed = time.perf_counter() - started

    assert walked == [{"a": 1}] * 2000
    assert [link.calls for link in links] == [1] * len(links)
    assert all(head.calls == 1 for head in heads)
    assert elapsed < 2.0


@pytest.mark.parametrize(("extra", "refused"), [(1, False), (2, True)])
@pytest.mark.parametrize("tail_first", [True, False])
def test_a_chain_through_an_already_resolved_tail_counts_the_whole_length(
    extra: int, refused: bool, tail_first: bool
) -> None:
    # The limit is the whole chain's length, whether or not its tail was
    # resolved earlier in the same walk: 480 objects are sent, 481 refused.
    tail: Any = Row({"a": 1})
    for _ in range(478):
        tail = Row(tail)
    head: Any = tail
    for _ in range(extra):
        head = Row(head)
    output = [tail, head] if tail_first else [head]

    if refused:
        with pytest.raises(PrismError) as caught:
            without_cache_marks(output, [0])
        assert caught.value.code == "invalid_tool_output"
    else:
        assert without_cache_marks(output, [0]) == [{"a": 1}] * len(output)


class _Self:
    def to_dict(self) -> Any:
        return self


class _Ping:
    def __init__(self) -> None:
        self.other: Any = None

    def to_dict(self) -> Any:
        return self.other


def _ping_pong() -> Any:
    ping, pong = _Ping(), _Ping()
    ping.other, pong.other = pong, ping
    return ping


def _holding_itself() -> Any:
    row = Row(None)
    row.data = {"me": row}
    return row


class _Endless:
    def to_dict(self) -> Any:
        return _Endless()


_SELF_REFERRING = {
    "to_dict returning itself": _Self,
    "two objects resolving to each other": _ping_pong,
    "to_dict returning a dict holding the object": _holding_itself,
    "to_dict returning a new object every time": _Endless,
}


@pytest.mark.parametrize("make", list(_SELF_REFERRING.values()), ids=list(_SELF_REFERRING))
def test_an_object_that_resolves_to_itself_is_refused_before_anything_is_sent(
    recorder: Recorder, make: Any
) -> None:
    with pytest.raises(PrismError) as refused:
        _send(recorder, ROUTES[5], make(), "text")

    assert (refused.value.code, str(refused.value)) == ("invalid_tool_output", _REFUSAL)
    assert recorder.requests == []


@dataclasses.dataclass
class _Data:
    cache_control: Any


class _ReadOnlyMapping(Mapping[str, Any]):
    def __getitem__(self, key: str) -> Any:
        return {"cache_control": _MARK}[key]

    def __iter__(self) -> Iterator[str]:
        return iter(["cache_control"])

    def __len__(self) -> int:
        return 1


class _Model:
    def model_dump(self) -> Any:
        return {"cache_control": _MARK}


_NOT_ENCODABLE = {
    "a dataclass": lambda: _Data(_MARK),
    "a non-dict mapping": _ReadOnlyMapping,
    "a model_dump object": _Model,
    "a set": lambda: {1, 2},
}


@pytest.mark.parametrize("make", list(_NOT_ENCODABLE.values()), ids=list(_NOT_ENCODABLE))
def test_what_the_encoder_cannot_write_is_never_sent(recorder: Recorder, make: Any) -> None:
    # canonical.normalize resolves dict, list, tuple and to_dict() only; anything
    # else is refused by the encoder, so nothing is sent and no mark can leak.
    with pytest.raises(TypeError):
        _send(recorder, ROUTES[5], {"held": make()}, "text")

    assert recorder.requests == []


# ---------------------------------------------------------------------------
# Property: what the walk returns is what the encoder sends, less the marks.
# ---------------------------------------------------------------------------


def _generated(rng: random.Random, depth: int) -> Any:
    roll = rng.random()
    if depth > 5 or roll < 0.3:
        return rng.choice([None, True, False, 0, 7, -3, 1.5, 2.0, "s", "", "cache_control"])
    shape = rng.choice(["dict", "list", "tuple", "row", "row-of-row", "marked"])
    if shape == "row":
        return Row(_generated(rng, depth + 1))
    if shape == "row-of-row":
        return Row(Row(_generated(rng, depth + 1)))
    if shape in ("list", "tuple"):
        items = [_generated(rng, depth + 1) for _ in range(rng.randint(0, 4))]
        return items if shape == "list" else tuple(items)
    value = {f"k{index}": _generated(rng, depth + 1) for index in range(rng.randint(0, 4))}
    if shape == "marked":
        value["cache_control"] = rng.choice([dict(_MARK), None, Row(dict(_MARK))])
    return value


def _without_marks(plain: Any) -> Any:
    if isinstance(plain, dict):
        return {key: _without_marks(item) for key, item in plain.items() if key != "cache_control"}
    if isinstance(plain, list):
        return [_without_marks(item) for item in plain]
    return plain


def _only_plain(value: Any) -> bool:
    if isinstance(value, dict):
        return type(value) is dict and all(
            type(key) is str and _only_plain(item) for key, item in value.items()
        )
    if isinstance(value, list):
        return type(value) is list and all(_only_plain(item) for item in value)
    return value is None or type(value) in (str, bool, int, float)


@pytest.mark.parametrize("seed", range(300))
def test_the_walk_returns_what_the_encoder_sends(seed: int) -> None:
    rng = random.Random(seed)
    value = _generated(rng, 0)
    encoded = json.loads(canonical.encode(value))

    walked = without_cache_marks(value, [0])

    assert _only_plain(walked), "the walk left something for the encoder to resolve"
    assert json.loads(canonical.encode(walked)) == _without_marks(encoded)


# ---------------------------------------------------------------------------
# A replayed block's marks are reported once, however often it is sent.
# ---------------------------------------------------------------------------


def test_a_replayed_tool_result_is_reported_once_across_sends(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    stored = AssistantMessage(
        "found",
        additional_content={
            "content_blocks": [
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [{"type": "text", "text": "x", "cache_control": dict(_MARK)}],
                },
            ]
        },
    )
    recorder.reply = ANTHROPIC_OK
    with caplog.at_level("WARNING", logger="prism"):
        for _ in range(3):
            recorder.requests.clear()
            Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
                [UserMessage("q"), stored, UserMessage("n")]
            ).as_text()
            assert len(recorder.requests) == 1
            assert _marks(recorder.requests[0].body.decode("utf-8")) == 0  # type: ignore[union-attr]

    assert _stripped_lines(caplog) == [_line(1, "web_search_tool_result", "srvtoolu_1")]


def test_a_list_longer_than_the_value_limit_is_refused_by_its_length() -> None:
    # The walk reads a list through list.__iter__; the length check comes first,
    # so nothing is copied for a list that could never be sent.
    held = [0] * 1_000_000
    with pytest.raises(PrismError) as refused:
        without_cache_marks({"rows": held}, [0])

    assert str(refused.value) == (
        "Prism: tool output would be more than 1000000 JSON values, so it cannot be sent."
    )
    assert without_cache_marks([0] * 999_999, [0]) is not None


# ---------------------------------------------------------------------------
# A stored tool call whose arguments are a list replays to Anthropic with an
# OBJECT input, which Anthropic requires: an empty list means no arguments,
# and a non-empty one is not an argument object, so the answered call's
# arguments are unusable and replaced by none. The same in every language.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arguments", [[], [1], [{}], "[]", "[1]"])
@pytest.mark.parametrize("stored", [False, True])
def test_a_stored_call_with_list_arguments_replays_with_an_object_input(
    recorder: Recorder, arguments: Any, stored: bool
) -> None:
    record = {"id": "call_1", "name": "lookup", "arguments": arguments}
    call = ToolCall.from_dict(record) if stored else ToolCall("call_1", "lookup", arguments)
    recorder.reply = ANTHROPIC_OK
    recorder.requests.clear()
    Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
        [
            UserMessage("q"),
            AssistantMessage("", tool_calls=[call]),
            ToolResultMessage([ToolResult("call_1", "lookup", {}, "r")]),
        ]
    ).as_text()

    body = json.loads(recorder.requests[0].body.decode("utf-8"))  # type: ignore[union-attr]
    uses = [
        block
        for message in body["messages"]
        for block in (message["content"] if isinstance(message["content"], list) else [])
        if block.get("type") == "tool_use"
    ]
    assert [use["input"] for use in uses] == [{}]
