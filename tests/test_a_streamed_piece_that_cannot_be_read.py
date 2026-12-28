"""A piece of a streamed tool call that cannot be read ends the stream, and no call is given.

Dropped, it would leave a call without a part of its arguments, or without all of
them. A chunk may hold other replies too: they are told apart by their index only.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.reply_fakes import MISSING, answer, chat_chunk, events, fragment, streamed
from tests.responses_stream import function_call
from tests.stream_fakes import ev

from prism import PrismError

CHAT = ("chat_completions", "mistral")
DECODE = "stream_decode_error"
KEY = "unreplayable_stored_content"
NOT_ASCII = "gr\u00f6\u00dfe"
CALL = ("call", "c_1", {"q": "a"})


def chunk(**keys: Any) -> dict[str, Any]:
    return {"id": "r1", "model": "m", **keys}


def pieces(value: Any) -> dict[str, Any]:
    """A chunk whose delta holds ``value`` as its tool calls."""
    return chunk(choices=[{"index": 0, "delta": {"tool_calls": value}}])


def of_choice(index: Any, arguments: str = '"no":1,', text: str = "") -> dict[str, Any]:
    delta = {"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}
    place = {} if index is MISSING else {"index": index}
    return {**place, "delta": {**delta, "content": text}}


def chat(route: str, between: dict[str, Any]) -> list[Any]:
    """A call in two pieces with one chunk between them: what the caller gets of calls and texts."""
    seen = events(
        route,
        [
            chat_chunk([fragment(0, "c_1", "lookup", '{"q":')]),
            ev(between),
            chat_chunk([fragment(0, arguments='"a"}')]),
            chat_chunk(finish="tool_calls"),
            "data: [DONE]\n\n",
        ],
    )
    return [event for event in seen if event[0] in ("call", "text", "error", "raised")]


UNREADABLE = {
    "calls-as-an-object": (pieces({"index": 0, "function": {"arguments": "1"}}), DECODE),
    "calls-as-a-text": (pieces('[{"index":0}]'), DECODE),
    "a-piece-as-a-text": (pieces(['{"index":0}']), DECODE),
    "a-piece-as-null": (pieces([None]), DECODE),
    "function-as-a-text": (pieces([{"index": 0, "function": '{"arguments":"1"}'}]), DECODE),
    "function-as-a-list": (pieces([{"index": 0, "function": [{"arguments": "1"}]}]), DECODE),
    "delta-as-a-text": (chunk(choices=[{"index": 0, "delta": "x"}]), DECODE),
    "delta-as-a-list": (chunk(choices=[{"index": 0, "delta": [{"tool_calls": []}]}]), DECODE),
    "calls-as-0": (pieces(0), DECODE),
    "calls-as-false": (pieces(False), DECODE),
    "function-as-false": (pieces([{"index": 0, "function": False}]), DECODE),
    "delta-as-0": (chunk(choices=[{"index": 0, "delta": 0}]), DECODE),
    "choices-as-0": (chunk(choices=0), DECODE),
    "a-choice-as-a-text": (chunk(choices=["x"]), DECODE),
    "a-choice-as-null": (chunk(choices=[None]), DECODE),
    "null-beside-the-first": (chunk(choices=[{"index": 0, "delta": {}}, None]), DECODE),
    "delta-spelled-another-way": (chunk(choices=[{"index": 0, "Delta": {}}]), KEY),
    "index-spelled-another-way": (chunk(choices=[{"Index": 1, "delta": {}}]), KEY),
    "index-null-beside-it": (chunk(choices=[{"index": None, "INDEX": 1, "delta": {}}]), KEY),
    "choices-as-an-object": (chunk(choices={"0": {"index": 0}}), DECODE),
    "choices-spelled-another-way": (chunk(Choices=[of_choice(0)]), KEY),
    "two-with-index-0": (chunk(choices=[of_choice(0), of_choice(0)]), DECODE),
    "two-without-an-index": (chunk(choices=[of_choice(MISSING), of_choice(MISSING)]), DECODE),
    "index-0-and-none": (chunk(choices=[of_choice(0), of_choice(MISSING)]), DECODE),
}


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize(("between", "code"), UNREADABLE.values(), ids=UNREADABLE.keys())
def test_a_chunk_that_cannot_be_read(route: str, between: dict[str, Any], code: str) -> None:
    ((_, seen),) = chat(route, between)
    assert seen == code


SKIPPED = {
    "another-choice": chunk(choices=[of_choice(1, text="other")]),
    "another-choice-before-the-first": chunk(
        choices=[of_choice(1, text="other"), {"index": 0, "delta": {}}]
    ),
    "another-choice-behind-the-first": chunk(
        choices=[{"index": 0, "delta": {}}, of_choice(1, text="other")]
    ),
    "delta-as-an-empty-list": chunk(choices=[{"index": 0, "delta": []}]),
    "delta-as-an-empty-text": chunk(choices=[{"index": 0, "delta": ""}]),
    "no-delta": chunk(choices=[{"index": 0}]),
    "no-choices": chunk(choices=[]),
    "choices-null": chunk(choices=None),
    "no-calls": pieces([]),
    "calls-as-an-empty-object": pieces({}),
    "calls-as-an-empty-text": pieces(""),
    "function-as-an-empty-list": pieces([{"index": 0, "function": []}]),
    "calls-null": pieces(None),
    "function-null": pieces([{"index": 0, "function": None}]),
    "a-key-outside-ascii": {
        **chunk(choices=[{"index": 0, "delta": {}, NOT_ASCII: 1}]),
        NOT_ASCII: 1,
    },
}


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("between", SKIPPED.values(), ids=SKIPPED.keys())
def test_control_a_chunk_that_holds_nothing_for_the_call(
    route: str, between: dict[str, Any]
) -> None:
    assert chat(route, between) == [CALL]


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("beside", [[], [{"index": 0, "delta": {}}]], ids=["alone", "beside"])
@pytest.mark.parametrize("index", ["0", "1", "", True, False, 0.5, [], [0], {}, {"0": 0}], ids=repr)
def test_an_index_that_is_no_whole_number(route: str, beside: list[Any], index: Any) -> None:
    ((_, seen),) = chat(route, chunk(choices=[of_choice(index, text="x"), *beside]))
    assert seen == DECODE


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("beside", [[], [{"index": 0, "delta": {}}]], ids=["alone", "beside"])
@pytest.mark.parametrize("index", [1, 2, -1, 1.0, 2**70, 1e300])
def test_an_index_of_another_choice(route: str, beside: list[Any], index: Any) -> None:
    assert chat(route, chunk(choices=[of_choice(index, text="x"), *beside])) == [CALL]


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("beside", [[], [{"index": 1, "delta": {}}]], ids=["alone", "beside"])
@pytest.mark.parametrize("index", [0, 0.0, None, MISSING], ids=["0", "0.0", "null", "missing"])
def test_an_index_of_the_first_choice(route: str, beside: list[Any], index: Any) -> None:
    seen = chat(route, chunk(choices=[of_choice(index, "", text="x"), *beside]))
    assert seen == [("text", "x"), CALL]


@pytest.mark.parametrize("route", CHAT)
def test_the_first_choice_is_read_when_another_stands_before_it_in_every_chunk(route: str) -> None:
    first = [fragment(0, "c_1", "lookup", '{"q":'), fragment(0, arguments='"a"}')]
    other = {"index": 1, "delta": {"tool_calls": [fragment(0, "c_9", "other", "{}")]}}
    chunks = [
        ev(chunk(choices=[other, {"index": 0, "delta": {"tool_calls": [each]}}])) for each in first
    ]
    ends = [chat_chunk(finish="tool_calls"), "data: [DONE]\n\n"]
    seen = events(route, [*chunks, *ends])
    assert [event for event in seen if event[0] == "call"] == [CALL]


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("index", [1, -1, 2**70])
def test_a_stream_that_never_holds_the_first_choice_is_not_whole(route: str, index: int) -> None:
    end = {"index": index, "delta": {}, "finish_reason": "stop"}
    chunks = [ev(chunk(choices=[of_choice(index, text="x")])), ev(chunk(choices=[end]))]
    seen = events(route, [*chunks, "data: [DONE]\n\n"])
    assert seen == [("error", "incomplete_stream"), ("end", "error")]


def two_calls(route: str, index: Any) -> list[Any]:
    """Two calls opened in turn, then all arguments in a piece with this index."""
    seen = events(
        route,
        [
            chat_chunk([fragment(0, "c_1", "lookup", "")]),
            chat_chunk([fragment(1, "c_2", "lookup", "")]),
            chat_chunk([fragment(index, arguments='{"q":"a"}')]),
            chat_chunk(finish="tool_calls"),
            "data: [DONE]\n\n",
        ],
    )
    return [event for event in seen if event[0] in ("call", "error", "raised")]


NO_INDEX = ["0", "1", "", True, False, 0.5, -1, -1.0, [], [0], {}, {"0": 0}, 2.0**53, 1e300]


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("index", [*NO_INDEX, float("inf")], ids=repr)
def test_a_piece_whose_index_is_no_whole_number(route: str, index: Any) -> None:
    assert two_calls(route, index) == [("error", DECODE)]


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize(
    ("index", "place"),
    [(0, 0), (0.0, 0), (1, 1), (1.0, 1), (None, 1), (MISSING, 1)],
    ids=["0", "0.0", "1", "1.0", "null", "missing"],
)
def test_control_a_piece_whose_index_says_its_call(route: str, index: Any, place: int) -> None:
    given: list[dict[str, str]] = [{}, {}]
    given[place] = {"q": "a"}
    assert two_calls(route, index) == [("call", "c_1", given[0]), ("call", "c_2", given[1])]


@pytest.mark.parametrize("route", CHAT)
@pytest.mark.parametrize("index", [0, None], ids=["index", "no-index"])
@pytest.mark.parametrize("call_id", [1, 0.5, True, False, [], ["c_1"], {}, {"a": 1}], ids=repr)
def test_a_piece_whose_id_is_no_text(route: str, index: Any, call_id: Any) -> None:
    piece = {**fragment(index, name="lookup", arguments="{}"), "id": call_id}
    seen = events(route, [chat_chunk([piece]), chat_chunk(finish="tool_calls")])
    assert [event for event in seen if event[0] in ("call", "error", "raised")] == [
        ("error", DECODE)
    ]


def claude(between: dict[str, Any], start: str = "content_block") -> list[Any]:
    """The same for an Anthropic stream; ``start`` is the key the block arrives under."""
    block = {"type": "tool_use", "id": "c_1", "name": "lookup", "input": {}}

    def piece(text: str) -> dict[str, Any]:
        return {"delta": {"type": "input_json_delta", "partial_json": text}}

    deltas = [piece('{"q":'), between, piece('"a"}')]
    seen = events(
        "anthropic",
        [
            ev({"type": "message_start", "message": {"id": "r1", "model": "m"}}),
            ev({"type": "content_block_start", "index": 0, start: block}),
            *(ev({"type": "content_block_delta", "index": 0, **each}) for each in deltas),
            ev({"type": "content_block_stop", "index": 0}),
            ev({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
            ev({"type": "message_stop"}),
        ],
    )
    return [event for event in seen if event[0] in ("call", "text", "error", "raised")]


@pytest.mark.parametrize(
    ("between", "code"),
    [
        ({"delta": {"type": "input_json_delta"}}, DECODE),
        ({"delta": {"type": "input_json_delta", "partial_json": None}}, DECODE),
        ({"delta": {"type": "input_delta", "partial_json": "1"}}, DECODE),
        ({"delta": {}}, DECODE),
        ({"delta": []}, DECODE),
        ({"delta": "x"}, DECODE),
        ({}, DECODE),
        ({"Delta": {"type": "input_json_delta", "partial_json": "1"}}, KEY),
    ],
    ids=["no-input", "input-null", "unknown", "empty", "list", "text", "missing", "spelling"],
)
def test_a_delta_at_a_tool_call_that_is_no_input(between: dict[str, Any], code: str) -> None:
    assert [event[1] for event in claude(between)] == [code]


def test_a_block_under_another_spelling() -> None:
    empty = {"delta": {"type": "input_json_delta", "partial_json": ""}}
    assert [event[1] for event in claude(empty, start="Content_Block")] == [KEY]


def test_control_an_empty_piece_and_a_key_outside_ascii_beside_it() -> None:
    delta = {"type": "input_json_delta", "partial_json": ""}
    assert claude({"delta": delta, NOT_ASCII: 1}) == [CALL]


def with_payload(route: str, payload: Any) -> list[Any]:
    """What the caller gets of one whole call, with this payload in its stream."""
    if route == "openai":
        done = {"type": "response.output_item.done", "item": function_call("fc_1", "c_1")}
        chunks = [ev(done), ev({"type": "response.completed", "response": {"id": "r1"}})]
    else:
        finish = "tool_use" if route == "anthropic" else "tool_calls"
        chunks = streamed(route, [("c_1", '{"q":"a"}')], finish)
    seen = events(route, [chunks[0], f"data: {json.dumps(payload)}\n\n", *chunks[1:]])
    return [event for event in seen if event[0] in ("call", "text", "error", "raised")]


@pytest.mark.parametrize("route", [*CHAT, "anthropic", "openai"])
@pytest.mark.parametrize("payload", [[{"choices": []}], [1], "x", 0, 1, True, False], ids=repr)
def test_a_payload_that_is_no_object(route: str, payload: Any) -> None:
    assert with_payload(route, payload) == [("error", DECODE)]


@pytest.mark.parametrize("route", [*CHAT, "anthropic", "openai"])
@pytest.mark.parametrize("payload", [None, "", [], {}], ids=repr)
def test_control_a_payload_that_holds_nothing(route: str, payload: Any) -> None:
    assert with_payload(route, payload) == [CALL]


@pytest.mark.parametrize("route", ["anthropic", "openai"])
@pytest.mark.parametrize(
    "event",
    [
        {"Type": "novel"},
        {"type": None, "TYPE": "novel"},
        {"type": ["content_block_delta"]},
        {"type": 1},
    ],
    ids=["key", "null-beside-it", "a-list", "a-number"],
)
def test_an_event_whose_type_cannot_be_read(route: str, event: dict[str, Any]) -> None:
    assert with_payload(route, event) == [("raised", KEY)]


@pytest.mark.parametrize(
    ("route", "kind"),
    [
        ("anthropic", "Content_block_delta"),
        ("anthropic", "content-block-stop"),
        ("openai", "Response.output_item.done"),
        ("openai", "response.output-item.done "),
    ],
)
def test_an_event_whose_type_is_spelled_another_way(route: str, kind: str) -> None:
    assert with_payload(route, {"type": kind}) == [("raised", KEY)]


@pytest.mark.parametrize("route", ["anthropic", "openai"])
@pytest.mark.parametrize("kind", ["ping", "content_block_novel", "response.output_item.novel"])
def test_control_an_event_of_a_kind_nobody_knows(route: str, kind: str) -> None:
    assert with_payload(route, {"type": kind}) == [CALL]


@pytest.mark.parametrize(
    ("event", "end"),
    [
        ({"Type": "content_block_start", "content_block": {"type": "fallback"}}, [("raised", KEY)]),
        ({"type": "content_block_start", "content_block": {"Type": "fallback"}}, [("raised", KEY)]),
        ({"type": "content_block_start", "content_block": {"type": "fallback"}}, []),
    ],
    ids=["event", "block", "control"],
)
def test_a_declined_call_when_the_fallback_is_spelled_another_way(
    event: dict[str, Any], end: list[Any]
) -> None:
    chunks = streamed("anthropic", [("c_1", '{"q":"a"}')], "tool_use")
    after = [ev({**event, "index": 1}), ev({"type": "content_block_stop", "index": 1})]
    seen = events("anthropic", [*chunks[:-2], *after, *chunks[-2:]])
    assert [event for event in seen if event[0] in ("call", "error", "raised")] == end


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("place", ["response", "item"])
def test_a_status_that_is_null_beside_another_spelling(form: str, place: str) -> None:
    unfinished = {"status": None, "Status": "incomplete"}
    call = function_call("fc_1", "c_1", **(unfinished if place == "item" else {}))
    response = {"id": "r1", "model": "m", **(unfinished if place == "response" else {})}
    if form == "whole":
        with pytest.raises(PrismError) as refused:
            answer("openai", {**response, "output": [call]})
        assert refused.value.code == KEY
        return
    done = ev({"type": "response.output_item.done", "item": call})
    seen = events("openai", [done, ev({"type": "response.completed", "response": response})])
    assert seen == [("raised", KEY)]


def responses(end: dict[str, Any]) -> tuple[list[Any], Any]:
    """The calls of a Responses stream whose one call is finished, and how it ends."""
    done = {"type": "response.output_item.done", "item": function_call("fc_1", "c_1")}
    seen = events("openai", [ev(done), ev({"type": "response.completed", **end})])
    return [event for event in seen if event[0] == "call"], seen[-1]


@pytest.mark.parametrize(
    ("listed", "given"),
    [("completed", True), (None, True), ("incomplete", False), ("in_progress", False)],
    ids=["completed", "not-listed", "incomplete", "in-progress"],
)
def test_what_the_response_says_of_a_call_whose_own_event_named_no_status(
    listed: str | None, given: bool
) -> None:
    output = [] if listed is None else [function_call("fc_1", "c_1", status=listed)]
    calls, end = responses({"response": {"id": "r1", "status": "completed", "output": output}})
    assert calls == ([CALL] if given else [])
    assert end == ("end", "stop" if given else "error")


@pytest.mark.parametrize(
    "end",
    [
        {"Response": {"id": "r1", "status": "incomplete"}},
        {"response": {"id": "r1", "Status": "incomplete"}},
        {"response": {"id": "r1", "status": "completed", "Output": []}},
    ],
    ids=["response", "status", "output"],
)
def test_the_end_of_a_response_under_another_spelling(end: dict[str, Any]) -> None:
    assert responses(end) == ([], ("raised", KEY))


def test_control_a_key_outside_ascii_on_a_response() -> None:
    end = {"response": {"id": "r1", "status": "completed", NOT_ASCII: 1}, NOT_ASCII: 1}
    assert responses(end) == ([CALL], ("end", "stop"))
