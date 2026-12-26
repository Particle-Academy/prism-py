"""A server sends a whole tool call again in one stream, with its name and its id.

On Chat Completions the last copy is the call. A name and an id that come with every
piece of one call clear nothing: its arguments are not whole before the last piece.
On Mistral all pieces are joined, and a call sent twice cannot be read.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import MISSING, UNUSABLE, chat_chunk, events, fragment

ID = "call0000a"
A, B = '{"q":"a"}', '{"q":"b"}'


def named(arguments: str, index: Any = 0) -> Any:
    return fragment(index, ID, "lookup", arguments)


def bare(arguments: str) -> Any:
    return fragment(0, "", "", arguments)


def given(route: str, *pieces: Any) -> list[Any]:
    """The calls an app gets, each with what its tool would run on, and any error."""
    chunks = [chat_chunk([piece]) for piece in pieces]
    seen = events(route, [*chunks, chat_chunk(finish="tool_calls"), "data: [DONE]\n\n"])
    return [event for event in seen if event[0] in ("call", "error", "raised")]


@pytest.mark.parametrize(
    ("pieces", "value"),
    [
        pytest.param([named(A), named(A)], "a", id="equal"),
        pytest.param([named(A), named(B)], "b", id="other-arguments"),
        pytest.param([named(B), named(B), named(A)], "a", id="three"),
        pytest.param([named(A, MISSING), named(B, MISSING)], "b", id="no-index"),
        pytest.param([named(A), named('{"q":'), bare('"b"}')], "b", id="in-pieces"),
        pytest.param([named(A), named('{"q":'), named('"b"}')], "b", id="in-named-pieces"),
        pytest.param([named('{"q":'), bare('"a"}'), named(B)], "b", id="the-first-in-pieces"),
    ],
)
def test_the_last_copy_is_the_call(pieces: list[Any], value: str) -> None:
    assert given("chat_completions", *pieces) == [("call", ID, {"q": value})]


@pytest.mark.parametrize("second", ["", " "], ids=["empty", "white-space"])
def test_a_copy_without_arguments_takes_nothing_away(second: str) -> None:
    assert given("chat_completions", named(A), named(second)) == [("call", ID, {"q": "a"})]


def test_a_name_and_an_id_with_every_piece_clear_nothing() -> None:
    pieces = [named(part) for part in ('{"q":', '{"r":1}', ',"s":', "{}", "}")]
    assert given("chat_completions", *pieces) == [("call", ID, {"q": {"r": 1}, "s": {}})]


@pytest.mark.parametrize(
    "second",
    [fragment(0, "", "lookup", B), fragment(0, ID, "", B)],
    ids=["no-id", "no-name"],
)
def test_a_second_copy_that_does_not_name_its_call_makes_it_unusable(second: Any) -> None:
    assert given("chat_completions", named(A), second) == [("call", ID, UNUSABLE)]


@pytest.mark.parametrize("more", ["null", "[]"])
def test_more_text_that_starts_no_object_is_no_copy(more: str) -> None:
    assert given("chat_completions", named(A), named(more)) == [("call", ID, UNUSABLE)]


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_control_another_id_at_the_index_fails_the_stream(route: str) -> None:
    second = fragment(0, "call0000b", "lookup", B)
    assert given(route, named(A), second) == [("error", "stream_decode_error")]


def test_control_two_copies_on_mistral_are_joined() -> None:
    assert given("mistral", named(A), named(B)) == [("call", ID, UNUSABLE)]
