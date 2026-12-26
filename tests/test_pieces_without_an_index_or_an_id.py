"""Which call a streamed piece is for when it has no index and no id.

The shared cases are in test_streamed_calls_fixture.py. These are the ones they
leave out, on Chat Completions and Mistral. Assertions read only the events an
app gets.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import MISSING, chat_chunk, events, fragment

A, B, C = "call0000a", "call0000b", "call0000c"
START, END, WHOLE = '{"q":', "1}", '{"q":1}'
FULL = {"q": 1}
FAILS = "stream_decode_error"


def bare(arguments: str, name: str = "") -> Any:
    return fragment(MISSING, "", name, arguments)


def marked(call_id: str, name: str, arguments: str, index: Any = MISSING) -> Any:
    return fragment(index, call_id, name, arguments)


def joined(route: str, *chunks: list[Any]) -> Any:
    """The arguments of each call in order, or the code of the error."""
    sent = [*map(chat_chunk, chunks), chat_chunk(finish="tool_calls"), "data: [DONE]\n\n"]
    got = events(route, sent)
    failed = [event[1] for event in got if event[0] in ("error", "raised")]
    calls = [event[2] for event in got if event[0] == "call"]
    return calls if not failed else (failed[0] if not calls else (failed[0], calls))


BY_INDEX = [marked(A, "f", START, 0), marked(B, "f", START, 1)]
WITH_IDS = [marked(A, "f", START), marked(B, "f", START)]
MIXED = [marked(A, "f", START), bare(START, "f")]
TWO = [bare(END), bare(END)]


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param([BY_INDEX, TWO], FAILS, id="opened-by-index"),
        pytest.param([MIXED, TWO], FAILS, id="one-with-an-id-and-one-without"),
        pytest.param([WITH_IDS, [marked(A, "", END), bare(END)]], FAILS, id="beside-a-marked-one"),
        pytest.param(
            [WITH_IDS, [marked(C, "f", WHOLE)], TWO], FAILS, id="a-later-chunk-opened-one"
        ),
        pytest.param(
            [WITH_IDS, [marked(A, "", END)], [bare(WHOLE, "f")]],
            FAILS,
            id="with-a-name-after-a-piece-for-one",
        ),
        pytest.param([[bare(START, "f")], TWO], FAILS, id="two-after-one"),
        pytest.param(
            [[bare(WHOLE, "f")], [bare(WHOLE, "f"), bare(WHOLE, "f")]],
            [FULL, FULL, FULL],
            id="two-with-a-name-after-one",
        ),
        # Core runs no tool and asks for no approval: a call it does not give
        # cannot reach either. The control is the same call with its name.
        pytest.param([[bare(WHOLE)]], "invalid_tool_call_id", id="a-first-one-without-a-name"),
        pytest.param([[bare(WHOLE, "f")]], [FULL], id="a-first-one-with-a-name"),
    ],
)
def test_it_is_joined_only_when_one_call_can_be_meant(
    route: str, chunks: list[list[Any]], expected: Any
) -> None:
    assert joined(route, *chunks) == expected
