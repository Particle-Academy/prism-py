"""An Anthropic stream that opens a content block twice under one index fails, with no call.

Judged on the events an app gets. The words of a text block may have arrived before.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import events
from tests.stream_fakes import DELTA, START, STOP, TOOL, block_start, block_stop, call

TEXT = [block_start(0, {"type": "text", "text": ""}), block_stop(0)]


def got(chunks: list[str]) -> list[Any]:
    received = events("anthropic", [START, *chunks, DELTA, STOP])
    return [event for event in received if event[0] != "text-complete"]


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([block_start(0, TOOL), *call(0)], id="identical-while-open"),
        pytest.param([*call(0), *call(0)], id="identical-after-its-end"),
        pytest.param([block_start(0, {**TOOL, "id": "toolu_2"}), *call(0)], id="other-while-open"),
        pytest.param([*call(0), *call(0, "toolu_2")], id="other-after-its-end"),
        pytest.param([*TEXT, *call(0)], id="a-call-after-a-text"),
    ],
)
def test_the_stream_fails_and_gives_no_call(chunks: list[str]) -> None:
    assert got(chunks) == [("error", "stream_decode_error"), ("end", "error")]


def test_the_same_blocks_under_an_index_each_are_given() -> None:
    assert got([*call(0), *call(1, "toolu_2")]) == [
        ("call", "toolu_1", {"q": "a"}),
        ("call", "toolu_2", {"q": "a"}),
        ("end", "tool-calls"),
    ]
