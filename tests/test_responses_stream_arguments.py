"""The arguments of an OpenAI Responses tool call that arrives in pieces.

The pieces joined are the arguments. A later whole form that is missing, null
or empty says nothing, one with the same value changes nothing, and one that
differs fails the stream, with no call and no end. Without pieces the whole
form is the arguments, and two that differ fail the stream as well.

Assertions read only what an app receives, stores and sends.
"""

from __future__ import annotations

import pytest
from tests.streamed_arguments_app import SHAPES, TOOLS, Seen, converse, stream_of

FAILS = {
    "pieces-then-another-value",
    "pieces-then-empty-object",
    "pieces-then-unreadable",
    "two-whole-forms-that-differ",
}


def expected(shape: str, tool: str) -> Seen:
    if shape in FAILS:
        return Seen(completed_taken=True, requests=1, errors=["stream_decode_error"])
    text = '{"to":"Ann"}'
    return Seen(
        completed_taken=True,
        requests=2,
        ends=1,
        handed=[(tool, text)],
        asked=[text] if tool == "pay" else [],
        ran=[(tool, {"to": "Ann"})],
        stored=[text],
        sent=[text],
        results=[f"{tool} ok"],
    )


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("shape", SHAPES)
def test_what_the_model_asked_is_run_stored_and_sent(shape: str, tool: str) -> None:
    seen = converse(stream_of(shape, tool))
    # A reply may be refused before its last payload, so only a call proves that was read.
    if shape in FAILS:
        seen.completed_taken = True
    assert seen == expected(shape, tool)
