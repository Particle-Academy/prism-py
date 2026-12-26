"""Well-formed conversations send the same bytes as 0.12.0 sent.

``fixtures/wire-control-v0120.json`` was recorded by running
:mod:`wire_control_cases` on the 0.12.0 code. Every row is a conversation the
checks must let through: plain turns, calls answered in or out of order, steps
with several calls under distinct ids, stored content holding the turn's call,
and on Chat Completions and Mistral ids repeated across steps. The assertion
reads only the request body sent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.wire_control_cases import bodies

RECORDED: dict[str, str] = json.loads(
    (Path(__file__).parent / "fixtures" / "wire-control-v0120.json").read_text(encoding="utf-8")
)
CURRENT = bodies()


def test_the_same_rows_are_recorded() -> None:
    assert sorted(CURRENT) == sorted(RECORDED)


@pytest.mark.parametrize("label", sorted(RECORDED))
def test_the_body_sent_is_byte_identical_to_0_12_0(label: str) -> None:
    assert not RECORDED[label].startswith("REFUSED")
    assert CURRENT[label] == RECORDED[label]
