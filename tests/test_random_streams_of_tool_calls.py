"""Random streams of tool call pieces: each gives the calls that were meant, or fails.

The generator and the judge are the same in every language of the ecosystem, and
the check values here show that this copy is. The judge knows what the server
meant and holds no rule for joining pieces. A stream that reads as something else
than was meant counts as one of five named exceptions, and then every call the
exception does not concern still has to come out.

``PRISM_STREAM_SEED`` repeats a run.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from typing import Any, NamedTuple

import pytest
from tests.reply_fakes import chat_chunk
from tests.stream_fakes import ROUTES

from prism import Prism, PrismError
from prism.http import HttpRequest, HttpStreamResponse
from prism.streaming.events import ErrorEvent, ToolCallEvent

STREAMS = 5000
#: How many of them at least must reach what this test is about. The seed is new
#: each run: 40 seeds gave means of 2537, 2381, 3195, 1928, 1289 and 212, and each
#: floor lies seven or more standard deviations below its mean.
FLOORS = {
    "right": 2000,
    "failed": 2000,
    "several calls": 2800,
    "an unmarked piece in a later chunk": 1600,
    "several calls, right": 900,
    "an unmarked piece in a later chunk, right": 100,
}


class Piece(NamedTuple):
    call: int
    index: int | None
    id: str
    name: str
    text: str

    @property
    def unmarked(self) -> bool:
        return self.index is None and not self.id


Chunks = list[list[Piece]]
#: Name and joined text of each call, in order.
Calls = list[tuple[str, str]]


class Draws:
    """xorshift32."""

    def __init__(self, seed: int) -> None:
        self.state = seed or 1

    def __call__(self, below: int) -> int:
        x = self.state
        x ^= x << 13 & 0xFFFFFFFF
        x ^= x >> 17
        x ^= x << 5 & 0xFFFFFFFF
        self.state = x
        return x % below


def stream(r: Draws) -> tuple[Chunks, Calls]:
    """One stream and the calls its server meant. The order of the draws is part of it."""
    count = 1 + r(8)
    mode = r(4)
    reuse = r(16) == 0
    marks: list[int] = []
    names: list[str] = []
    texts: list[str] = []
    chunks: Chunks = []
    last = 0
    for at in range(count):
        first = not marks or (len(marks) < 4 and r(3) == 0)
        if first:
            call = len(marks)
            marks.append(r(call) if reuse and call else call)
            names.append("fgh"[r(3)])
            texts.append("")
        else:
            call = last if r(4) else r(len(marks))
        if mode == 0:
            has_index, has_id, has_name = True, first, first
        elif mode == 1:
            has_index, has_id, has_name = False, first or r(4) != 0, first
        elif mode == 2:
            has_index, has_id, has_name = False, False, first or r(4) == 0
        else:
            has_index, has_id = r(2) == 1, r(2) == 1
            has_name = r(8) != 0 if first else r(4) == 0
        piece = Piece(
            call,
            marks[call] if has_index else None,
            "abcd"[marks[call]] if has_id else "",
            names[call] if has_name else "",
            f"<{at}>",
        )
        texts[call] += piece.text
        last = call
        if at and r(2) == 0:
            if r(10) == 0:
                chunks.append([])
            chunks.append([])
        elif not at:
            chunks.append([])
        chunks[-1].append(piece)
    return chunks, list(zip(names, texts, strict=True))


def excused(chunks: Chunks) -> dict[int, set[int]]:
    """The exceptions of a stream, and the calls each concerns."""
    found: dict[int, set[int]] = {}
    begun: set[int] = set()
    owners: dict[int | str, int] = {}
    before: list[Piece] = []
    for chunk in filter(None, chunks):
        for piece in chunk:
            first = piece.call not in begun
            begun.add(piece.call)
            alone = len(chunk) == 1
            if piece.unmarked and alone and before and piece.call != before[-1].call:
                found.setdefault(3 if first else 1, set()).update({piece.call, before[-1].call})
            if piece.unmarked and piece.name and not first:
                if not alone or len({one.call for one in before}) > 1:
                    found.setdefault(5, set()).add(piece.call)
            for mark in (piece.index, piece.id or None):
                if mark is not None and owners.setdefault(mark, piece.call) != piece.call:
                    found.setdefault(4, set()).update({owners[mark], piece.call})
        before = chunk
    return found


def written(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def digest(lines: list[str]) -> str:
    return sha256("\n".join(lines).encode()).hexdigest()


def test_the_generator_is_the_shared_one() -> None:
    r = Draws(387)
    states = []
    for _ in range(5):
        r(1)
        states.append(r.state)
    assert states == [104616699, 912778, 170039764, 2048826968, 2473368818]
    r = Draws(387)
    sent = [stream(r)[0] for _ in range(STREAMS)]
    lines = [written(chunks) for chunks in sent]
    assert lines[1] == (
        '[[[0,null,"","h","<0>"]],[[1,null,"","f","<1>"]],'
        '[[1,null,"","","<2>"],[2,null,"","g","<3>"]]]'
    )
    assert sum(len(chunk) for chunks in sent for chunk in chunks) == 22383
    assert digest(lines[:100]) == "ed063cb1191e793aea4aa68f63d32195e56600c4a7e0b883bb66a7c78361aec7"
    assert digest(lines) == "505836c67c1e040f16297b52e69a598b1ff570690f8f70b52786ea6a15206254"
    excuses = [
        written({str(key): sorted(calls) for key, calls in sorted(excused(chunks).items())})
        for chunks in sent
    ]
    assert digest(excuses) == "5981727a73a9605c42eb0096b7cc59b4d887211ff9c9ba5d2c76b5bfc69ba6b5"


class Server:
    def __init__(self, chunks: Chunks) -> None:
        self.chunks = chunks

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        sent = []
        for chunk in self.chunks:
            fragments = []
            for piece in chunk:
                fragment: dict[str, Any] = {"type": "function"}
                if piece.index is not None:
                    fragment["index"] = piece.index
                if piece.id:
                    fragment["id"] = piece.id
                name = {"name": piece.name} if piece.name else {}
                fragments.append({**fragment, "function": {**name, "arguments": piece.text}})
            sent.append(chat_chunk(fragments))
        sent += [chat_chunk(finish="tool_calls"), "data: [DONE]\n\n"]
        return HttpStreamResponse(status=200, headers={}, chunks=iter(sent))


def received(route: str, chunks: Chunks) -> tuple[Calls, list[str]]:
    """The calls an app is given, and the codes of the errors."""
    provider, model, extra = ROUTES[route]
    config = {"api_key": "k", "stream_transport": Server(chunks), **extra}
    calls: Calls = []
    errors: list[str] = []
    try:
        for event in Prism.text().using(provider, model, config).with_prompt("p").as_stream():
            if isinstance(event, ToolCallEvent) and event.tool_call is not None:
                calls.append((event.tool_call.name, str(event.tool_call.arguments)))
            elif isinstance(event, ErrorEvent):
                errors.append(event.code)
    except PrismError as error:
        errors.append(str(error.code))
    return calls, errors


def judged(chunks: Chunks, meant: Calls, calls: Calls, errors: list[str]) -> str:
    """``failed``, ``right``, the numbers of its exceptions, or ``WRONG``."""
    if errors:
        return "failed" if len(errors) == 1 and not calls else "WRONG"
    if calls == meant:
        return "right"
    exceptions = excused(chunks)
    concerned = set().union(*exceptions.values())
    untouched = [call for at, call in enumerate(meant) if at not in concerned]
    # The texts differ from piece to piece, so no two calls are equal.
    if not exceptions or any(calls.count(call) != 1 for call in untouched):
        return "WRONG"
    return " + ".join(map(str, sorted(exceptions)))


@pytest.fixture(scope="module")
def seed() -> Iterator[int]:
    yield int(os.environ.get("PRISM_STREAM_SEED") or random.SystemRandom().randint(1, 2**32 - 1))


@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_every_stream_gives_the_calls_that_were_meant_or_fails(
    route: str, seed: int, capsys: pytest.CaptureFixture[str]
) -> None:
    with capsys.disabled():
        print(f"\nPRISM_STREAM_SEED={seed} {route}")
    r = Draws(seed)
    counts: Counter[str] = Counter()
    reached: Counter[str] = Counter()
    for number in range(1, STREAMS + 1):
        chunks, meant = stream(r)
        calls, errors = received(route, chunks)
        verdict = judged(chunks, meant, calls, errors)
        counts[verdict] += 1
        assert verdict != "WRONG", (seed, number, written(chunks), meant, calls, errors)
        later = any(piece.unmarked for chunk in chunks[1:] for piece in chunk)
        held = {"several calls": len(meant) > 1, "an unmarked piece in a later chunk": later}
        for name in (name for name, there in held.items() if there):
            reached[name] += 1
            reached[f"{name}, right"] += verdict == "right"
    with capsys.disabled():
        print(dict(counts.most_common()), dict(reached))
    assert sum(counts.values()) == STREAMS
    reached.update(right=counts["right"], failed=counts["failed"])
    assert {name: reached[name] for name in FLOORS if reached[name] < FLOORS[name]} == {}
