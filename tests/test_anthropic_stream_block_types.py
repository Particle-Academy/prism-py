"""On an Anthropic stream each block type alone, beside a client call, is no call.

The same thirteen block types as the TypeScript port's per-type stream rows
(prism-ts tests/fallback-calls.test.ts, "a %s block alone is no call event,
and the stream is not refused for it"): thinking, redacted_thinking,
server_tool_use, mcp_tool_use, web_search_tool_result, web_fetch_tool_result,
code_execution_tool_result, bash_code_execution_tool_result,
text_editor_code_execution_tool_result, tool_search_tool_result,
mcp_tool_result, container_upload and fallback. Beside them stand the other types
that Prism knows.

Assertions read only the events a caller receives.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.stream_fakes import STOP, block_json, block_start, block_stop, ev, received

from prism.providers.anthropic.replay import _DOCUMENTED
from prism.providers.anthropic.stream_events import _WITHOUT_INPUT


def _delta(index: int, delta: dict[str, Any]) -> str:
    return ev({"type": "content_block_delta", "index": index, "delta": delta})


BLOCKS: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = [
    (
        "thinking",
        {"type": "thinking", "thinking": "", "signature": ""},
        [
            {"type": "thinking_delta", "thinking": "t"},
            {"type": "signature_delta", "signature": "s"},
        ],
    ),
    ("redacted_thinking", {"type": "redacted_thinking", "data": "d"}, []),
    (
        "server_tool_use",
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        [{"type": "input_json_delta", "partial_json": '{"query":"x"}'}],
    ),
    (
        "mcp_tool_use",
        {
            "type": "mcp_tool_use",
            "id": "mcptoolu_1",
            "name": "search",
            "server_name": "s",
            "input": {},
        },
        [{"type": "input_json_delta", "partial_json": '{"q":"x"}'}],
    ),
    (
        "web_search_tool_result",
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
        [],
    ),
    (
        "web_fetch_tool_result",
        {"type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        [],
    ),
    (
        "code_execution_tool_result",
        {"type": "code_execution_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        [],
    ),
    (
        "bash_code_execution_tool_result",
        {"type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        [],
    ),
    (
        "text_editor_code_execution_tool_result",
        {
            "type": "text_editor_code_execution_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {},
        },
        [],
    ),
    (
        "tool_search_tool_result",
        {"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        [],
    ),
    (
        "mcp_tool_result",
        {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": []},
        [],
    ),
    (
        "advisor_tool_result",
        {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": {}},
        [],
    ),
    ("mcp_tool_listing", {"type": "mcp_tool_listing"}, []),
    ("connector_text", {"type": "connector_text", "text": "x"}, []),
    ("image", {"type": "image", "source": {}}, []),
    ("document", {"type": "document", "source": {}}, []),
    ("search_result", {"type": "search_result", "source": "s", "title": "t", "content": []}, []),
    ("container_upload", {"type": "container_upload", "file_id": "f"}, []),
    ("fallback", {"type": "fallback"}, []),
    (
        "compaction",
        {"type": "compaction", "content": ""},
        [{"type": "compaction_delta", "content": "c"}],
    ),
]

MESSAGE_START = ev(
    {
        "type": "message_start",
        "message": {"id": "msg_1", "model": "m", "usage": {"input_tokens": 1, "output_tokens": 0}},
    }
)
MESSAGE_DELTA = ev(
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}}
)


CALL = {"type": "tool_use", "id": "toolu_9", "name": "lookup", "input": {}}
NO_INPUT = [kind for kind, _, _ in BLOCKS if kind not in ("server_tool_use", "mcp_tool_use")]
NO_INPUT += ["text"]
TYPES: list[dict[str, Any]] = [
    {"type": "input_json_delta"},
    {},
    {"type": "new_delta"},
    {"type": "text_delta", "text": "x"},
]
TYPED = pytest.mark.parametrize("typed", TYPES, ids=["its-type", "none", "unknown", "another"])


@TYPED
@pytest.mark.parametrize("indexed", [True, False], ids=["its-index", "the-only-open-block"])
@pytest.mark.parametrize("kind", NO_INPUT)
def test_tool_input_at_a_block_that_takes_none_fails_the_stream(
    kind: str, indexed: bool, typed: dict[str, Any]
) -> None:
    piece = {**typed, "partial_json": '{"q":"z"}'}
    delta = {"type": "content_block_delta", **({"index": 1} if indexed else {}), "delta": piece}
    chunks = [MESSAGE_START, block_start(0, CALL), block_stop(0), block_start(1, {"type": kind})]
    events, _ = received([*chunks, ev(delta), block_stop(1), MESSAGE_DELTA, STOP])
    assert ("error", "stream_decode_error") in events
    assert not [event for event in events if event[0] == "call"]


def test_every_type_that_prism_knows_has_its_rows() -> None:
    rows = {kind for kind, _, _ in BLOCKS} | {"text", "tool_use"}
    assert rows == _DOCUMENTED | set(_WITHOUT_INPUT)


@TYPED
def test_tool_input_at_a_block_that_is_not_open_fails_the_stream(typed: dict[str, Any]) -> None:
    piece = _delta(0, {**typed, "partial_json": '{"q":"z"}'})
    chunks = [MESSAGE_START, block_start(0, CALL), block_stop(0), piece, MESSAGE_DELTA, STOP]
    events, _ = received(chunks)
    assert ("error", "stream_decode_error") in events
    assert not [event for event in events if event[0] == "call"]


@pytest.mark.parametrize("start", [{"content_block": each} for each in (None, "x", [CALL])] + [{}])
def test_a_block_that_is_no_object_fails_the_stream(start: dict[str, Any]) -> None:
    unread = ev({"type": "content_block_start", "index": 1, **start})
    chunks = [MESSAGE_START, block_start(0, CALL), block_stop(0), unread]
    events, _ = received([*chunks, block_json(1, "{}"), block_stop(1), MESSAGE_DELTA, STOP])
    assert ("error", "stream_decode_error") in events
    assert not [event for event in events if event[0] == "call"]


@pytest.mark.parametrize("kind", ["not-open", "text", "server_tool_use", "mcp_tool_use", "new"])
@pytest.mark.parametrize("typed", [{}, {"type": "new_delta"}], ids=["none", "unknown"])
def test_control_an_unknown_delta_that_holds_no_input_for_a_call_is_left_alone(
    kind: str, typed: dict[str, Any]
) -> None:
    takes_input = kind not in ("not-open", "text")
    pieces = [{**typed, "value": 1}, {**typed, "partial_json": "{}" if takes_input else ""}]
    beside = [_delta(1, piece) for piece in pieces]
    if kind != "not-open":
        beside = [block_start(1, {"type": kind}), *beside, block_stop(1)]
    chunks = [MESSAGE_START, block_start(0, CALL), block_json(0, '{"q":"z"}'), block_stop(0)]
    events, _ = received([*chunks, *beside, MESSAGE_DELTA, STOP])
    assert [event for event in events if event[0] in ("call", "error", "raised")] == [
        ("call", "toolu_9", "lookup")
    ]


def test_control_tool_input_at_a_block_of_an_unknown_kind_is_left_alone() -> None:
    call = {"type": "tool_use", "id": "toolu_9", "name": "lookup", "input": {}}
    chunks = [MESSAGE_START, block_start(0, {"type": "new_block"}), block_json(0, "{}")]
    chunks += [block_stop(0), block_start(1, call), block_json(1, '{"q":"z"}'), block_stop(1)]
    events, _ = received([*chunks, MESSAGE_DELTA, STOP])
    assert [event for event in events if event[0] in ("call", "error")] == [
        ("call", "toolu_9", "lookup")
    ]


def test_control_a_web_search_and_its_result_leave_the_call_after_them() -> None:
    blocks = {name: (block, deltas) for name, block, deltas in BLOCKS}
    chunks = [MESSAGE_START]
    for at, name in enumerate(("server_tool_use", "web_search_tool_result")):
        block, deltas = blocks[name]
        chunks += [block_start(at, block), *[_delta(at, each) for each in deltas], block_stop(at)]
    chunks += [block_start(2, CALL), block_json(2, '{"q":"z"}'), block_stop(2)]
    events, _ = received([*chunks, MESSAGE_DELTA, STOP])
    assert [event for event in events if event[0] in ("call", "error", "raised")] == [
        ("call", "toolu_9", "lookup")
    ]


@pytest.mark.parametrize(
    ("block", "deltas"), [(b, d) for _, b, d in BLOCKS], ids=[name for name, _, _ in BLOCKS]
)
def test_a_block_alone_is_no_call_event_and_the_stream_is_not_refused_for_it(
    block: dict[str, Any], deltas: list[dict[str, Any]]
) -> None:
    chunks = [MESSAGE_START, block_start(0, block), *[_delta(0, d) for d in deltas], block_stop(0)]
    chunks += [
        block_start(1, {"type": "tool_use", "id": "toolu_9", "name": "lookup", "input": {}}),
        block_json(1, '{"q":"z"}'),
        block_stop(1),
        MESSAGE_DELTA,
        STOP,
    ]
    events, _ = received(chunks)
    assert [e for e in events if e[0] == "call"] == [("call", "toolu_9", "lookup")]
    assert [e for e in events if e[0] in ("error", "raised")] == []
    assert events[-1][0] == "end"
