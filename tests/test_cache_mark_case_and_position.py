"""A mark key in any ASCII case is a mark; a tool result is known by its position.

Entered where a caller enters (``as_text`` and ``as_stream``), the wire body
recorded, so what is asserted is what was sent and what was reported.
"""

from __future__ import annotations

import contextlib
import json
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
)
from test_tool_output_marks import (
    ANTHROPIC_OK,
    ROUTES,
    Recorder,
    _line,
    _stripped_lines,
    recorder,
)

__all__ = ["recorder"]

_MARK = {"type": "ephemeral"}

#: Every ASCII case of the mark key, each one a mark.
_VARIANTS = ["cache_control", "Cache_Control", "CACHE_CONTROL", "cAcHe_CoNtRoL"]

#: Keys that only look like the mark key: a Greek omicron (U+03BF) for the o,
#: a fullwidth c (U+FF43), a trailing space, and no underscore. Data: only
#: ASCII A-Z is folded, never a Unicode lookalike.
_LOOKALIKES = [
    "cache_contr" + chr(0x03BF) + "l",
    chr(0xFF43) + "ache_control",
    "cache_control ",
    "cachecontrol",
]


def _keys_folding_to_the_mark(value: Any) -> int:
    count = 0
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, child in current.items():
                if (
                    isinstance(key, str)
                    and all(ord(char) < 0x80 for char in key)
                    and key.lower() == "cache_control"
                ):
                    count += 1
                stack.append(child)
        elif isinstance(current, list):
            stack.extend(current)
    return count


def _cased_output() -> dict[str, Any]:
    return {
        "Cache_Control": dict(_MARK),
        "rows": [{variant: dict(_MARK), "text": variant} for variant in _VARIANTS],
        "lookalikes": dict.fromkeys(_LOOKALIKES, 1),
    }


def _answered(output: Any) -> list[Any]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, output)]),
    ]


def _send(recorder: Recorder, route: Any, messages: list[Any], mode: str, hook: Any = None) -> Any:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = Prism.text().using(provider, model, dict(config)).with_messages(messages)
    if hook is not None:
        pending.with_on_cache_marks_dropped(hook)
    if mode == "stream":
        with contextlib.suppress(PrismError):
            for _event in pending.as_stream():
                pass
    else:
        pending.as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    return json.loads(body.decode("utf-8"))


def _decoded_tool_output(body: Any) -> list[Any]:
    """Every tool output in the body, a JSON string decoded, as JSON values."""
    found: list[Any] = []
    stack: list[Any] = [body]
    while stack:
        current = stack.pop()
        if isinstance(current, str) and current[:1] in ("{", "["):
            with contextlib.suppress(ValueError):
                found.append(json.loads(current))
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return found


# -- in tool output, the mark key in any ASCII case is removed ----------------


@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_the_mark_key_in_any_ascii_case_never_leaves_tool_output(
    recorder: Recorder, route: Any, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    heard: list[Any] = []
    with caplog.at_level("WARNING", logger="prism"):
        body = _send(recorder, route, _answered(_cased_output()), mode, heard.extend)

    assert _keys_folding_to_the_mark(body) == 0
    assert all(_keys_folding_to_the_mark(each) == 0 for each in _decoded_tool_output(body))
    # Five marks: one at the top, four in the rows; each counted once.
    assert [mark.to_dict() for mark in heard] == [
        {
            "origin": "tool_output",
            "reason": "tool_output",
            "type": "tool_result",
            "id": "call_1",
            "step": 0,
        }
    ] * 5
    assert _stripped_lines(caplog) == [_line(5, "tool_result", "call_1")]


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_key_that_only_looks_like_the_mark_key_is_data(recorder: Recorder, route: Any) -> None:
    raw = json.dumps(_send(recorder, route, _answered(_cased_output()), "text"), ensure_ascii=False)

    for lookalike in _LOOKALIKES:
        assert json.dumps(lookalike, ensure_ascii=False)[1:-1] in raw or lookalike in raw


# -- a top-level case variant on a replayed object is refused -----------------


@pytest.mark.parametrize("variant", ["Cache_Control", "CACHE_CONTROL", "cache_Control"])
@pytest.mark.parametrize("position", ["content_blocks", "thinking_blocks"])
def test_a_replayed_block_with_the_mark_key_in_another_case_is_refused(
    recorder: Recorder, variant: str, position: str
) -> None:
    block: dict[str, Any] = (
        {"type": "text", "text": "t", variant: dict(_MARK)}
        if position == "content_blocks"
        else {"type": "thinking", "thinking": "t", "signature": "s", variant: dict(_MARK)}
    )
    recorder.reply = ANTHROPIC_OK
    with pytest.raises(PrismError) as refused:
        Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
            [UserMessage("q"), AssistantMessage("a", additional_content={position: [block]})]
        ).as_text()

    assert refused.value.code == "unreplayable_stored_content"
    assert recorder.requests == []


def test_a_replayed_output_item_with_the_mark_key_in_another_case_is_refused(
    recorder: Recorder,
) -> None:
    item = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "t"}],
        "Cache_Control": dict(_MARK),
    }
    with pytest.raises(PrismError) as refused:
        Prism.text().using("openai", "gpt-test").with_messages(
            [UserMessage("q"), AssistantMessage("a", additional_content={"output_items": [item]})]
        ).as_text()

    assert refused.value.code == "unreplayable_stored_content"
    assert recorder.requests == []


# -- a replayed tool result is known by its position --------------------------


def _answers(blocks: list[Any]) -> list[ToolResultMessage]:
    """A result for each stored client call no stored result answers: stored
    content carries no call of its own that nothing answers."""
    answered = {
        block.get("tool_use_id")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "tool_result"
    }
    results = [
        ToolResult(block["id"], str(block.get("name", "")), {}, "ok")
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") == "tool_use"
        and isinstance(block.get("id"), str)
        and block["id"] not in answered
    ]
    return [ToolResultMessage(results)] if results else []


def _replayed(recorder: Recorder, blocks: list[Any], hook: Any = None) -> Any:
    recorder.reply = ANTHROPIC_OK
    recorder.requests.clear()
    pending = (
        Prism.text()
        .using("anthropic", "claude-sonnet-5-5")
        .with_messages(
            [
                UserMessage("q"),
                AssistantMessage("a", additional_content={"content_blocks": blocks}),
                *_answers(blocks),
            ]
        )
    )
    if hook is not None:
        pending.with_on_cache_marks_dropped(hook)
    pending.as_text()
    body = recorder.requests[0].body
    assert body is not None
    return json.loads(body.decode("utf-8"))["messages"][1]["content"]


def test_a_block_with_a_tool_use_id_is_a_tool_result_whatever_its_type(
    recorder: Recorder,
) -> None:
    heard: list[Any] = []
    sent = _replayed(
        recorder,
        [
            {"type": "server_tool_use", "id": "srv_1", "name": "lookup", "input": {}},
            {
                "type": "odd_result",
                "tool_use_id": "srv_1",
                "content": [{"type": "text", "text": "x", "CACHE_CONTROL": dict(_MARK)}],
                "meta": {"cache_control": dict(_MARK)},
                "cache_control": dict(_MARK),
            },
        ],
        heard.extend,
    )

    assert _keys_folding_to_the_mark(sent[1]) == 0
    assert [mark.to_dict() for mark in heard] == [
        {
            "origin": "tool_output",
            "reason": "tool_output",
            "type": "odd_result",
            "id": "srv_1",
            "step": 0,
        }
    ] * 3  # its own mark is tool output too


def test_a_block_with_no_tool_use_id_and_no_result_type_loses_only_its_own_mark(
    recorder: Recorder,
) -> None:
    heard: list[Any] = []
    nested = {"type": "text", "text": "x", "cache_control": dict(_MARK)}
    sent = _replayed(
        recorder,
        [{"type": "odd", "content": [nested], "cache_control": dict(_MARK)}],
        heard.extend,
    )

    assert "cache_control" not in sent[0]
    assert sent[0]["content"] == [nested]
    assert heard == []


@pytest.mark.parametrize("kind", ["tool_use", "server_tool_use", "mcp_tool_use"])
def test_a_tool_use_input_is_never_touched(recorder: Recorder, kind: str) -> None:
    tool_input = {"cache_control": dict(_MARK), "Cache_Control": 1, "q": [{"CACHE_CONTROL": 2}]}
    sent = _replayed(
        recorder,
        [{"type": kind, "id": "use_1", "name": "lookup", "input": tool_input}],
    )

    assert json.dumps(sent[0]["input"]) == json.dumps(tool_input)


# -- each tool result's output is read once per call --------------------------


class _Counted:
    """Output JSON encodes through ``to_dict()``, counting how often it is asked."""

    def __init__(self) -> None:
        self.calls = 0

    def to_dict(self) -> Any:
        self.calls += 1
        # A different answer every time: what is reported must be what was sent.
        return {"n": self.calls, **({"cache_control": dict(_MARK)} if self.calls == 1 else {})}


@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_each_tool_result_is_read_once_per_call_for_the_body_and_the_report(
    recorder: Recorder, route: Any, mode: str
) -> None:
    output = _Counted()
    heard: list[Any] = []
    body = _send(recorder, route, _answered(output), mode, heard.extend)

    assert output.calls == 1
    assert len(heard) == 1
    sent = [each for each in _decoded_tool_output(body) if isinstance(each, dict) and "n" in each]
    raw = json.dumps(body)
    assert sent == [{"n": 1}] or '"n": 1' in raw.replace('\\"', '"')


@pytest.mark.parametrize(
    "kind", ["tool_use", "server_tool_use", "mcp_tool_use", "odd_use", "web_search_tool_result_use"]
)
@pytest.mark.parametrize("with_id", [False, True])
def test_only_the_input_of_a_use_block_is_exempt_every_other_mark_is_tool_output(
    recorder: Recorder, kind: str, with_id: bool
) -> None:
    # The input VALUE of a tool call is sent exactly as stored. Every other
    # key of the block (and all of any block holding a tool_use_id) is tool
    # output: its marks go, in any ASCII case at any depth, and are reported.
    heard: list[Any] = []
    tool_input = {"cache_control": dict(_MARK), "Cache_Control": 1, "q": [{"CACHE_CONTROL": 2}]}
    block: dict[str, Any] = {
        "type": kind,
        "id": "use_1",
        **({"tool_use_id": "use_0"} if with_id else {}),
        "name": "lookup",
        "input": tool_input,
        "content": [{"type": "text", "text": "t", "cache_control": dict(_MARK)}],
        "meta": {"CACHE_CONTROL": dict(_MARK)},
        "cache_control": dict(_MARK),
    }
    sent = _replayed(recorder, [block], heard.extend)

    assert json.dumps(sent[0]["input"]) == json.dumps(tool_input)
    rest = {key: value for key, value in sent[0].items() if key != "input"}
    assert _keys_folding_to_the_mark(rest) == 0
    assert list(sent[0]) == [key for key in block if key != "cache_control"]
    # Reported under its tool_use_id, else its id. Its own mark goes silently
    # unless it answers a call (a tool_use_id): then it is counted.
    expected = {
        "origin": "tool_output",
        "reason": "tool_output",
        "type": kind,
        "id": "use_0" if with_id else "use_1",
        "step": 0,
    }
    assert [mark.to_dict() for mark in heard] == [expected] * (3 if with_id else 2)


@pytest.mark.parametrize("kind", ["tool_result", "odd_tool_result", "web_search_tool_result"])
@pytest.mark.parametrize("with_id", [False, True])
def test_a_replayed_result_reports_every_mark_its_own_included_under_its_tool_use_id_or_id(
    recorder: Recorder, kind: str, with_id: bool
) -> None:
    heard: list[Any] = []
    block: dict[str, Any] = {
        "type": kind,
        "id": "use_1",
        **({"tool_use_id": "use_0"} if with_id else {}),
        "input": {"cache_control": dict(_MARK), "Cache_Control": 1, "q": [{"CACHE_CONTROL": 2}]},
        "content": [{"type": "text", "text": "t", "cache_control": dict(_MARK)}],
        "meta": {"CACHE_CONTROL": dict(_MARK)},
        "cache_control": dict(_MARK),
    }
    if not with_id:
        # Every result block names its call: one with no tool_use_id answers
        # nothing, and is refused before anything is sent.
        with pytest.raises(PrismError) as raised:
            _replayed(recorder, [block], heard.extend)
        assert raised.value.code == "invalid_tool_call_id"
        assert recorder.requests == []
        return
    # A client result answers a call of the request.
    call = [{"type": "tool_use", "id": "use_0", "name": "lookup", "input": {}}]
    sent = _replayed(recorder, [*(call if kind == "tool_result" else []), block], heard.extend)

    assert _keys_folding_to_the_mark(sent) == 0
    expected = {
        "origin": "tool_output",
        "reason": "tool_output",
        "type": kind,
        "id": "use_0" if with_id else "use_1",
        "step": 0,
    }
    assert [mark.to_dict() for mark in heard] == [expected] * 6


def test_a_block_with_a_tool_use_id_and_no_input_is_all_tool_output(recorder: Recorder) -> None:
    heard: list[Any] = []
    sent = _replayed(
        recorder,
        [
            {
                "type": "other_use",
                "tool_use_id": "x",
                "content": [{"type": "text", "text": "t", "cache_control": dict(_MARK)}],
            }
        ],
        heard.extend,
    )

    assert _keys_folding_to_the_mark(sent) == 0
    assert [mark.to_dict() for mark in heard] == [
        {
            "origin": "tool_output",
            "reason": "tool_output",
            "type": "other_use",
            "id": "x",
            "step": 0,
        }
    ]


# -- a second send of the same request reads its output again -----------------


@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_second_send_of_the_same_request_reads_and_strips_its_output_again(
    recorder: Recorder, route: Any, mode: str
) -> None:
    _name, provider, model, config, reply = route
    output: dict[str, Any] = {"v": 1}
    heard: list[list[Any]] = []
    pending = Prism.text().using(provider, model, dict(config)).with_messages(_answered(output))
    request = pending.to_request()
    request.report_cache_marks_to(lambda dropped: heard.append(list(dropped)))
    assert pending.provider is not None
    recorder.reply = reply

    def send() -> str:
        recorder.requests.clear()
        if mode == "stream":
            with contextlib.suppress(PrismError):
                for _event in pending.provider.stream(request):  # type: ignore[union-attr]
                    pass
        else:
            pending.provider.text(request)  # type: ignore[union-attr]
        assert len(recorder.requests) == 1
        body = recorder.requests[0].body
        assert body is not None
        return body.decode("utf-8")

    first = send()
    output["v"] = 2
    output["CACHE_CONTROL"] = dict(_MARK)
    second = send()

    assert "1" in first and _keys_folding_to_the_mark(json.loads(first)) == 0
    sent = [each for each in _decoded_tool_output(json.loads(second)) if isinstance(each, dict)]
    assert {"v": 2} in sent or '"v": 2' in second or '"v":2' in second
    assert _keys_folding_to_the_mark(json.loads(second)) == 0
    assert all(_keys_folding_to_the_mark(each) == 0 for each in sent)
    assert [[mark.to_dict() for mark in call] for call in heard] == [
        [
            {
                "origin": "tool_output",
                "reason": "tool_output",
                "type": "tool_result",
                "id": "call_1",
                "step": 0,
            }
        ]
    ]
