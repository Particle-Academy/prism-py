"""The dropped-marks hook: what a caller hears about the marks a request dropped.

Entered where a caller enters (``as_text``, ``as_stream``, ``as_structured``),
with the transport recorded, so what is asserted is what the hook heard and
what was, or was not, sent.
"""

from __future__ import annotations

import contextlib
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
from prism.cache_marks import DroppedBreakpoint, StrippedToolOutputMark
from prism.schema import ObjectSchema, StringSchema
from prism.value_objects import SystemMessage
from test_tool_output_marks import (
    ANTHROPIC_OK,
    CHAT_OK,
    Recorder,
    _line,
    _stripped_lines,
    recorder,
)

__all__ = ["recorder"]

_MARK = {"type": "ephemeral"}

#: One stripped tool output mark, in the shared shape, key order included.
TOOL_OUTPUT_MARK = {
    "origin": "tool_output",
    "reason": "tool_output",
    "type": "tool_result",
    "id": "call_1",
    "step": 0,
}

STRUCTURED_OK: dict[str, Any] = {
    **CHAT_OK,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": '{"a": "x"}'},
            "finish_reason": "stop",
        }
    ],
}

SCHEMA = ObjectSchema("result", "Result", (StringSchema("a", "A"),), ("a",))


def _conversation(output: Any = None) -> list[Any]:
    if output is None:
        output = {"rows": [{"text": "a", "cache_control": dict(_MARK)}], "cache_control": _MARK}
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, output)]),
    ]


def _shapes(calls: list[list[Any]]) -> list[list[dict[str, Any]]]:
    return [[mark.to_dict() for mark in call] for call in calls]


@pytest.mark.parametrize("mode", ["text", "stream", "structured"])
def test_hears_one_call_per_request_every_mark_at_step_0_in_the_shared_shape(
    recorder: Recorder, mode: str
) -> None:
    calls: list[list[Any]] = []
    recorder.reply = STRUCTURED_OK if mode == "structured" else CHAT_OK
    if mode == "structured":
        Prism.structured().using("mistral", "mistral-large-latest").with_schema(
            SCHEMA
        ).with_messages(_conversation()).with_on_cache_marks_dropped(
            lambda dropped: calls.append(list(dropped))
        ).as_structured()
    else:
        pending = (
            Prism.text()
            .using("mistral", "mistral-large-latest")
            .with_messages(_conversation())
            .with_on_cache_marks_dropped(lambda dropped: calls.append(list(dropped)))
        )
        if mode == "text":
            pending.as_text()
        else:
            with contextlib.suppress(PrismError):
                for _event in pending.as_stream():
                    pass

    assert len(recorder.requests) == 1
    assert len(calls) == 1
    assert [list(each.items()) for each in _shapes(calls)[0]] == [
        list(TOOL_OUTPUT_MARK.items())
    ] * 2


def test_is_never_called_for_a_request_with_nothing_dropped(recorder: Recorder) -> None:
    calls: list[list[Any]] = []
    recorder.reply = CHAT_OK
    Prism.text().using("mistral", "mistral-large-latest").with_messages(
        _conversation({"rows": [{"text": "a"}]})
    ).with_on_cache_marks_dropped(lambda dropped: calls.append(list(dropped))).as_text()

    assert len(recorder.requests) == 1
    assert calls == []


def _budget_drop(pending: Any) -> Any:
    """A 5m system mark ahead of a 1h automatic one: the automatic one breaks the order."""
    return pending.with_system_prompt(
        SystemMessage("s").with_provider_options({"cacheType": "ephemeral"})
    ).with_provider_options({"cache_control": {"type": "ephemeral", "ttl": "1h"}})


def test_hears_tool_output_and_a_budget_drop_of_one_request_in_one_call_before_the_send(
    recorder: Recorder,
) -> None:
    calls: list[list[Any]] = []
    sent_before_hook: list[int] = []
    recorder.reply = ANTHROPIC_OK

    def hook(dropped: list[Any]) -> None:
        sent_before_hook.append(len(recorder.requests))
        calls.append(list(dropped))

    _budget_drop(Prism.text().using("anthropic", "claude-sonnet-5-5")).with_messages(
        _conversation()
    ).with_on_cache_marks_dropped(hook).as_text()

    assert len(recorder.requests) == 1
    assert sent_before_hook == [0]
    assert _shapes(calls) == [
        [
            TOOL_OUTPUT_MARK,
            TOOL_OUTPUT_MARK,
            {"origin": "automatic", "location": "cache_control", "reason": "ttl_order", "step": 0},
        ]
    ]


def test_hears_a_replayed_server_tool_result_in_the_same_call(recorder: Recorder) -> None:
    calls: list[list[Any]] = []
    recorder.reply = ANTHROPIC_OK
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
    for _ in range(2):
        Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
            [UserMessage("q"), stored, UserMessage("n")]
        ).with_on_cache_marks_dropped(lambda dropped: calls.append(list(dropped))).as_text()

    # Each call is its own scope: the second call hears the replay again.
    replayed = {
        "origin": "tool_output",
        "reason": "tool_output",
        "type": "web_search_tool_result",
        "id": "srvtoolu_1",
        "step": 0,
    }
    assert _shapes(calls) == [[replayed], [replayed]]


def test_leaves_dropped_cache_marks_holding_everything_the_call_reported(
    recorder: Recorder,
) -> None:
    calls: list[list[Any]] = []
    recorder.reply = ANTHROPIC_OK
    pending = _budget_drop(Prism.text().using("anthropic", "claude-sonnet-5-5")).with_messages(
        _conversation()
    )
    request = pending.to_request()
    request.report_cache_marks_to(lambda dropped: calls.append(list(dropped)))
    pending.provider.text(request)

    assert len(calls) == 1
    flat = [mark for call in calls for mark in call]
    assert any(isinstance(mark, DroppedBreakpoint) for mark in flat)
    assert request.dropped_cache_marks() == flat
    assert request.dropped_cache_marks() == flat


@pytest.mark.parametrize("provider", ["mistral", "anthropic"])
@pytest.mark.parametrize("mode", ["text", "stream"])
def test_sends_nothing_when_it_raises_and_the_caller_gets_its_error_unchanged(
    recorder: Recorder, provider: str, mode: str
) -> None:
    recorder.reply = ANTHROPIC_OK if provider == "anthropic" else CHAT_OK
    raised = RuntimeError("the hook said no")

    def hook(_dropped: list[Any]) -> None:
        raise raised

    model = "claude-sonnet-5-5" if provider == "anthropic" else "mistral-large-latest"
    pending = (
        Prism.text()
        .using(provider, model)
        .with_messages(_conversation())
        .with_on_cache_marks_dropped(hook)
    )
    with pytest.raises(RuntimeError) as caught:
        if mode == "text":
            pending.as_text()
        else:
            for _event in pending.as_stream():
                pass

    assert caught.value is raised
    assert recorder.requests == []


def test_keeps_the_log_line_once_per_tool_result_hook_or_not(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    recorder.reply = CHAT_OK
    messages = _conversation()
    with caplog.at_level("WARNING", logger="prism"):
        for _ in range(2):
            Prism.text().using("mistral", "mistral-large-latest").with_messages(
                messages
            ).with_on_cache_marks_dropped(lambda _dropped: None).as_text()

    assert _stripped_lines(caplog) == [_line(2, "tool_result", "call_1")]


def test_each_mark_carries_step_0_and_its_dict_shape() -> None:
    assert StrippedToolOutputMark("tool_result", "call_1").to_dict() == TOOL_OUTPUT_MARK
    assert list(DroppedBreakpoint("derived", "system.0", "breakpoint_limit").to_dict()) == [
        "origin",
        "location",
        "reason",
        "step",
    ]
