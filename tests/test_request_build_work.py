"""The work of building a request grows with its size, not with its square.

Counted as the lines of the package that run, which is the same on every
machine; elapsed time is not. A request twice as large may run at most two and
a half times the lines. Arguments that contain themselves are refused at once.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from tests.replay_wire import send

import prism
from prism import AssistantMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage

PACKAGE = str(Path(prism.__file__).parent)


def lines_run(work: Callable[[], None]) -> int:
    """How many lines of the package ``work`` runs."""
    count = 0

    def line(frame: FrameType, event: str, _: Any) -> Any:
        nonlocal count
        count += event == "line"
        return line

    def entered(frame: FrameType, _event: str, _: Any) -> Any:
        return line if frame.f_code.co_filename.startswith(PACKAGE) else None

    before = sys.gettrace()
    sys.settrace(entered)
    try:
        work()
    finally:
        sys.settrace(before)
    return count


def lines_to_send(route: str, messages: list[Any]) -> int:
    def work() -> None:
        outcome = send(route, messages)
        assert outcome.body is not None, outcome.refused

    return lines_run(work)


def conversation(turns: int) -> list[Any]:
    messages: list[Any] = []
    for turn in range(turns):
        call = ToolCall(f"call{turn:05}", "lookup", '{"q":1}', f"call{turn:05}")
        result = ToolResult(call.id, call.name, {}, "ok", call.result_id)
        messages += [UserMessage("q"), AssistantMessage("", [call]), ToolResultMessage([result])]
    return [*messages, UserMessage("e")]


@pytest.mark.parametrize("route", ["openai", "anthropic", "chat_completions", "mistral"])
def test_twice_the_turns_take_about_twice_the_lines(route: str) -> None:
    lines_to_send(route, conversation(2))  # What runs only once is not counted.
    small, large = (lines_to_send(route, conversation(turns)) for turns in (400, 800))
    assert small > 400
    assert large / small < 2.5


def stored_call(route: str, size: int) -> list[Any]:
    """One call, also held in the stored content it is compared with."""
    given = {"q": [{"n": number} for number in range(size)]}
    call = ToolCall("call00001", "lookup", given, "call00001")
    if route == "openai":
        item = {"type": "function_call", "id": "call00001", "call_id": "call00001"}
        kept = {"output_items": [{**item, "name": "lookup", "arguments": json.dumps(given)}]}
    else:
        block = {"type": "tool_use", "id": "call00001", "name": "lookup", "input": given}
        kept = {"content_blocks": [block]}
    result = ToolResult(call.id, call.name, {}, "ok", call.result_id)
    turn = AssistantMessage("", [call], additional_content=kept)
    return [UserMessage("q"), turn, ToolResultMessage([result]), UserMessage("e")]


@pytest.mark.parametrize("route", ["openai", "anthropic"])
def test_twice_the_arguments_take_at_most_about_twice_the_lines(route: str) -> None:
    lines_to_send(route, stored_call(route, 1))
    small, large = (lines_to_send(route, stored_call(route, size)) for size in (300, 600))
    assert small > 300
    assert large / small < 2.5


REFUSES_AT_ONCE = """
from prism import PrismError, ToolCall
given = {}
given["a"] = given["b"] = given
try:
    ToolCall("c", "lookup", given).decoded_arguments()
except PrismError as error:
    print(error.code)
"""


def test_arguments_that_contain_themselves_twice_are_refused_at_once() -> None:
    # In a process of its own, so that not stopping is a failure of this case only.
    done = subprocess.run(
        [sys.executable, "-c", REFUSES_AT_ONCE], capture_output=True, text=True, timeout=30
    )
    assert (done.stdout.strip(), done.returncode) == ("malformed_tool_call_arguments", 0), (
        done.stderr
    )
