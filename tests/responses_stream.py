"""An OpenAI Responses reply holding given output items, whole or streamed."""

from __future__ import annotations

from typing import Any

from tests.reply_fakes import answer, events
from tests.stream_fakes import ev

__all__ = ["calls_handed_over", "function_call"]


def function_call(item_id: Any, call_id: Any, **more: Any) -> dict[str, Any]:
    """A call as the server sends it. An id that is None is left out."""
    ids = {"id": item_id, "call_id": call_id}
    item = {"type": "function_call", "name": "lookup", "arguments": '{"q":"a"}'}
    return {**item, **{key: value for key, value in ids.items() if value is not None}, **more}


def calls_handed_over(
    form: str, items: list[dict[str, Any]], **response: Any
) -> tuple[list[tuple[str, str | None]], str]:
    """The id and result id of each call an application gets, and how the reply ends."""
    body = {"id": "r1", "model": "m", "output": items, **response}
    if form == "whole":
        got = answer("openai", body)
        return [(call.id, call.result_id) for call in got.tool_calls], got.finish_reason.value
    chunks = [ev({"type": "response.output_item.done", "item": item}) for item in items]
    out = events("openai", [*chunks, ev({"type": "response.completed", "response": body})])
    return [(event[1], None) for event in out if event[0] == "call"], out[-1][1]
