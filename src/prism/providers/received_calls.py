"""The calls of one received response, each under its own id.

A response carrying two calls under one id cannot say which call a result
answers, so it is refused with ``duplicate_tool_call_id`` before anything
else is decided about it: before a reply that finished on tool calls is
refused, and on a stream before the repeat's event. The id compared is the
one results pair by: on OpenAI Responses the call id, elsewhere the call's
id. A call that came with no id is given its own, so it repeats none.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from prism.errors import ErrorCode, PrismError
from prism.streaming.events import StreamEvent, ToolCallEvent
from prism.value_objects.tool_call import ToolCall

__all__ = [
    "refuse_inexact_integers",
    "refuse_repeated_received_ids",
    "refuse_repeated_streamed_ids",
    "result_key",
]


def result_key(tool_call: ToolCall) -> Any:
    """The id a result names this call by: its result id when it has one, else its id."""
    result_id = tool_call.result_id
    return result_id if isinstance(result_id, str) and result_id != "" else tool_call.id


def refuse_repeated_received_ids(ids: Iterable[Any]) -> None:
    """Refuse when one id is given to two calls of a response.

    An id that is not a non-empty string is skipped: such a call is given an
    id of its own.

    :raises PrismError: ``duplicate_tool_call_id``
    """
    seen: set[str] = set()
    for value in ids:
        if not isinstance(value, str) or value == "":
            continue
        if value in seen:
            raise PrismError.duplicate_tool_call_id()
        seen.add(value)


def refuse_inexact_integers(tool_call: ToolCall) -> None:
    """Refuse a received call whose arguments hold an integer no float holds
    exactly, before it is handed on; any other reading of them is left to
    whoever runs the call.

    :raises PrismError: ``unsafe_integer``
    """
    try:
        tool_call.decoded_arguments()
    except PrismError as error:
        if error.code == ErrorCode.UNSAFE_INTEGER:
            raise


def refuse_repeated_streamed_ids(events: Iterator[StreamEvent]) -> Iterator[StreamEvent]:
    """The events of one streamed response, refused at the first call under an id
    an earlier call of it had, or holding an integer no float holds exactly: the
    earlier calls' events have been yielded; that call's never is.

    :raises PrismError: ``duplicate_tool_call_id``, ``unsafe_integer``
    """
    seen: set[Any] = set()
    try:
        for event in events:
            if isinstance(event, ToolCallEvent) and event.tool_call is not None:
                key = result_key(event.tool_call)
                if key in seen:
                    raise PrismError.duplicate_tool_call_id()
                seen.add(key)
                refuse_inexact_integers(event.tool_call)
            yield event
    finally:
        # Closed however this ends: refused, finished, or stopped by the caller.
        close = getattr(events, "close", None)
        if callable(close):
            close()
