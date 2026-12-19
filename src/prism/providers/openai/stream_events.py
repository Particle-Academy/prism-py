"""Map one OpenAI Responses SSE payload to zero or one port events."""

from __future__ import annotations

from typing import Any

from prism._php import data_get
from prism.enums import FinishReason
from prism.errors import PrismError
from prism.providers.openai.maps import received_function_call
from prism.streaming.events import (
    ErrorEvent,
    StreamEndEvent,
    StreamEvent,
    StreamStartEvent,
    TextCompleteEvent,
    TextDeltaEvent,
    TextStartEvent,
    ToolCallEvent,
)
from prism.value_objects.stream_failure_usage import StreamFailureUsage
from prism.value_objects.usage import Usage

__all__ = ["StreamedCalls", "map_stream_event"]


#: The fields that say which call an item is: what opened it must close it.
_IDENTITY = ("type", "id", "call_id", "name")


class StreamedCalls:
    """What each streamed item opened with, and the arguments streamed for it.

    A call is closed by ``response.output_item.done``; what opened it and what
    closed it must be the same call, and the arguments it closed with the
    arguments streamed for it. Arguments streamed for no open item belong to
    no call.
    """

    def __init__(self) -> None:
        self._opened: dict[Any, dict[str, Any]] = {}
        self._streamed: dict[Any, str] = {}
        self._closed: set[Any] = set()

    def check(self, payload: dict[str, Any]) -> None:
        """Check one payload against what came before it.

        :raises PrismError: ``unreplayable_stored_content`` when an item closes
            as another call than it opened as; ``malformed_tool_call_arguments``
            when a call closes with other arguments than were streamed for it,
            or arguments arrive for no open call.
        """
        kind = payload.get("type")
        if kind == "response.output_item.added":
            item = payload.get("item")
            at = payload.get("output_index")
            if isinstance(item, dict):
                self._opened[at] = item
                self._streamed[at] = ""
                self._closed.discard(at)
        elif kind == "response.function_call_arguments.delta":
            at = self._open_item_of(payload)
            if any(
                other != at and other not in self._closed and item.get("type") == "function_call"
                for other, item in self._opened.items()
            ):
                # Arguments arriving while another call is open cannot be told
                # to belong to the one they name rather than to both.
                raise PrismError.malformed_tool_call_arguments(_str(self._opened[at].get("name")))
            delta = payload.get("delta")
            self._streamed[at] += delta if isinstance(delta, str) else "]"
        elif kind == "response.function_call_arguments.done":
            at = self._open_item_of(payload)
            given = payload.get("arguments")
            if self._streamed[at] != "" and given != self._streamed[at]:
                raise PrismError.malformed_tool_call_arguments(_str(self._opened[at].get("name")))
        elif kind == "response.output_item.done":
            self._close(payload)

    def _open_item_of(self, payload: dict[str, Any]) -> Any:
        at = payload.get("output_index")
        opened = self._opened.get(at)
        if (
            opened is None
            or at in self._closed
            or opened.get("type") != "function_call"
            or payload.get("item_id") not in (None, opened.get("id"))
        ):
            raise PrismError.malformed_tool_call_arguments("")
        return at

    def _close(self, payload: dict[str, Any]) -> None:
        at = payload.get("output_index")
        item = payload.get("item")
        opened = self._opened.get(at)
        if opened is None or not isinstance(item, dict) or at in self._closed:
            return
        self._closed.add(at)
        if any(opened.get(field) != item.get(field) for field in _IDENTITY if field in opened):
            raise PrismError.unreplayable_stored_content()
        # The arguments streamed for it, else those it opened with: the item
        # must close with them, never without them.
        streamed = self._streamed.get(at, "")
        if streamed == "" and isinstance(opened.get("arguments"), str):
            streamed = opened["arguments"]
        if streamed != "" and item.get("arguments") != streamed:
            raise PrismError.malformed_tool_call_arguments(_str(item.get("name")))


def map_stream_event(
    payload: dict[str, Any], failure_usage: StreamFailureUsage | None = None
) -> StreamEvent | None:
    """Return the event this payload means, or ``None``.

    RETURNS NONE FOR ANYTHING IT DOES NOT RECOGNISE, on purpose. OpenAI adds
    event types without warning, and a mapper that raised on an unknown
    ``type`` would turn a provider's additive change into an outage for every
    consumer. A stream that silently ignores an event it cannot use still
    delivers the text; one that raises delivers nothing.
    """
    kind = _str(payload.get("type"))

    if kind == "response.created":
        model = _str(data_get(payload, "response.model")) or _str(payload.get("model"))
        return StreamStartEvent(model=model)

    if kind == "response.output_item.added":
        message_id = _str(payload.get("item_id")) or _str(payload.get("id"))
        return TextStartEvent(message_id=message_id)

    if kind == "response.output_text.delta":
        return TextDeltaEvent(
            delta=_str(payload.get("delta")),
            message_id=_str(payload.get("item_id")),
        )

    if kind == "response.output_text.done":
        return TextCompleteEvent(
            text=_str(payload.get("text")),
            message_id=_str(payload.get("item_id")),
        )

    if kind == "response.output_item.done":
        return _tool_call(payload)

    if kind in ("error", "response.failed"):
        return ErrorEvent(
            code=_str(data_get(payload, "error.code")) or "unknown_error",
            message=_str(data_get(payload, "error.message"))
            or "The provider reported an error mid-stream.",
            failure_usage=failure_usage,
        )

    if kind in ("response.completed", "response.incomplete"):
        return StreamEndEvent(
            finish_reason=_finish_reason(payload),
            usage=_usage(payload),
        )

    return None


def _tool_call(payload: dict[str, Any]) -> StreamEvent | None:
    item = payload.get("item")

    # Only function calls become tool-call events. `output_item.done` also
    # closes ordinary message items, and treating those as tool calls would
    # invent one per assistant turn.
    if not isinstance(item, dict) or item.get("type") != "function_call":
        return None

    return ToolCallEvent(
        # The same call the complete reply gives: the call id minted once when
        # missing, the item id kept apart as the provider gave it.
        tool_call=received_function_call({**item, "name": _str(item.get("name"))}),
        message_id=_str(payload.get("item_id")) or _str(item.get("id")),
    )


def _finish_reason(payload: dict[str, Any]) -> FinishReason:
    # `incomplete_details` carries its own reason; the status does not say why.
    if _str(data_get(payload, "response.incomplete_details.reason")) == "max_output_tokens":
        return FinishReason.LENGTH

    status = _str(data_get(payload, "response.status"))

    if status == "completed":
        return FinishReason.STOP
    if status == "incomplete":
        return FinishReason.LENGTH

    return FinishReason.UNKNOWN


def _usage(payload: dict[str, Any]) -> Usage | None:
    raw = data_get(payload, "response.usage")

    if not isinstance(raw, dict):
        return None

    return Usage(
        prompt_tokens=_int(raw.get("input_tokens")),
        completion_tokens=_int(raw.get("output_tokens")),
    )


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _int(value: Any) -> int:
    return value if isinstance(value, int) else 0
