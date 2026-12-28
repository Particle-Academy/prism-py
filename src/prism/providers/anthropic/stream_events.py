"""Anthropic's stream, which needs MEMORY where OpenAI's does not."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from prism._php import data_get
from prism.enums import FinishReason
from prism.providers.anthropic.maps import (
    map_finish_reason,
    map_messages,
    refuse_unclear_block,
)
from prism.providers.replay_guards import (
    close_received_calls,
    is_empty_id,
    received_call_ids,
    received_tool_name,
    refuse_another_spelling,
    refuse_calls_sharing_an_id,
    refuse_calls_that_could_not_follow,
    refuse_unclear_keys,
    refuse_unclear_type,
)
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
from prism.streaming.failure_usage import StreamFailureUsageTracker
from prism.value_objects.messages import AssistantMessage, Message
from prism.value_objects.stream_failure_usage import StreamFailureUsage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.usage import Usage, usage_counts_missing

__all__ = ["AnthropicStreamMapper"]


@dataclass
class _Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    arrival: int = 0
    # Input sent with the start of the block: the call's input when it holds any.
    given: Any = None


#: The blocks that take no input, beside every "..._tool_result". A tool the provider
#: runs does, and an unknown block may.
_WITHOUT_INPUT = (
    "text",
    "thinking",
    "redacted_thinking",
    "fallback",
    "container_upload",
    "compaction",
    "mcp_tool_listing",
    "connector_text",
    "image",
    "document",
    "search_result",
)

#: The events read here. Any other is ignored.
_EVENT_TYPES = (
    "message_start",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
    "message_delta",
    "message_stop",
    "error",
)


class AnthropicStreamMapper:
    """Maps Anthropic's SSE payloads, carrying the state they assume.

    OpenAI repeats the identifiers on every event, so a payload can be mapped on
    its own and its mapper is a pure function. Anthropic does not: a
    ``content_block_delta`` carries only an INDEX, the message id arrived back
    at ``message_start``, the stop reason arrives at ``message_delta`` and the
    stream ends at ``message_stop``. Mapping one payload in isolation is
    impossible.

    So this is an object with state, and that difference is the provider's, not
    a design choice worth hiding. The alternative -- emitting events with empty
    ids, or an end event with no reason -- would keep the shape uniform by
    making the contents wrong.
    """

    def __init__(self, history: Sequence[Message] = ()) -> None:
        #: The request's messages: an id given to a call is distinct from theirs.
        self._history = list(history)
        self._message_id = ""
        self._stop: dict[str, Any] = {}
        # The last stop reason the stream named, None while it named none.
        self._reported: FinishReason | None = None
        self._usage: Usage | None = None
        self._blocks: dict[int, _Block] = {}
        self._message_stopped = False
        # Whether a content block was still open when message_stop arrived.
        self._open_at_stop = False
        # Every index a block of this message started under: one block each.
        self._indices: set[int] = set()
        self._arrivals = 0
        # The ids of the calls a message_start holds (None for no usable id), and of those
        # that arrived in a block. A repeated message_start adds none.
        self._announced: Counter[str | None] = Counter()
        self._arrived: Counter[str | None] = Counter()
        # Complete client tool calls by the order their block arrived in, held
        # until message_stop: a later fallback block can show they were declined.
        self._calls: dict[int, ToolCall] = {}
        self._last_fallback = -1
        self._failed = False
        self._finished = False
        self._final_usage_reported = False
        self._input_reported = False
        self._failure = StreamFailureUsageTracker("anthropic")

    def map(self, payload: dict[str, Any]) -> StreamEvent | None:
        # message_stop is terminal, and so is a failure: nothing after is read.
        if self._message_stopped or self._failed:
            return None
        self._failure.record(payload)
        refuse_unclear_type(payload, _EVENT_TYPES)
        kind = _str(payload.get("type"))

        if kind == "message_start":
            return self._message_start(payload)
        if kind == "content_block_start":
            return self._block_start(payload)
        if kind == "content_block_delta":
            return self._block_delta(payload)
        if kind == "content_block_stop":
            index = self._open_key(payload)
            block = None if index is None else self._blocks.get(index)
            event = self._block_stop(payload)
            if block is None or not isinstance(event, ToolCallEvent):
                return event
            # Calls are held until the message is complete (see finish()).
            if event.tool_call is not None:
                self._calls[block.arrival] = event.tool_call
            return None
        if kind == "message_delta":
            self._message_delta(payload)
            return None
        if kind == "message_stop":
            self._message_stopped = True
            # A message that stops with a block still open is not complete.
            self._open_at_stop = bool(self._blocks)
            return None
        if kind == "error":
            self._failed = True
            return ErrorEvent(
                code=_str(data_get(payload, "error.type")) or "unknown_error",
                message=_str(data_get(payload, "error.message"))
                or "The provider reported an error mid-stream.",
                recoverable=False,
                failure_usage=self.failure_usage(),
            )

        # `ping`, and anything Anthropic adds later. Ignored rather than fatal,
        # for the same reason the OpenAI mapper ignores what it does not know:
        # a provider's additive change must not become an outage.
        return None

    def stopped(self) -> bool:
        """Whether message_stop has arrived: the stream ends there."""
        return self._message_stopped

    def failed(self) -> bool:
        """Whether the stream has reported an error: it then ends, with no call."""
        return self._failed

    def finish(self) -> list[StreamEvent]:
        """The end of the stream, exactly once.

        At message_stop: the calls, then the end. A stream that ended without
        message_stop, or holding a call with a block still open there, is
        truncated and reports one error; one that failed reports no call. Either
        way it ends with finish reason error, no usage, and usage marked missing.

        :raises PrismError: ``duplicate_tool_call_id`` when two of the calls
            share an id, so no call is released
        """
        if self._finished:
            return []
        self._finished = True
        events: list[StreamEvent] = []
        # With no call of the serving model, a block left open loses nothing.
        started = [b.arrival for b in self._blocks.values() if b.type == "tool_use"]
        lost = self._open_at_stop and max([*self._calls, *started, -1]) > self._last_fallback
        if not self._failed and (not self._message_stopped or lost):
            self._failed = True
            events.append(
                ErrorEvent(
                    code="incomplete_stream",
                    message="The message stopped before every content block did."
                    if lost
                    else "The stream ended before Anthropic finished the message.",
                    recoverable=False,
                    failure_usage=self.failure_usage(),
                )
            )
        if not self._failed:
            serving = [
                self._calls[arrival]
                for arrival in sorted(self._calls)
                if arrival > self._last_fallback
            ]
            refuse_calls_sharing_an_id([call.id for call in serving])
            ids = received_call_ids([call.id for call in serving], self._history)
            serving = [replace(call, id=own) for call, own in zip(serving, ids, strict=True)]
            refuse_calls_that_could_not_follow(
                AssistantMessage("", serving), self._history, map_messages
            )
            if not self._announced <= self._arrived:
                # A call the message began with never arrived: none is given.
                events.append(self._malformed_block())
                serving = []
            # Every block of these calls was closed and the message stopped, so with
            # no stop reason named they are complete. Any other end but a finished one
            # may have cut the last call off.
            events.extend(
                ToolCallEvent(tool_call=call, message_id=self._message_id)
                for call in close_received_calls(serving, self._reported or FinishReason.STOP)
            )
        self._calls.clear()
        for block in self._blocks.values():
            if block.type == "text":
                events.append(TextCompleteEvent(text=block.text, message_id=self._message_id))
        self._blocks.clear()
        if self._failed:
            events.append(
                StreamEndEvent(finish_reason=FinishReason.ERROR, usage=None, usage_missing=True)
            )
        else:
            events.append(
                StreamEndEvent(
                    finish_reason=self._finish_reason(),
                    usage=self._usage if self._final_usage_reported else None,
                    usage_missing=not (self._final_usage_reported and self._input_reported),
                )
            )
        return events

    def failure_usage(self) -> StreamFailureUsage | None:
        return self._failure.snapshot()

    def decode_failure(self) -> ErrorEvent:
        self._failed = True
        return ErrorEvent(
            code="stream_decode_error",
            message="The stream contained invalid JSON.",
            recoverable=False,
            failure_usage=self.failure_usage(),
        )

    def _message_start(self, payload: dict[str, Any]) -> StreamEvent:
        self._message_id = _str(data_get(payload, "message.id"))
        content = data_get(payload, "message.content")
        ids = [
            _str(block.get("id"))
            for block in (content if isinstance(content, list) else [])
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        self._announced |= Counter(None if is_empty_id(own) else own for own in ids)
        usage = data_get(payload, "message.usage")

        if isinstance(usage, dict):
            self._input_reported = not usage_counts_missing(usage, ("input_tokens",))
            self._usage = Usage(
                prompt_tokens=_int(usage.get("input_tokens")),
                completion_tokens=_int(usage.get("output_tokens")),
                cache_write_input_tokens=usage.get("cache_creation_input_tokens"),
                cache_read_input_tokens=usage.get("cache_read_input_tokens"),
                thought_tokens=data_get(usage, "output_tokens_details.thinking_tokens"),
                cache_write_5m_input_tokens=data_get(
                    usage, "cache_creation.ephemeral_5m_input_tokens"
                ),
                cache_write_1h_input_tokens=data_get(
                    usage, "cache_creation.ephemeral_1h_input_tokens"
                ),
            )

        return StreamStartEvent(model=_str(data_get(payload, "message.model")))

    def _malformed_block(self) -> StreamEvent:
        """A block event that cannot be placed fails the stream, with no call."""
        self._failed = True
        return ErrorEvent(
            code="stream_decode_error",
            message="The stream sent a content block event that could not be matched to one block.",
            recoverable=False,
            failure_usage=self.failure_usage(),
        )

    def _block_start(self, payload: dict[str, Any]) -> StreamEvent | None:
        index = _block_index(payload)
        # A block with no index is accepted while no other is open: what follows
        # can only be for it. Its key is below every index.
        if "index" not in payload and not self._blocks:
            index = -2 - self._arrivals
        if index is None or index in self._indices:
            return self._malformed_block()
        self._indices.add(index)
        arrival = self._arrivals
        self._arrivals += 1
        block = payload.get("content_block")
        refuse_another_spelling(payload, ("index", "content_block"))
        # A block that cannot be read may be a call.
        if not isinstance(block, dict):
            return self._malformed_block()
        refuse_unclear_block(block)
        kind = _str(block.get("type"))

        # A fallback counts from where it arrives: the calls that arrived
        # before it were declined, whether or not its block ever stops.
        if kind == "fallback":
            self._last_fallback = arrival
        if kind == "tool_use":
            own = _str(block.get("id"))
            self._arrived[None if is_empty_id(own) else own] += 1
        self._blocks[index] = _Block(
            type=kind,
            id=_str(block.get("id")),
            name=_str(block.get("name")),
            arrival=arrival,
            given=block.get("input"),
        )

        # A text block opening is worth announcing; a tool block opening is not,
        # because the tool call is only meaningful once its arguments arrive.
        return TextStartEvent(message_id=self._message_id) if kind == "text" else None

    def _open_key(self, payload: dict[str, Any]) -> int | None:
        """The open block a delta or a stop is for, or None when it cannot be told.

        Its index, or the only open block when it has none. With no block open
        that is -1, which no block has.
        """
        if "index" in payload:
            return _block_index(payload)
        return None if len(self._blocks) > 1 else next(iter(self._blocks), -1)

    def _block_delta(self, payload: dict[str, Any]) -> StreamEvent | None:
        index = self._open_key(payload)
        if index is None:
            return self._malformed_block()
        block = self._blocks.get(index)
        refuse_another_spelling(payload, ("index", "delta"))
        delta = payload.get("delta")

        call = block is not None and block.type == "tool_use"
        if not isinstance(delta, dict):
            return self._malformed_block() if delta or call else None
        refuse_unclear_keys(delta, ("partial_json",), kind="input_json_delta")
        if block is None or _takes_no_input(block.type):
            # Tool input that is dropped would leave a call without it, whatever its type.
            piece = delta.get("partial_json")
            if delta.get("type") == "input_json_delta" or piece not in (None, ""):
                return self._malformed_block()
        if block is None:
            return None
        # Anything but input at a tool call's block could be input that is dropped.
        if call and (delta.get("type") != "input_json_delta" or delta.get("partial_json") is None):
            return self._malformed_block()

        # Text and tool arguments arrive through the same event with different
        # delta types. Both accumulate; only text is worth emitting per chunk,
        # because a half-parsed JSON fragment is not something a caller can use.
        if _str(delta.get("type")) == "text_delta":
            text = _str(delta.get("text"))
            block.text += text
            return TextDeltaEvent(delta=text, message_id=self._message_id)

        if _str(delta.get("type")) == "input_json_delta":
            piece = delta.get("partial_json")
            # A call whose start held its input takes no more: joining the two could
            # run it on input the start never gave. An empty piece adds none.
            if call and _holds_input(block.given) and piece != "":
                return self._malformed_block()
            block.text = ToolCall.append_argument_fragment(block.text, piece)

        return None

    def _block_stop(self, payload: dict[str, Any]) -> StreamEvent | None:
        index = self._open_key(payload)
        if index is None:
            return self._malformed_block()
        block = self._blocks.get(index)

        if block is None:
            return None

        del self._blocks[index]

        # Truthful because it was accumulated. Anthropic's `content_block_stop`
        # carries no text of its own, so emitting a complete event without the
        # memory above would mean emitting an empty one.
        if block.type == "text":
            return TextCompleteEvent(text=block.text, message_id=self._message_id)

        # Only a client tool call is a tool call: a tool the provider runs, its
        # result, thinking and the fallback marker are not. A subclass can
        # leave a call out here.
        if block.type == "tool_use":
            # Anthropic opens every call with an empty input and sends it in
            # deltas. A proxy may send it whole with the start instead.
            held = _holds_input(block.given)
            given = ToolCall.storable_arguments(block.given) if held else block.text
            call = ToolCall(id=block.id, name=received_tool_name(block.name), arguments=given)
            return ToolCallEvent(tool_call=call, message_id=self._message_id)
        return None

    def _message_delta(self, payload: dict[str, Any]) -> None:
        delta = payload.get("delta")

        if isinstance(delta, dict):
            self._stop = delta
            if delta.get("stop_reason") is not None:
                self._reported = map_finish_reason(delta)

        # Anthropic reports output tokens here rather than at message_stop, and
        # reports them CUMULATIVELY, so the last one wins rather than summing.
        usage = payload.get("usage")

        if isinstance(usage, dict):
            # Restated counters replace cumulative values; sparse deltas retain
            # earlier reports, including cache lifetimes from message_start.
            if isinstance(usage.get("output_tokens"), int):
                self._final_usage_reported = True
            if not usage_counts_missing(usage, ("input_tokens",)):
                self._input_reported = True
            carried = self._usage

            def counter(key: str, previous: int | None) -> int | None:
                value = data_get(usage, key)
                return previous if value is None else _int(value)

            cache_write_total = counter(
                "cache_creation_input_tokens", carried.cache_write_input_tokens if carried else None
            )
            cache_write_report = (
                carried
                if carried is not None and cache_write_total == carried.cache_write_input_tokens
                else None
            )

            self._usage = Usage(
                prompt_tokens=counter("input_tokens", carried.prompt_tokens if carried else 0) or 0,
                completion_tokens=counter(
                    "output_tokens", carried.completion_tokens if carried else 0
                )
                or 0,
                cache_write_input_tokens=cache_write_total,
                cache_read_input_tokens=counter(
                    "cache_read_input_tokens", carried.cache_read_input_tokens if carried else None
                ),
                thought_tokens=counter(
                    "output_tokens_details.thinking_tokens",
                    carried.thought_tokens if carried else None,
                ),
                cost=carried.cost if carried else None,
                cache_write_5m_input_tokens=counter(
                    "cache_creation.ephemeral_5m_input_tokens",
                    cache_write_report.cache_write_5m_input_tokens if cache_write_report else None,
                ),
                cache_write_1h_input_tokens=counter(
                    "cache_creation.ephemeral_1h_input_tokens",
                    cache_write_report.cache_write_1h_input_tokens if cache_write_report else None,
                ),
            )

    def _finish_reason(self) -> FinishReason:
        if self._failed:
            return FinishReason.ERROR

        if "stop_reason" not in self._stop:
            return FinishReason.STOP

        return map_finish_reason(self._stop)


def _takes_no_input(kind: str) -> bool:
    return kind in _WITHOUT_INPUT or kind.endswith("tool_result")


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _int(value: Any) -> int:
    return value if isinstance(value, int) else 0


def _holds_input(value: Any) -> bool:
    """Whether a block's start input is input: anything but {}, [], "", null or none."""
    return not (value is None or (isinstance(value, (dict, list, str)) and len(value) == 0))


def _block_index(payload: dict[str, Any]) -> int | None:
    """A block event's index: a non-negative integer, else None."""
    index = payload.get("index")
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        return index
    return None
