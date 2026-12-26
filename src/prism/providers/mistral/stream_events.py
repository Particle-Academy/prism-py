"""Mapping Mistral's chat-completions stream onto shared events."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from prism._php import data_get
from prism.enums import FinishReason
from prism.providers.mistral.maps import map_messages
from prism.providers.replay_guards import (
    received_call_ids,
    refuse_calls_that_could_not_follow,
)
from prism.providers.streamed_calls import StreamedCalls, choice_and_delta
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
from prism.value_objects.usage import Usage, usage_counts_missing

__all__ = ["MistralStreamMapper"]

_FINISH_REASONS = {
    "stop": FinishReason.STOP,
    "tool_calls": FinishReason.TOOL_CALLS,
    "length": FinishReason.LENGTH,
    "model_length": FinishReason.LENGTH,
    "content_filter": FinishReason.CONTENT_FILTER,
}


class MistralStreamMapper:
    """Mistral's chat-completions stream, which needs MEMORY.

    Every chunk is a ``chat.completion.chunk`` carrying a ``delta`` and nothing
    else -- no message id after the first chunk, no accumulated text, and
    tool-call arguments arrive SPLIT ACROSS CHUNKS keyed only by an index. So a
    chunk cannot be mapped in isolation, the way an OpenAI Responses event can.

    That puts this closer to the Anthropic mapper than to the OpenAI one, for a
    different provider-side reason, and it carries the same consequence: ONE
    INSTANCE PER STREAM. A shared mapper would let two concurrent generations
    read each other's accumulated text, which surfaces under load and looks like
    the model hallucinating.
    """

    def __init__(self, history: Sequence[Message] = ()) -> None:
        #: The request's messages: a minted call id is distinct from them.
        self._history = list(history)
        self._message_id = ""
        self._model = ""
        self._started = False
        self._text_started = False
        self._text = ""
        self._usage: Usage | None = None
        self._usage_missing = True
        self._tool_calls = StreamedCalls()
        self._ended = False
        self._failure = StreamFailureUsageTracker("mistral")

    def ended(self) -> bool:
        """Whether the stream has finished or reported an error: nothing after is read."""
        return self._ended

    def cut_off(self) -> list[StreamEvent]:
        """The events of a stream that stopped with no finish reason: an error, and no call."""
        return [
            ErrorEvent(
                code="incomplete_stream",
                message="The stream ended before the response finished.",
                recoverable=False,
                failure_usage=self.failure_usage(),
            ),
            StreamEndEvent(finish_reason=FinishReason.ERROR, usage=None, usage_missing=True),
        ]

    def map(self, payload: dict[str, Any]) -> list[StreamEvent]:
        """The events for one chunk -- zero, one, or SEVERAL.

        Several, unlike the other mappers' one-or-none, because a single chunk
        can both start the stream and carry the first token, and the final chunk
        can complete the text, flush a tool call and end the stream at once.
        Returning only the first would drop the rest silently.
        """
        self._failure.record(payload)
        events: list[StreamEvent] = []

        if not self._started:
            self._started = True
            self._message_id = _string(payload.get("id"))
            self._model = _string(payload.get("model"))
            events.append(StreamStartEvent(model=self._model))

        error = payload.get("error")
        if error is None and payload.get("object") == "error":
            error = payload

        if error is not None:
            self._ended = True
            events.append(
                ErrorEvent(
                    code=_string(data_get(error, "type")) or "unknown_error",
                    message=_string(data_get(error, "message"))
                    or "The provider reported an error mid-stream.",
                    recoverable=False,
                    failure_usage=self.failure_usage(),
                )
            )
            return events

        usage = payload.get("usage")

        if isinstance(usage, dict):
            # Usage arrives on the LAST chunk on Mistral, not alongside the
            # deltas, so it is stored rather than emitted and read at the end.
            self._usage = Usage(
                prompt_tokens=_number(usage.get("prompt_tokens")),
                completion_tokens=_number(usage.get("completion_tokens")),
            )
            self._usage_missing = usage_counts_missing(
                usage, ("prompt_tokens", "completion_tokens")
            )

        read = choice_and_delta(payload)
        if read is None:
            return events

        choice, delta = read
        text = _delta_text(delta)

        if text:
            if not self._text_started:
                self._text_started = True
                events.append(TextStartEvent(message_id=self._message_id))

            self._text += text
            events.append(TextDeltaEvent(delta=text, message_id=self._message_id))

        self._accumulate_tool_calls(delta)

        finish_reason = choice.get("finish_reason")

        if isinstance(finish_reason, str) and finish_reason:
            if self._text_started:
                events.append(TextCompleteEvent(text=self._text, message_id=self._message_id))

            self._ended = True
            reason = _FINISH_REASONS.get(finish_reason, FinishReason.UNKNOWN)
            # Flushed at the END, once the arguments are whole. Emitting a
            # tool call while its JSON is still arriving hands a consumer a
            # fragment that will not parse.
            calls = self._tool_calls.received(
                reason, lambda ids: received_call_ids(ids, self._history, "mistral")
            )
            refuse_calls_that_could_not_follow(
                AssistantMessage("", calls),
                self._history,
                lambda messages: map_messages(messages, ()),
            )
            events.extend(
                ToolCallEvent(
                    tool_call=replace(call, arguments=call.arguments or "{}"),
                    message_id=self._message_id,
                )
                for call in calls
            )

            # Usage stays None when Mistral reported none, rather than becoming
            # a zeroed Usage -- zero tokens claims the generation was free.
            events.append(
                StreamEndEvent(
                    finish_reason=reason,
                    usage=self._usage,
                    usage_missing=self._usage_missing,
                )
            )

        return events

    def _accumulate_tool_calls(self, delta: dict[str, Any]) -> None:
        """Take in the pieces of tool calls of one chunk. A subclass can leave some out."""
        self._tool_calls.add(delta)

    def failure_usage(self) -> StreamFailureUsage | None:
        return self._failure.snapshot()

    def decode_failure(self, message: str = "The stream contained invalid JSON.") -> ErrorEvent:
        return ErrorEvent(
            code="stream_decode_error",
            message=message,
            recoverable=False,
            failure_usage=self.failure_usage(),
        )


def _delta_text(delta: dict[str, Any]) -> str:
    """A delta's text, from either shape.

    ``content`` is a string on ordinary models and a list of typed chunks on
    reasoning ones. A list stringified is a Python repr, which reaches the
    consumer as tokens the model never produced.
    """
    content = delta.get("content")

    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    return "".join(
        chunk.get("text", "")
        for chunk in content
        if isinstance(chunk, dict) and chunk.get("type") == "text"
    )


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _number(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
