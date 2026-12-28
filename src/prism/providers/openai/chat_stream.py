"""Mapping an OpenAI chat-completions stream onto shared events.

Ported from the reference's ``Handlers/ChatCompletions/Stream``. Each chunk is a
``delta``; text, refusal fragments and tool-call arguments all arrive split
across chunks, so the mapper carries state and there is ONE INSTANCE PER STREAM.

Core runs no tools. A stream that finishes on tool calls hands them over as
:class:`ToolCallEvent` s and ends with ``FinishReason.TOOL_CALLS``, and nothing
else is sent: the caller decides whether any of them runs.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from prism._php import data_get
from prism.enums import FinishReason
from prism.errors import PrismError
from prism.providers.openai.chat_completions import (
    chat_usage,
    map_chat_finish_reason,
    map_chat_messages,
)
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
from prism.value_objects import Usage
from prism.value_objects.messages import AssistantMessage, Message
from prism.value_objects.stream_failure_usage import StreamFailureUsage
from prism.value_objects.usage import usage_counts_missing

__all__ = ["ChatCompletionsStreamMapper"]


class ChatCompletionsStreamMapper:
    def __init__(
        self, model: str, history: Sequence[Message] = (), call_ids_restart: bool = False
    ) -> None:
        self._model = model
        #: The request's messages: a minted call id is distinct from them.
        self._history = list(history)
        self._call_ids_restart = call_ids_restart
        self._message_id = ""
        self._started = False
        self._text_started = False
        self._text_completed = False
        self._text = ""
        self._refusal = ""
        self._finish_reason: FinishReason | None = None
        self._done = False
        #: Whether a choice came, and whether one of them was the one to read.
        self._choices = self._read = False
        self._usage: Usage | None = None
        self._usage_missing = True
        self._tool_calls = StreamedCalls(last_copy=True)
        self._failure = StreamFailureUsageTracker("openai")

    def map(self, payload: dict[str, Any]) -> list[StreamEvent]:
        """The events for one chunk: zero, one or several.

        :raises PrismError: ``provider_response_error`` once a chunk carrying a
            finish reason arrives after any refusal fragment. Earlier text stays
            provisional; a refusal is never turned into a completed answer.
        """
        self._failure.record(payload)
        events: list[StreamEvent] = []

        if not self._started:
            self._started = True
            self._message_id = _string(payload.get("id")) or f"msg_{uuid.uuid4().hex}"
            events.append(StreamStartEvent(model=_string(payload.get("model")) or self._model))

        error = payload.get("error")
        if error is not None:
            events.append(
                ErrorEvent(
                    code=_string(data_get(error, "type")) or "unknown_error",
                    message=_string(data_get(error, "message")) or "No error message provided",
                    recoverable=False,
                    failure_usage=self.failure_usage(),
                )
            )
            return events

        usage = payload.get("usage")
        if isinstance(usage, dict) and usage:
            # Usage may arrive on its own chunk AFTER the finish chunk, with an
            # empty choices list, so it is held and read at the end.
            self._usage = chat_usage(usage)
            self._usage_missing = usage_counts_missing(
                usage, ("prompt_tokens", "completion_tokens")
            )

        read = choice_and_delta(payload)
        self._choices = self._choices or bool(payload.get("choices"))
        self._read = self._read or read is not None
        if read is None:
            return events

        choice, delta = read
        # Some servers send an empty reason on every chunk: it is not a finish.
        finish = _string(choice.get("finish_reason"))

        refusal = delta.get("refusal")
        if isinstance(refusal, str):
            self._refusal += refusal
        if self._refusal and finish:
            self._raise_refusal()

        self._accumulate_tool_calls(delta)

        content = delta.get("content")
        if isinstance(content, str) and content != "":
            if not self._text_started:
                self._text_started = True
                events.append(TextStartEvent(message_id=self._message_id))
            self._text += content
            events.append(TextDeltaEvent(delta=content, message_id=self._message_id))

        if finish:
            self._finish_reason = map_chat_finish_reason(finish)
            if self._text_started and not self._text_completed:
                self._text_completed = True
                events.append(TextCompleteEvent(text=self._text, message_id=self._message_id))

        return events

    def _accumulate_tool_calls(self, delta: dict[str, Any]) -> None:
        """Take in the pieces of tool calls of one chunk. A subclass can leave some out."""
        self._tool_calls.add(delta)

    def done(self) -> None:
        """The stream ended with ``[DONE]``."""
        self._done = True

    def finish(self) -> list[StreamEvent]:
        """The closing events, once the stream has ended (``[DONE]`` or end of body).

        A stream that ended with neither ``[DONE]`` nor a finish reason was cut
        off: it reports ``incomplete_stream`` and ends with ``ERROR``, and gives no
        call. So does one that held other choices than the first and never that one.
        The text given before stays given. With ``[DONE]`` alone the reply is
        whole and its reason is ``UNKNOWN``: its calls are given, and a last call
        whose arguments could be incomplete holds none that can be read.

        :raises PrismError: ``duplicate_tool_call_id`` when two of the calls
            share an id, so no call is released
        """
        if self._refusal:
            self._raise_refusal()

        unread = self._choices and not self._read
        if self._finish_reason is None and (not self._done or unread):
            return [
                ErrorEvent(
                    code="incomplete_stream",
                    message="The stream ended before the response finished.",
                    recoverable=False,
                    failure_usage=self.failure_usage(),
                ),
                StreamEndEvent(finish_reason=FinishReason.ERROR, usage=None, usage_missing=True),
            ]

        events: list[StreamEvent] = []

        if self._text_started and not self._text_completed:
            self._text_completed = True
            events.append(TextCompleteEvent(text=self._text, message_id=self._message_id))

        finish_reason = self._finish_reason or FinishReason.UNKNOWN
        # Kept as the text the model sent. Reading it through decoded_arguments()
        # is where a cut-off or non-object value is refused.
        calls = self._tool_calls.received(
            finish_reason,
            lambda ids: received_call_ids(ids, self._history, restart=self._call_ids_restart),
        )
        refuse_calls_that_could_not_follow(
            AssistantMessage("", calls), self._history, map_chat_messages
        )
        events.extend(ToolCallEvent(tool_call=call, message_id=self._message_id) for call in calls)

        events.append(
            StreamEndEvent(
                finish_reason=finish_reason,
                usage=self._usage,
                usage_missing=self._usage_missing,
            )
        )
        return events

    def failure_usage(self) -> StreamFailureUsage | None:
        return self._failure.snapshot()

    def decode_failure(self, message: str = "The stream contained invalid JSON.") -> ErrorEvent:
        return ErrorEvent(
            code="stream_decode_error",
            message=message,
            recoverable=False,
            failure_usage=self.failure_usage(),
        )

    def _raise_refusal(self) -> None:
        raise PrismError.provider_response_error(
            f"OpenAI refused the request: {self._refusal}"
        ).with_stream_failure_usage(self.failure_usage())


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""
