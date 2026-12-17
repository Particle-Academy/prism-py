"""The resolved, provider-agnostic text request."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, overload

from prism._php import data_get
from prism.cache_marks import (
    CacheMarkHook,
    DroppedCacheMark,
    StrippedToolOutputMark,
    without_tool_output_marks,
)
from prism.enums import ToolChoice
from prism.tool import Tool
from prism.value_objects import Message, ProviderTool, SystemMessage

__all__ = ["Request"]


class _Messages:
    """A request's messages: stored as a tuple copy, read without tool output marks.

    Tool output is data on every provider: each tool result's
    ``cache_control`` marks are taken out where every provider reads the
    messages, so one registered later reads them without too.

    Stored as a tuple, a copy, whatever it was given (a list, a deque, a
    generator, any sequence): the caller's container cannot change the request
    after it is set, the request's own cannot be appended to, and no kind of
    container is passed through unstripped. Stripped on every read, never once
    at set time: the tool output inside the tuple is still an object the caller
    (or anyone handed a message) may hold, and a mark written into it after the
    build must not reach the wire. The read is where a provider builds its
    body, a stream's on its first iteration, so that is where each tool
    result's marks are logged, once per tool result.
    """

    @overload
    def __get__(self, request: None, owner: type) -> tuple[Message, ...]: ...

    @overload
    def __get__(self, request: Request, owner: type | None = None) -> tuple[Message, ...]: ...

    def __get__(self, request: Request | None, owner: type | None = None) -> tuple[Message, ...]:
        if request is None:
            # The dataclass default: no messages.
            return ()
        state = request.__dict__
        messages, dropped = _Messages.read(request, report=True)
        if state.get("_cache_mark_hook") is not None and not state.get("_cache_marks_reported"):
            state["_cache_marks_reported"] = True
            if state.get("_cache_marks_held") is not None:
                state["_cache_marks_held"] = list(dropped)
            else:
                request._deliver_cache_marks(list(dropped))
        return messages

    def __set__(self, request: Request, value: Iterable[Message]) -> None:
        request.__dict__["_messages"] = tuple(value)
        request.__dict__.pop("_call_read", None)

    @staticmethod
    def read(
        request: Request, *, report: bool = False
    ) -> tuple[tuple[Message, ...], list[StrippedToolOutputMark]]:
        state = request.__dict__
        read: tuple[tuple[Message, ...], list[StrippedToolOutputMark]] | None = state.get(
            "_call_read"
        )
        if read is not None:
            # This call's one read: the body, the report and every later read
            # in the call share it, so they cannot be told different things.
            return read[0], list(read[1])
        stored: tuple[Message, ...] = state.get("_messages", ())
        stripped, dropped = without_tool_output_marks(stored, report=report)
        if report and state.get("_call_started"):
            state["_call_read"] = (tuple(stripped), list(dropped))
        return tuple(stripped), dropped


@dataclass
class Request:
    """Everything a provider needs to build one request.

    This is what the pending-request builder freezes into, and what a provider's
    request-body mapper reads. Nothing here is provider-specific: the OpenAI
    spellings (``max_output_tokens``, ``top_p``) are introduced by the mapper.
    """

    model: str
    provider_key: str | None = None
    system_prompts: list[SystemMessage] = field(default_factory=list)
    prompt: str | None = None
    #: Held as a tuple copy, read without tool output marks: see _Messages.
    messages: _Messages = _Messages()
    max_steps: int = 1
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    tools: list[Tool] = field(default_factory=list)
    client_options: dict[str, Any] = field(default_factory=dict)
    tool_choice: str | ToolChoice | None = None
    provider_options: dict[str, Any] = field(default_factory=dict)
    provider_tools: list[ProviderTool] = field(default_factory=list)
    reasoning_enabled: bool | None = None

    def dropped_cache_marks(self) -> list[DroppedCacheMark]:
        """Every mark this request's call reported, a breakpoint budget's drops included.

        Complete on every read, in step order. Before anything is reported (no
        hook, or not sent yet), the marks reading ``messages`` takes out of tool
        output, one per mark. Reading them reports and logs nothing; reading
        ``messages`` logs, once per tool result.
        """
        if self.__dict__.get("_cache_marks_reported"):
            return list(self.__dict__.get("_cache_marks_delivered", ()))
        return list(_Messages.read(self)[1])

    def report_cache_marks_to(self, hook: CacheMarkHook | None) -> Request:
        """Report what this request drops to ``hook``, once, before it is sent.

        Called with every mark of the request (its tool output's and its
        breakpoint budget's) in one list, each carrying its ``step``; never
        with an empty list. A hook that raises stops the request: nothing is
        sent, and the exception reaches the caller as raised. The log lines
        are unchanged by it.
        """
        self.__dict__["_cache_mark_hook"] = hook
        self.__dict__["_cache_marks_reported"] = False
        self.__dict__["_cache_marks_held"] = None
        self.__dict__["_cache_marks_delivered"] = []
        return self

    def _begin_send(self) -> None:
        """A provider starts sending this request: its messages are read afresh.

        The send's first read is its only one (the body, the report and any
        later read in the send share it), and the hook hears this send's marks.
        """
        self.__dict__["_call_started"] = True
        self.__dict__.pop("_call_read", None)
        self.__dict__["_cache_marks_reported"] = False
        self.__dict__["_cache_marks_held"] = None
        self.__dict__["_cache_marks_delivered"] = []

    def hold_cache_mark_report(self) -> bool:
        """Hold this request's report until ``report_held_cache_marks``.

        So a provider whose body adds drops of its own (a breakpoint budget)
        reports the request's marks in ONE call. False, holding nothing, when
        no hook is set or the request has already reported.
        """
        if self.__dict__.get("_cache_mark_hook") is None or self.__dict__.get(
            "_cache_marks_reported"
        ):
            return False
        self.__dict__["_cache_marks_held"] = []
        return True

    def report_held_cache_marks(self, more: Iterable[DroppedCacheMark]) -> None:
        """Report what was held, with ``more`` after it, in one call."""
        marks = [*(self.__dict__.get("_cache_marks_held") or ()), *more]
        self.__dict__["_cache_marks_held"] = None
        self.__dict__["_cache_marks_reported"] = True
        self._deliver_cache_marks(marks)

    def _deliver_cache_marks(self, marks: list[DroppedCacheMark]) -> None:
        delivered: list[DroppedCacheMark] = self.__dict__.setdefault("_cache_marks_delivered", [])
        delivered.extend(marks)
        hook = self.__dict__.get("_cache_mark_hook")
        if marks and hook is not None:
            hook(list(marks))

    def provider_option(self, path: str | None = None, default: Any = None) -> Any:
        """Read a provider option by dotted path, or the whole mapping."""
        if path is None:
            return self.provider_options

        return data_get(self.provider_options, path, default)

    def add_message(self, message: Message) -> Request:
        self.messages = [*self.messages, message]
        return self
