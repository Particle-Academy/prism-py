"""The resolved, provider-agnostic text request."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, overload

from prism._php import data_get
from prism.cache_marks import DroppedBreakpoint, without_tool_output_marks
from prism.enums import ToolChoice
from prism.tool import Tool
from prism.value_objects import Message, ProviderTool, SystemMessage

__all__ = ["Request"]


class _Messages:
    """A request's messages: stored as a tuple copy, read without tool output marks.

    Tool output is data on every provider (G-391.2): each tool result's
    ``cache_control`` marks are taken out where every provider reads the
    messages, so one registered later reads them without too.

    Stored as a tuple, a copy: the caller's list cannot change the request
    after it is set, and the request's own cannot be appended to. Stripped on
    every read, never once at set time: the tool output inside the tuple is
    still an object the caller (or anyone handed a message) may hold, and a
    mark written into it after the build must not reach the wire.
    """

    @overload
    def __get__(self, request: None, owner: type) -> tuple[Message, ...]: ...

    @overload
    def __get__(self, request: Request, owner: type | None = None) -> tuple[Message, ...]: ...

    def __get__(self, request: Request | None, owner: type | None = None) -> tuple[Message, ...]:
        if request is None:
            # The dataclass default: no messages.
            return ()
        return _Messages.read(request)[0]

    def __set__(self, request: Request, value: Sequence[Message]) -> None:
        stored: Any = tuple(value) if isinstance(value, (list, tuple)) else value
        request.__dict__["_messages"] = stored

    @staticmethod
    def read(request: Request) -> tuple[tuple[Message, ...], list[DroppedBreakpoint]]:
        stored: Any = request.__dict__.get("_messages", ())
        if not isinstance(stored, tuple):
            return stored, []
        stripped, dropped = without_tool_output_marks(stored)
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

    def dropped_cache_marks(self) -> list[DroppedBreakpoint]:
        """The marks taken out of this request's tool output, as ``tool_output`` drops."""
        return _Messages.read(self)[1]

    def provider_option(self, path: str | None = None, default: Any = None) -> Any:
        """Read a provider option by dotted path, or the whole mapping."""
        if path is None:
            return self.provider_options

        return data_get(self.provider_options, path, default)

    def add_message(self, message: Message) -> Request:
        self.messages = [*self.messages, message]
        return self
