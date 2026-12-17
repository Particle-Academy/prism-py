"""The resolved, provider-agnostic text request."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from prism._php import data_get
from prism.cache_marks import DroppedBreakpoint, without_tool_output_marks
from prism.enums import ToolChoice
from prism.tool import Tool
from prism.value_objects import Message, ProviderTool, SystemMessage

__all__ = ["Request"]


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
    #: Held as a tuple: see __setattr__.
    messages: Sequence[Message] = field(default_factory=tuple)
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

    def __setattr__(self, name: str, value: Any) -> None:
        # Tool output is data on every provider (G-391.2): whenever the
        # messages are set (built, replaced, added to), each tool result's
        # cache marks are taken out, so every provider reads them without,
        # including one added later. What went is kept for the report.
        # Held as a tuple, a copy: the caller's list cannot change this request
        # after it is set, and the request's own cannot be appended to, so a
        # message reaches it only through a set, which strips.
        if name == "messages" and isinstance(value, (list, tuple)):
            stripped, dropped = without_tool_output_marks(value)
            object.__setattr__(self, "_dropped_cache_marks", dropped)
            value = tuple(stripped)
        object.__setattr__(self, name, value)

    def dropped_cache_marks(self) -> list[DroppedBreakpoint]:
        """The marks taken out of this request's tool output, as ``tool_output`` drops."""
        dropped: list[DroppedBreakpoint] = getattr(self, "_dropped_cache_marks", [])
        return list(dropped)

    def provider_option(self, path: str | None = None, default: Any = None) -> Any:
        """Read a provider option by dotted path, or the whole mapping."""
        if path is None:
            return self.provider_options

        return data_get(self.provider_options, path, default)

    def add_message(self, message: Message) -> Request:
        self.messages = [*self.messages, message]
        return self
