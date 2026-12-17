"""The fluent builder behind ``Prism.text()``."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from prism.cache_marks import CacheMarkHook
from prism.enums import Provider as ProviderName
from prism.enums import ToolChoice
from prism.errors import ErrorCode, PrismError
from prism.providers.base import Provider
from prism.registry import resolve_provider
from prism.streaming.events import StreamEvent
from prism.text.request import Request
from prism.text.response import Response
from prism.tool import Tool
from prism.value_objects import Message, Part, ProviderTool, SystemMessage, UserMessage

__all__ = ["PendingRequest"]


class PendingRequest:
    """Collects configuration, then freezes it into a :class:`Request`.

    Every configuration method returns ``self``, so calls chain:

    >>> from prism import Prism
    >>> request = (
    ...     Prism.text()
    ...     .using("openai", "gpt-4o")
    ...     .with_prompt("Who are you?")
    ...     .to_request()
    ... )
    >>> request.model
    'gpt-4o'
    """

    def __init__(self) -> None:
        self._provider: Provider | None = None
        self._provider_key: str | None = None
        self._model: str = ""
        self._prompt: str | None = None
        self._additional_content: list[Part] = []
        self._system_prompts: list[SystemMessage] = []
        self._messages: list[Message] = []
        self._max_steps: int = 1
        self._max_tokens: int | None = None
        self._temperature: float | None = None
        self._top_p: float | None = None
        self._top_k: int | None = None
        self._tools: list[Tool] = []
        self._client_options: dict[str, Any] = {}
        self._tool_choice: str | ToolChoice | None = None
        self._provider_options: dict[str, Any] = {}
        self._provider_tools: list[ProviderTool] = []
        self._reasoning_enabled: bool | None = None
        self._on_cache_marks_dropped: CacheMarkHook | None = None

    # -- provider ----------------------------------------------------------

    def using(
        self,
        provider: str | ProviderName,
        model: str = "",
        provider_config: dict[str, Any] | None = None,
    ) -> PendingRequest:
        """Pick the provider and model."""
        self._provider_key = provider.value if isinstance(provider, ProviderName) else provider
        self._model = model
        self._provider = resolve_provider(self._provider_key, provider_config or {})
        return self

    @property
    def provider(self) -> Provider | None:
        return self._provider

    @property
    def provider_key(self) -> str | None:
        return self._provider_key

    @property
    def model(self) -> str:
        return self._model

    # -- prompts and messages ---------------------------------------------

    def with_prompt(
        self,
        prompt: str,
        additional_content: Sequence[Part] | None = None,
    ) -> PendingRequest:
        """Set the single user turn this request is asking about.

        ``additional_content`` takes any message PART, not only text -- an
        ``Image`` or a ``Document`` passed here reaches whichever provider the
        request resolves to, in that provider's own spelling.
        """
        self._prompt = prompt
        self._additional_content = list(additional_content or [])
        return self

    def with_system_prompt(self, message: str | SystemMessage) -> PendingRequest:
        """APPEND a system prompt. Calling this twice gives two system messages."""
        self._system_prompts.append(
            message if isinstance(message, SystemMessage) else SystemMessage(message)
        )
        return self

    def with_system_prompts(self, messages: Sequence[SystemMessage]) -> PendingRequest:
        """Replace the whole system-prompt list."""
        self._system_prompts = list(messages)
        return self

    def with_messages(self, messages: Sequence[Message]) -> PendingRequest:
        """Supply the conversation explicitly, instead of a prompt."""
        self._messages = list(messages)
        return self

    # -- generation settings ----------------------------------------------

    def with_max_tokens(self, max_tokens: int | None) -> PendingRequest:
        self._max_tokens = max_tokens
        return self

    def using_temperature(self, temperature: float | None) -> PendingRequest:
        self._temperature = temperature
        return self

    def using_top_p(self, top_p: float) -> PendingRequest:
        self._top_p = top_p
        return self

    def using_top_k(self, top_k: int) -> PendingRequest:
        self._top_k = top_k
        return self

    def with_max_steps(self, steps: int) -> PendingRequest:
        self._max_steps = steps
        return self

    def with_reasoning(self, enabled: bool = True) -> PendingRequest:
        """Toggle reasoning output, provider-agnostically.

        Asymmetric on purpose, and the reference is the same: ``False`` asks the
        provider to skip reasoning where it can (OpenAI: ``reasoning.effort =
        minimal``), while ``True`` is reserved for symmetry and emits nothing,
        so it cannot override a per-provider setting the caller made
        deliberately.
        """
        self._reasoning_enabled = enabled
        return self

    # -- tools -------------------------------------------------------------

    def with_tools(self, tools: Sequence[Tool]) -> PendingRequest:
        self._tools = list(tools)
        return self

    def with_tool_choice(self, tool_choice: str | ToolChoice | Tool) -> PendingRequest:
        self._tool_choice = tool_choice.name if isinstance(tool_choice, Tool) else tool_choice
        return self

    def with_provider_tools(self, provider_tools: Sequence[ProviderTool]) -> PendingRequest:
        self._provider_tools = list(provider_tools)
        return self

    # -- transport and provider options ------------------------------------

    def with_provider_options(self, options: dict[str, Any] | None = None) -> PendingRequest:
        self._provider_options = dict(options or {})
        return self

    def with_client_options(self, options: dict[str, Any] | None = None) -> PendingRequest:
        self._client_options = dict(options or {})
        return self

    def with_on_cache_marks_dropped(self, hook: CacheMarkHook | None) -> PendingRequest:
        """Hear what the request drops, before it is sent.

        ``hook`` is called once per request that drops anything, with all of
        that request's marks (its tool output's and its breakpoint budget's),
        each carrying its ``step``; never with an empty list. This core makes
        one request per call, so it is called at most once per call, and
        ``step`` is always 0. A hook that raises stops the request: nothing is
        sent, and the exception reaches the caller as raised. The log lines
        are the same with a hook as without.
        """
        self._on_cache_marks_dropped = hook
        return self

    # -- terminals ---------------------------------------------------------

    def to_request(self) -> Request:
        """Freeze this builder into a :class:`Request`.

        :raises PrismError: with code ``prompt_and_messages`` when both a prompt
            and an explicit message list were set. There is no defensible order
            to merge them in, and silently picking one would send a conversation
            the caller did not write.
        """
        if self._messages and self._prompt is not None:
            raise PrismError.prompt_and_messages()

        messages: list[Message] = [*self._messages]

        # `is not None`, not truthiness. An empty prompt and the prompt "0" are
        # ordinary model input, and both are things a caller can arrive at by
        # interpolation. The reference gates this on PHP truthiness and drops
        # them, producing a request with no user turn at all; the conformance
        # goldens (trq-0021, trq-0022) encode the correct behaviour and this
        # port follows the goldens rather than the reference.
        if self._prompt is not None:
            messages.append(UserMessage(self._prompt, self._additional_content))

        return Request(
            model=self._model,
            provider_key=self._provider_key,
            system_prompts=list(self._system_prompts),
            prompt=self._prompt,
            messages=messages,
            max_steps=self._max_steps,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
            top_k=self._top_k,
            tools=list(self._tools),
            client_options=dict(self._client_options),
            tool_choice=self._tool_choice,
            provider_options=dict(self._provider_options),
            provider_tools=list(self._provider_tools),
            reasoning_enabled=self._reasoning_enabled,
        )

    def as_stream(self) -> Iterator[StreamEvent]:
        """The same generation, delivered as it arrives.

        Yields the provider's events and accumulates NOTHING. A caller that
        wants the finished text collects the deltas it is already being handed;
        a builder that quietly buffered them would double the memory of every
        stream to serve the callers who do not need it.
        """
        if self._provider is None:
            raise PrismError(
                ErrorCode.UNSUPPORTED_PROVIDER_ACTION,
                "No provider configured. Call using(<provider>, <model>) first.",
            )

        # The base Provider contract types every capability as `Any`, because
        # most of them are unported. Narrowed here rather than there, so adding
        # a capability does not have to touch the contract every provider
        # implements.
        request = self.to_request().report_cache_marks_to(self._on_cache_marks_dropped)
        # What comes out of tool output is logged as the provider reads the
        # messages to build its body (a stream's on its first iteration), each
        # tool result once: see Request.messages. The hook hears the request's
        # marks then too, before anything is sent.
        events: Iterator[StreamEvent] = self._provider.stream(request)

        return events

    def as_text(self) -> Response:
        """Send the request and return the parsed response."""
        if self._provider is None:
            raise PrismError(
                ErrorCode.UNSUPPORTED_PROVIDER_ACTION,
                "No provider configured. Call using(<provider>, <model>) first.",
            )

        request = self.to_request().report_cache_marks_to(self._on_cache_marks_dropped)
        # What comes out of tool output is logged as the provider reads the
        # messages to build its body (a stream's on its first iteration), each
        # tool result once: see Request.messages. The hook hears the request's
        # marks then too, before anything is sent.
        return self._provider.text(request)
