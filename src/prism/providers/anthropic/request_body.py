"""Building the Anthropic Messages request body."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from prism._php import is_truthy, where_not_null
from prism.cache_marks import StrippedToolOutputMark
from prism.errors import ErrorCode, PrismError
from prism.providers.anthropic.cache import settle_breakpoints
from prism.providers.anthropic.maps import (
    accepts_system_messages_in_conversation,
    map_messages,
    map_system,
    map_tool_choice,
    map_tools,
)
from prism.providers.provider_tools import provider_tool_options
from prism.structured.request import StructuredRequest
from prism.text.request import Request

__all__ = ["DEFAULT_MAX_TOKENS", "build_request_body", "build_structured_body", "build_tools"]

#: Anthropic requires ``max_tokens`` and documents no default.
#:
#: The OpenAI body sends ``max_output_tokens: null`` for a request that never
#: set one; doing the same here is a 400. A number has to be chosen, so it is
#: named here rather than buried, and it is generous enough that hitting it
#: means the caller genuinely wanted a long answer and should say so.
DEFAULT_MAX_TOKENS = 4096

#: Anthropic's minimum thinking budget, and the reference's default.
DEFAULT_THINKING_BUDGET = 1024


def build_request_body(
    request: Request, default_thinking_budget: int = DEFAULT_THINKING_BUDGET
) -> dict[str, Any]:
    """Map a :class:`~prism.text.request.Request` onto the request body.

    The same two rules as the OpenAI body decide every key: ``model``,
    ``messages`` and ``max_tokens`` are merged UNCONDITIONALLY, and everything
    else goes through a not-null filter so ``temperature=0`` survives and only
    ``None`` is dropped.

    What differs is ``system``: a top-level field here, not a message, so system
    prompts never enter ``messages`` at all.
    """
    effort = request.provider_option("effort")
    # The request's tool output drops, its replayed tool output's and the
    # budget's below are ONE report, made once the body is settled and before
    # anything is sent.
    held = request.hold_cache_mark_report()
    replayed: list[StrippedToolOutputMark] = []

    body: dict[str, Any] = {
        "model": request.model,
        "messages": map_messages(
            request.messages,
            system_in_conversation=accepts_system_messages_in_conversation(request.model),
            tool_result_cache_type=request.provider_option("tool_result_cache_type"),
            dropped=replayed,
        ),
        "max_tokens": request.max_tokens if request.max_tokens is not None else DEFAULT_MAX_TOKENS,
    }

    optional: dict[str, Any] = {
        "system": map_system(request.system_prompts),
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        # An EMPTY tool list collapses to None and the key vanishes. Sending
        # `tools: []` changes tool_choice defaults on some models and is
        # rejected outright by others.
        "tools": build_tools(request) or None,
        "tool_choice": map_tool_choice(request.tool_choice),
        "thinking": _thinking(request, default_thinking_budget),
        "metadata": request.provider_option("metadata"),
        "stop_sequences": request.provider_option("stop_sequences"),
        # ``effort`` is Prism's name for it; Anthropic reads it from
        # output_config. This port used to drop it while the reference sent it
        # (G-57).
        "output_config": {"effort": effort} if effort is not None else None,
        # The top-level AUTOMATIC breakpoint, as the reference sends it. It
        # takes one of the four slots, and is the first mark given up after
        # the derived ones when the request would exceed them.
        "cache_control": request.provider_option("cache_control"),
    }

    body.update(where_not_null(optional))

    # Every route to a mark has run; the limit of four, the lifetime order and
    # the last-block rule are settled on the body as it will be sent.
    settled = settle_breakpoints(body)
    if held:
        request.report_held_cache_marks([*replayed, *settled])

    return body


def build_structured_body(
    request: StructuredRequest, default_thinking_budget: int = DEFAULT_THINKING_BUDGET
) -> dict[str, Any]:
    """Native schema mode; unsupported modes are refused before transport."""
    if is_truthy(request.provider_option("use_tool_calling")):
        raise PrismError.unsupported_provider_action("Structured tool calling", "Anthropic")
    if request.provider_option("citations") is True:
        raise PrismError.unsupported_provider_action(
            "Citations with native structured output", "Anthropic"
        )
    if request.schema is None:
        raise PrismError(ErrorCode.MISSING_SCHEMA, "A structured request needs a schema.")
    body = build_request_body(request, default_thinking_budget)
    body["output_config"] = {
        **body.get("output_config", {}),
        "format": {"type": "json_schema", "schema": request.schema.to_dict()},
    }
    return body


def build_tools(request: Request) -> list[dict[str, Any]]:
    """Provider tools first, as the reference sends them, then the caller's tools.

    The one place the tool list is decided; an empty list is left out of the body.
    """
    return [*_provider_tools(request), *map_tools(request.tools)]


def _provider_tools(request: Request) -> list[dict[str, Any]]:
    """``{type, name, ...options}``, as the reference sends them; an option may not set either.

    :raises PrismError: ``reserved_provider_tool_option``
    """
    return [
        {"type": tool.type, "name": tool.name, **provider_tool_options(tool, ("type", "name"))}
        for tool in request.provider_tools
    ]


def _thinking(request: Request, default_thinking_budget: int) -> Any:
    """The ``thinking`` field, spelled the way the reference spells it.

    Asymmetric like OpenAI's reasoning and for the same reason: enabling
    reasoning emits nothing, because a budget is a per-provider setting the
    toggle must not invent. ``with_reasoning(False)`` does win over a
    ``thinking`` option, as it does in the reference.

    ``{"enabled": True, "budgetTokens": n}`` is Prism's spelling, not
    Anthropic's, and becomes ``{"type": "enabled", "budget_tokens": n}``. Sent as
    given it was a 400, so a mode that worked in PHP failed here. A budget that
    is not an integer falls back to 1024, Anthropic's minimum, as in the
    reference.

    A map with ``enabled`` and no ``type`` that is not ``True`` asks for no
    thinking, and so does an empty map. Every other shape,
    ``{"type": "adaptive"}`` included, is sent as given, as the reference sends
    it.
    """
    if request.reasoning_enabled is False:
        return None

    thinking = request.provider_option("thinking")

    # ``False`` asks for no thinking, as in the reference. Sent, it is a 400.
    if thinking is False:
        return None

    if not isinstance(thinking, Mapping):
        return thinking

    if not thinking:
        return None

    if isinstance(thinking.get("type"), str):
        native = {
            key: value for key, value in thinking.items() if key not in ("enabled", "budgetTokens")
        }
        if native["type"] == "enabled" and native.get("budget_tokens") is None:
            budget = thinking.get("budgetTokens")
            native["budget_tokens"] = (
                budget
                if isinstance(budget, int) and not isinstance(budget, bool)
                else default_thinking_budget
            )
        return native

    if thinking.get("enabled") is True:
        budget = thinking.get("budgetTokens")

        return {
            "type": "enabled",
            # bool is an int in Python and not in PHP, so True is not a budget.
            "budget_tokens": budget
            if isinstance(budget, int) and not isinstance(budget, bool)
            else default_thinking_budget,
        }

    if "enabled" in thinking and "type" not in thinking:
        return None

    return thinking
