"""Parsing an Anthropic Messages body into a :class:`~prism.text.response.Response`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from prism._php import data_get, where_not_null
from prism.enums import FinishReason
from prism.errors import PrismError
from prism.providers.anthropic.maps import (
    map_finish_reason,
    map_messages,
    map_tool_calls,
    refuse_tool_uses_sharing_an_id,
    refuse_unclear_block,
    with_call_ids,
)
from prism.providers.anthropic.replay import response_content_blocks, thinking_blocks
from prism.providers.replay_guards import (
    refuse_another_spelling,
    refuse_calls_that_could_not_follow,
)
from prism.text.request import Request
from prism.text.response import Response
from prism.text.response_builder import ResponseBuilder
from prism.text.step import Step
from prism.value_objects import Meta, ProviderRateLimit, Usage
from prism.value_objects.messages import AssistantMessage
from prism.value_objects.usage import usage_counts_missing

__all__ = ["parse_text_response"]


def parse_text_response(
    request: Request,
    raw_body: Mapping[str, Any],
    rate_limits: Sequence[ProviderRateLimit] = (),
) -> Response:
    """Parse a raw Messages body, with no HTTP involved.

    :raises PrismError: ``provider_response_error`` when the body is empty or
        carries an error; ``duplicate_tool_call_id`` when two of its calls
        share an id; ``tool_loop_not_supported`` when it finished on tool use,
        which this slice does not implement -- better a clearly-coded refusal
        than a half-executed loop.

    A Length finish does NOT raise. It returns the partial response with
    ``finish_reason`` set, matching the reference; see the note in the body.
    """
    _validate(raw_body)

    finish_reason = map_finish_reason(raw_body)

    refuse_another_spelling(raw_body, ("content",))
    blocks = data_get(raw_body, "content", []) or []
    for block in blocks:
        refuse_unclear_block(block)
    refuse_tool_uses_sharing_an_id(blocks)

    if finish_reason is FinishReason.TOOL_CALLS:
        raise PrismError.tool_loop_not_supported()

    # A Length finish RETURNS the partial answer here, and does not raise.
    #
    # The reference's stance is per-PROVIDER rather than uniform, which is easy
    # to misread: Anthropic and Mistral return, OpenAI's Responses handler and
    # its structured handler raise, and Azure raises. This port previously
    # raised for all three providers, so it matched the reference on OpenAI and
    # diverged on the other two.
    #
    # Returning is the right behaviour to copy here. The model did write
    # something usable and you paid for the tokens, and running out of room is
    # exactly when the usage numbers matter most -- it is the expensive case and
    # the unfinished one at once, so raising discards the reasoning-token count
    # on the very call where a caller most wants it.
    #
    # The cost is real and is the caller's to manage: code that ignores
    # finish_reason will treat a truncated answer as a complete one. That is why
    # FinishReason.LENGTH is on the response rather than implied.
    #
    # Found by prism-parity's anthropic-text-response suite (G-50). The existing
    # seventeen OpenAI rows never caught it because none of them sends a
    # max_tokens finish.

    builder = ResponseBuilder()
    builder.add_step(_build_step(raw_body, request, finish_reason, rate_limits))

    response = builder.to_response()
    refuse_calls_that_could_not_follow(
        AssistantMessage(response.text, response.tool_calls, response.additional_content),
        request.messages,
        map_messages,
    )
    return response


def _validate(data: Mapping[str, Any]) -> None:
    if not data:
        raise PrismError.provider_response_error(
            "Anthropic returned an empty or non-object response body."
        )

    # Anthropic reports some failures with ``type: "error"`` and a 200, so this
    # is checked on the BODY rather than left to the caller's status check.
    if data_get(data, "type") == "error" or data_get(data, "error"):
        raise PrismError.provider_response_error(
            f"Anthropic error [{data_get(data, 'error.type', 'unknown')}]: "
            f"{data_get(data, 'error.message', 'unknown')}"
        )


def _build_step(
    data: Mapping[str, Any],
    request: Request,
    finish_reason: FinishReason,
    rate_limits: Sequence[ProviderRateLimit],
) -> Step:
    content = with_call_ids(data_get(data, "content", []) or [], request.messages)
    replay = response_content_blocks(content, data.get("stop_reason") == "pause_turn")

    return Step(
        text=_output_text(content),
        finish_reason=finish_reason,
        # The tool_use blocks after the last fallback block (map_tool_calls()). A
        # whole reply that names no stop reason names nothing that cut its last
        # call off, as in a stream whose message stopped.
        tool_calls=map_tool_calls(
            content,
            FinishReason.STOP if data.get("stop_reason") is None else finish_reason,
        ),
        tool_results=[],
        provider_tool_calls=[],
        usage=_build_usage(data),
        usage_missing=usage_counts_missing(data.get("usage"), ("input_tokens", "output_tokens")),
        meta=Meta(
            id=data_get(data, "id", ""),
            model=data_get(data, "model", ""),
            rate_limits=list(rate_limits),
            service_tier=None,
        ),
        messages=list(request.messages),
        system_prompts=list(request.system_prompts),
        additional_content=where_not_null(
            {
                **_thinking(replay),
                "content_blocks": replay if data.get("content") is not None else None,
                "stop_reason": data_get(data, "stop_reason"),
                "stopSequence": data_get(data, "stop_sequence"),
            }
        ),
        raw=dict(data),
    )


def _output_text(content: Sequence[Mapping[str, Any]]) -> str:
    """Every text block joined, not just the first.

    Anthropic splits a reply across blocks when thinking or tool use interleaves
    with it, so taking ``content[0]`` returns a truncated answer that looks
    complete. A text that is not a string counts as none.
    """
    texts = (data_get(block, "text", "") for block in content if data_get(block, "type") == "text")
    return "".join(text for text in texts if isinstance(text, str))


def last_text(data: Mapping[str, Any]) -> str:
    """The last text block of a reply: a structured answer is read from it first.

    Claude can write words around a tool the provider ran, in blocks of their
    own, so the JSON is in the last one. It can also write the JSON in several
    blocks, with thinking between them; then only all of them together are it.
    """
    content = data.get("content")
    texts = [
        block.get("text")
        for block in (content if isinstance(content, list) else [])
        if isinstance(block, Mapping) and block.get("type") == "text"
    ]
    return texts[-1] if texts and isinstance(texts[-1], str) else ""


def _thinking(content: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The first thinking block's text and signature, as the reference keeps them.

    The signature is what lets the block be sent back on a later tool-use turn.
    It covers one block's text exactly, so the text kept beside it is
    that block's, not every block joined: joined text under one signature is a
    block Anthropic would refuse. The convenience pair describes the first
    thinking block; thinking_blocks retains every signed or redacted block.
    """
    blocks = thinking_blocks(content)
    if not blocks:
        return {}
    block = next((block for block in blocks if data_get(block, "type") == "thinking"), None)
    text = data_get(block, "thinking") if block is not None else None
    signature = data_get(block, "signature") if block is not None else None

    return {
        "thinking_blocks": blocks,
        "thinking": text if isinstance(text, str) else None,
        "thinking_signature": signature if isinstance(signature, str) else None,
    }


def _build_usage(data: Mapping[str, Any]) -> Usage:
    return Usage(
        # Anthropic reports cache tokens SEPARATELY from input_tokens rather
        # than inside them, so nothing is subtracted here. The OpenAI mapping
        # subtracts, and copying that would under-report every prompt.
        prompt_tokens=data_get(data, "usage.input_tokens", 0),
        completion_tokens=data_get(data, "usage.output_tokens", 0),
        cache_write_input_tokens=data_get(data, "usage.cache_creation_input_tokens"),
        cache_read_input_tokens=data_get(data, "usage.cache_read_input_tokens"),
        # Reasoning tokens, and a BREAKDOWN of completion_tokens rather than an
        # addition to them. Reported by the Moic Suite team against the live
        # API; this was hardcoded to None, and the other two languages simply
        # never set it -- so all three agreed, and agreement is not correctness.
        thought_tokens=data_get(data, "usage.output_tokens_details.thinking_tokens"),
        cache_write_5m_input_tokens=data_get(
            data,
            "usage.cache_creation.ephemeral_5m_input_tokens",
        ),
        cache_write_1h_input_tokens=data_get(
            data,
            "usage.cache_creation.ephemeral_1h_input_tokens",
        ),
    )
