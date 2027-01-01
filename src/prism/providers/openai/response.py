"""Parsing an OpenAI Responses body into a :class:`~prism.text.response.Response`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

from prism._php import data_get, where_not_null
from prism.enums import FinishReason
from prism.errors import PrismError
from prism.providers.openai.maps import (
    map_finish_reason,
    map_provider_tool_calls,
    map_tool_calls,
    refusal_of,
    refuse_function_calls_sharing_an_id,
    refuse_unclear_item,
    reply_is_finished,
)
from prism.providers.openai.replay import response_replay_items
from prism.providers.openai.request_body import build_input
from prism.providers.replay_guards import (
    refuse_another_spelling,
    refuse_calls_that_could_not_follow,
    refuse_calls_with_a_used_id,
)
from prism.text.request import Request
from prism.text.response import Response
from prism.text.response_builder import ResponseBuilder
from prism.text.step import Step
from prism.value_objects import Meta, ProviderRateLimit, Usage
from prism.value_objects.generated_image import GeneratedImage
from prism.value_objects.messages import AssistantMessage
from prism.value_objects.usage import usage_counts_missing

__all__ = ["parse_text_response"]


def parse_text_response(
    request: Request,
    raw_body: Mapping[str, Any],
    rate_limits: Sequence[ProviderRateLimit] = (),
    *,
    structured: bool = False,
) -> Response:
    """Parse a raw Responses body, with no HTTP involved.

    :raises PrismError: ``provider_response_error`` when the body is empty or
        carries an ``error``; ``max_tokens_exceeded`` when the model stopped at
        the token limit; ``duplicate_tool_call_id`` when two of its calls share
        an id, or one uses an earlier one; ``tool_loop_not_supported`` when it finished on
        tool calls, which is a capability this slice does not implement — better
        a clearly-coded refusal than a half-executed loop.
    """
    validate_response_body(raw_body)
    refuse_another_spelling(raw_body, ("status", "output"))

    finish_reason = map_finish_reason(raw_body)

    if finish_reason is FinishReason.LENGTH:
        raise PrismError.max_tokens_exceeded(
            data_get(raw_body, "output.{last}.status", "n/a"),
            data_get(raw_body, "output.{last}.type", "n/a"),
        )

    output = data_get(raw_body, "output", []) or []
    for item in output:
        refuse_unclear_item(item)
    calls = _function_calls(output)
    if calls and not reply_is_finished(raw_body, calls):
        # The reply stopped before it was complete, so none of its calls is handed over.
        # Neither reason would tell the application so.
        calls = []
        if finish_reason in (FinishReason.STOP, FinishReason.UNKNOWN):
            finish_reason = FinishReason.ERROR
    refuse_function_calls_sharing_an_id(calls)

    if finish_reason is FinishReason.TOOL_CALLS:
        raise PrismError.tool_loop_not_supported()

    builder = ResponseBuilder()
    builder.add_step(_build_step(raw_body, request, finish_reason, calls, rate_limits, structured))

    response = builder.to_response()
    refuse_calls_with_a_used_id(response.tool_calls, request.messages)
    refuse_calls_that_could_not_follow(
        AssistantMessage(response.text, response.tool_calls, response.additional_content),
        request.messages,
        partial(build_input, request),
    )
    return response


def validate_response_body(raw_body: Mapping[str, Any]) -> None:
    """Refuse a body the provider filled with an error instead of an answer."""
    if not raw_body or data_get(raw_body, "error") is not None:
        raise PrismError.provider_response_error(
            "OpenAI error: "
            f"[{data_get(raw_body, 'error.type', 'unknown')}] "
            f"{data_get(raw_body, 'error.message', 'unknown')}"
        )


def _function_calls(output: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [item for item in output if data_get(item, "type") == "function_call"]


def _build_step(
    data: Mapping[str, Any],
    request: Request,
    finish_reason: FinishReason,
    calls: Sequence[Mapping[str, Any]],
    rate_limits: Sequence[ProviderRateLimit] = (),
    structured: bool = False,
) -> Step:
    output: list[Mapping[str, Any]] = list(data_get(data, "output", []) or [])

    # At the token limit the last call may be cut off, also in a reply called completed.
    at_the_limit = data_get(data, "incomplete_details.reason") == "max_output_tokens"

    return Step(
        text=_output_text(output, last_message_only=structured),
        finish_reason=finish_reason,
        tool_calls=map_tool_calls(calls, FinishReason.LENGTH if at_the_limit else finish_reason),
        tool_results=[],
        provider_tool_calls=map_provider_tool_calls(output),
        usage=_build_usage(data),
        usage_missing=usage_counts_missing(data.get("usage"), ("input_tokens", "output_tokens")),
        meta=Meta(
            id=data_get(data, "id", ""),
            model=data_get(data, "model", ""),
            rate_limits=list(rate_limits),
            service_tier=data_get(data, "service_tier"),
        ),
        messages=list(request.messages),
        system_prompts=list(request.system_prompts),
        additional_content=_build_additional_content(output, structured=structured),
        raw=dict(data),
    )


def _output_text(output: Sequence[Any], *, last_message_only: bool) -> str:
    """The reply text, as the reference reads it.

    Every text part, in order, of the messages of the final answer, or of every
    message when none is labelled as the final answer. Without a message, that
    of the last output item. A structured answer is read from the last of those
    messages alone: two of them joined would be no JSON.
    """
    messages = [item for item in output if data_get(item, "type") == "message"]
    answers = [item for item in messages if data_get(item, "phase") == "final_answer"]
    read = answers or messages or list(output[-1:])
    texts = []
    for item in read[-1:] if last_message_only else read:
        content = data_get(item, "content")
        for part in content if isinstance(content, list) else []:
            text = data_get(part, "text")
            if data_get(part, "type") == "output_text" and isinstance(text, str):
                texts.append(text)
    return "".join(texts)


def _build_usage(data: Mapping[str, Any]) -> Usage:
    cached = data_get(data, "usage.input_tokens_details.cached_tokens")

    return Usage(
        # Cached tokens are SUBTRACTED from the prompt count and reported
        # separately. Passing input_tokens straight through double-counts the
        # cache on every prompt-cached request.
        prompt_tokens=data_get(data, "usage.input_tokens", 0) - (cached or 0),
        completion_tokens=data_get(data, "usage.output_tokens", 0),
        cache_write_input_tokens=None,
        cache_read_input_tokens=cached,
        thought_tokens=data_get(data, "usage.output_tokens_details.reasoning_tokens"),
    )


def _build_additional_content(
    output: Sequence[Mapping[str, Any]], *, structured: bool = False
) -> dict[str, Any]:
    """Everything the response carried besides the answer itself.

    Citation extraction would sit first in this mapping; it is outside this
    slice, and a null entry is dropped by the not-null filter anyway.
    """
    if structured:
        return where_not_null(
            {
                "refusal": refusal_of(output),
                "output_items": response_replay_items(output) or None,
            }
        )
    return where_not_null(
        {
            "refusal": refusal_of(output),
            "searchQueries": _web_search_actions(output, "search", "query") or None,
            "openPageUrls": _web_search_actions(output, "open_page", "url") or None,
            "findInPagePatterns": _web_search_actions(output, "find_in_page", "pattern") or None,
            "reasoningSummaries": _reasoning_summaries(output),
            "generatedImages": _generated_images(output) or None,
            "imageGenerationCalls": _image_generation_calls(output) or None,
            "output_items": response_replay_items(output) or None,
        }
    )


def _generated_images(output: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The images a HOSTED image tool generated.

    Every other hosted tool here hands its output back through
    ``additional_content``, and a turn that generated an image had nowhere to put
    the bytes but ``raw`` -- the untyped escape hatch, not a surface. So a caller
    using ``web_search`` was served and a caller using ``image_generation`` was
    not. That asymmetry was the gap, not the request parameters.

    Built through :class:`~prism.value_objects.generated_image.GeneratedImage`
    and then serialised, because ``additional_content`` here carries plain data.
    Going through the value object is what keeps these key names from drifting
    from the images endpoint's within this port.
    """
    images: list[dict[str, Any]] = []

    for item in output:
        if data_get(item, "type") != "image_generation_call":
            continue

        result = data_get(item, "result")
        if not isinstance(result, str) or result == "":
            continue

        images.append(
            GeneratedImage(
                base64=result,
                revised_prompt=data_get(item, "revised_prompt"),
            ).to_dict()
        )

    return images


def _image_generation_calls(output: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """What the provider ACTUALLY drew, as opposed to what was asked for.

    Separate from the images because this is the part a caller reconciles against
    its own request: a provider that silently served a different size or quality
    is visible only here.
    """
    calls: list[dict[str, Any]] = []

    for item in output:
        if data_get(item, "type") != "image_generation_call":
            continue

        calls.append(
            where_not_null(
                {
                    "id": data_get(item, "id"),
                    "status": data_get(item, "status"),
                    "revised_prompt": data_get(item, "revised_prompt"),
                    "size": data_get(item, "size"),
                    "quality": data_get(item, "quality"),
                    "background": data_get(item, "background"),
                    "output_format": data_get(item, "output_format"),
                }
            )
        )

    return calls


def _web_search_actions(
    output: Sequence[Mapping[str, Any]],
    action_type: str,
    field: str,
) -> list[str]:
    values: list[str] = []

    for item in output:
        if data_get(item, "type") != "web_search_call":
            continue
        if data_get(item, "action.type") != action_type:
            continue

        value = data_get(item, f"action.{field}")
        if value:
            values.append(value)

    # Unique, order preserved.
    return list(dict.fromkeys(values))


def _reasoning_summaries(output: Sequence[Mapping[str, Any]]) -> list[str]:
    summaries: list[str] = []

    for item in output:
        if data_get(item, "type") != "reasoning":
            continue

        for entry in data_get(item, "summary", []) or []:
            text = data_get(entry, "text")
            if text:
                summaries.append(text)

    return summaries
