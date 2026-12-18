"""Parsing Mistral's chat-completions responses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from prism._php import data_get, where_not_null
from prism.enums import FinishReason
from prism.errors import PrismError
from prism.providers.minted_ids import mistral_tool_call_id
from prism.providers.mistral.maps import map_finish_reason
from prism.providers.received_calls import refuse_repeated_received_ids
from prism.text.request import Request
from prism.text.response import Response
from prism.text.response_builder import ResponseBuilder
from prism.text.step import Step
from prism.value_objects import ProviderRateLimit, ToolCall
from prism.value_objects.meta import Meta
from prism.value_objects.usage import Usage

__all__ = [
    "extract_text",
    "extract_thinking",
    "first_choice_message",
    "parse_text_response",
    "validate_response",
]


def parse_text_response(
    request: Request,
    raw_body: Any,
    rate_limits: Sequence[ProviderRateLimit] = (),
) -> Response:
    """Turn a raw payload into a :class:`~prism.text.response.Response`.

    No HTTP happens here, so a stored payload replays through exactly the code
    path a live call takes.

    :raises PrismError: ``provider_response_error`` when the payload is missing,
        empty, or carries an error; ``tool_loop_not_supported`` when it stopped
        on tool calls. A Length finish RETURNS the partial response rather than
        raising -- see the note in the body.
    """
    data = validate_response(raw_body)
    calls = first_choice_message(data).get("tool_calls")
    refuse_repeated_received_ids(
        call.get("id")
        for call in (calls if isinstance(calls, list) else [])
        if isinstance(call, dict)
    )
    finish_reason = map_finish_reason(data)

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
    builder.add_step(_build_step(data, request, finish_reason, rate_limits))

    return builder.to_response()


def validate_response(raw_body: Any) -> dict[str, Any]:
    """Refuse anything that is not a usable payload.

    Mistral reports failures TWO ways: an ``object: "error"`` envelope, and a
    bare ``{message, type}`` on validation errors. Both are checked, because
    only the first carries a recognisable marker and the second is what a
    malformed request actually gets back.
    """
    if not isinstance(raw_body, dict) or not raw_body:
        raise PrismError.provider_response_error(
            "Mistral returned an empty or non-object response body."
        )

    error = raw_body.get("error")

    if isinstance(error, dict):
        raise PrismError.provider_response_error(
            f"Mistral error [{data_get(error, 'type', 'unknown')}]: "
            f"{data_get(error, 'message', 'unknown')}"
        )

    if raw_body.get("object") == "error" or (
        isinstance(raw_body.get("message"), str) and "choices" not in raw_body
    ):
        raise PrismError.provider_response_error(
            f"Mistral error [{data_get(raw_body, 'type', 'unknown')}]: "
            f"{data_get(raw_body, 'message', 'unknown')}"
        )

    return raw_body


def first_choice_message(data: Mapping[str, Any]) -> dict[str, Any]:
    """The first choice's message, or an empty dict.

    Mistral returns one choice unless ``n`` was set.
    """
    message = data_get(data, "choices.0.message")

    return message if isinstance(message, dict) else {}


def extract_text(message: Mapping[str, Any]) -> str:
    """The reply text, from either shape Mistral uses.

    ``content`` is usually a string, but reasoning models return an ARRAY of
    typed chunks -- and stringifying the list yields a Python repr, which
    reaches the caller as text the model never produced.
    """
    content = message.get("content")

    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    return "".join(
        chunk.get("text", "")
        for chunk in content
        if isinstance(chunk, dict) and chunk.get("type") == "text"
    )


def extract_thinking(message: Mapping[str, Any]) -> str | None:
    """Reasoning chunks joined, or None when the model did not think."""
    content = message.get("content")

    if not isinstance(content, list):
        return None

    parts = [
        part.get("text", "")
        for chunk in content
        if isinstance(chunk, dict) and chunk.get("type") == "thinking"
        for part in (chunk.get("thinking") or [])
        if isinstance(part, dict)
    ]
    joined = "".join(part for part in parts if part)

    return joined or None


def _build_step(
    data: dict[str, Any],
    request: Request,
    finish_reason: FinishReason,
    rate_limits: Sequence[ProviderRateLimit] = (),
) -> Step:
    message = first_choice_message(data)

    return Step(
        text=extract_text(message),
        finish_reason=finish_reason,
        tool_calls=_map_tool_calls(message),
        usage=Usage(
            prompt_tokens=_number(data_get(data, "usage.prompt_tokens")),
            completion_tokens=_number(data_get(data, "usage.completion_tokens")),
        ),
        # Parsed from the response HEADERS by the provider and handed in --
        # this function never sees an HTTP response, so it cannot read them
        # itself, and a stored body still replays through the same path.
        meta=Meta(
            id=_string(data.get("id")),
            model=_string(data.get("model")),
            rate_limits=list(rate_limits),
        ),
        messages=list(request.messages),
        system_prompts=list(request.system_prompts),
        additional_content=where_not_null({"thinking": extract_thinking(message)}),
        raw=data,
    )


def _map_tool_calls(message: Mapping[str, Any]) -> list[ToolCall]:
    calls = message.get("tool_calls")

    if not isinstance(calls, list):
        return []

    mapped = []

    for call in calls:
        if not isinstance(call, dict):
            continue

        function = call.get("function")
        function = function if isinstance(function, dict) else {}
        arguments = function.get("arguments")

        mapped.append(
            ToolCall(
                id=mistral_tool_call_id(call.get("id")),
                name=_string(function.get("name")),
                # A JSON STRING on the wire, like OpenAI's chat completions and
                # unlike Anthropic's decoded dict. Kept as the string;
                # `parsed_arguments()` is the one place it is decoded.
                arguments=ToolCall.storable_arguments(arguments),
            )
        )

    return mapped


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _number(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
