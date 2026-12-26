"""A response whose provider sends no usage is marked ``usage_missing``.

Usage is missing when the input count or the output count is absent; a count
present and equal to 0 is a count, and an absent cache count is not missing
usage. Where usage is optional (a stream's end event) it stays ``None`` when
the provider sent none; elsewhere the counts are exactly what they were, and
the mark says they are not real. Serialised, ``usage_missing: true`` is added
only when it is true. A response is marked when any of its steps is.

Assertions read only the response a caller holds and its serialised form.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.replay_wire import _MODELS, _SCHEMA, _config
from tests.usage_fakes import VARIANTS, EmbeddingsReply, Reply

from prism import Prism
from prism.enums import FinishReason
from prism.streaming.events import StreamEndEvent
from prism.text.response_builder import ResponseBuilder
from prism.text.step import Step
from prism.value_objects import Usage

ROUTES = ("anthropic", "openai", "chat_completions", "mistral")
MISSING = {"none": True, "partial": True, "zero": False, "full": False}
COUNTS = {"none": (0, 0), "partial": (7, 0), "zero": (0, 0), "full": (7, 3)}


def _provider(route: str) -> str:
    return "openai" if route == "chat_completions" else route


def _marked(obj: Any) -> bool:
    serialised = obj.to_dict()
    if "usage_missing" in serialised:
        assert serialised["usage_missing"] is True, "the key is written only when true"
    assert getattr(obj, "usage_missing", False) is ("usage_missing" in serialised)
    return "usage_missing" in serialised


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("route", ROUTES)
def test_text(route: str, variant: str) -> None:
    response = (
        Prism.text()
        .using(_provider(route), _MODELS[route], _config(route, Reply(route, variant)))  # type: ignore[arg-type]
        .with_prompt("p")
        .as_text()
    )
    assert _marked(response) is MISSING[variant]
    assert [_marked(step) for step in response.steps] == [MISSING[variant]]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == COUNTS[variant]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("route", ROUTES)
def test_structured(route: str, variant: str) -> None:
    response = (
        Prism.structured()
        .using(
            _provider(route),
            _MODELS[route],
            _config(route, Reply(route, variant, '{"answer":"x"}')),  # type: ignore[arg-type]
        )
        .with_schema(_SCHEMA)
        .with_prompt("p")
        .as_structured()
    )
    assert _marked(response) is MISSING[variant]
    assert [_marked(step) for step in response.steps] == [MISSING[variant]]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == COUNTS[variant]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("route", ROUTES)
def test_stream_end(route: str, variant: str) -> None:
    events = list(
        Prism.text()
        .using(_provider(route), _MODELS[route], _config(route, Reply(route, variant)))  # type: ignore[arg-type]
        .with_prompt("p")
        .as_stream()
    )
    ends = [event for event in events if isinstance(event, StreamEndEvent)]
    assert len(ends) == 1
    (end,) = ends
    assert _marked(end) is MISSING[variant]
    if variant == "none":
        assert end.usage is None
    if variant in ("zero", "full"):
        assert end.usage is not None
        assert (end.usage.prompt_tokens, end.usage.completion_tokens) == COUNTS[variant]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("route", ["openai", "mistral"])
def test_embeddings(route: str, variant: str) -> None:
    response = (
        Prism.embeddings()
        .using(route, "m", {"api_key": "k", "transport": EmbeddingsReply(variant)})
        .from_input("a")
        .as_embeddings()
    )
    expected = variant in ("none", "partial")
    assert _marked(response) is expected
    assert (response.usage.tokens is None) is expected


@pytest.mark.parametrize("route", ROUTES)
def test_an_absent_cache_count_is_not_missing_usage(route: str) -> None:
    response = (
        Prism.text()
        .using(_provider(route), _MODELS[route], _config(route, Reply(route, "full")))  # type: ignore[arg-type]
        .with_prompt("p")
        .as_text()
    )
    assert response.usage.cache_read_input_tokens is None
    assert _marked(response) is False


def test_a_response_is_marked_when_any_step_is() -> None:
    builder = ResponseBuilder()
    builder.add_step(Step("a", FinishReason.TOOL_CALLS, usage=Usage(5, 2)))
    builder.add_step(Step("b", FinishReason.STOP, usage=Usage(0, 0), usage_missing=True))  # type: ignore[call-arg]
    response = builder.to_response()
    assert _marked(response) is True
    assert [_marked(step) for step in response.steps] == [False, True]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (5, 2)


def test_control_a_response_whose_steps_all_carry_usage_is_not_marked() -> None:
    builder = ResponseBuilder()
    builder.add_step(Step("a", FinishReason.TOOL_CALLS, usage=Usage(5, 2)))
    builder.add_step(Step("b", FinishReason.STOP, usage=Usage(0, 0)))
    assert _marked(builder.to_response()) is False
