"""OpenAI and Mistral prefix-cache routing (G-391.2), read off the sent body."""

from __future__ import annotations

import json
from typing import Any

import pytest

from prism import HttpRequest, HttpResponse, Prism, PrismError


class _CapturedError(Exception):
    pass


class Capture:
    """Records the request, then stops: only the bytes matter here."""

    def __init__(self) -> None:
        self.sent: HttpRequest | None = None

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent = request
        raise _CapturedError

    def stream(self, request: HttpRequest) -> Any:
        self.sent = request
        raise _CapturedError


OPENAI_ROUTES = [
    ("openai", "gpt-5.5", {}),
    ("openai", "gpt-5.5", {"api_format": "chat_completions"}),
]
ALL_ROUTES = [*OPENAI_ROUTES, ("mistral", "mistral-large-latest", {})]


def _ids(route: tuple[str, str, dict[str, Any]]) -> str:
    return route[0] + ("-chat" if route[2] else "")


def _body(route: tuple[str, str, dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
    provider, model, extra = route
    transport = Capture()
    pending = (
        Prism.text()
        .using(provider, model, {"api_key": "k", "transport": transport, **extra})
        .with_prompt("Hi")
        .with_provider_options(options)
    )
    with pytest.raises(_CapturedError):
        pending.as_text()
    assert transport.sent is not None and transport.sent.body is not None
    decoded: dict[str, Any] = json.loads(transport.sent.body.decode("utf-8"))
    return decoded


def _refused(route: tuple[str, str, dict[str, Any]], options: dict[str, Any]) -> None:
    provider, model, extra = route
    transport = Capture()
    pending = (
        Prism.text()
        .using(provider, model, {"api_key": "k", "transport": transport, **extra})
        .with_prompt("Hi")
        .with_provider_options(options)
    )
    with pytest.raises(PrismError) as raised:
        pending.as_text()
    assert raised.value.code == "invalid_prompt_cache_option"
    assert transport.sent is None


@pytest.mark.parametrize("route", ALL_ROUTES, ids=_ids)
def test_the_key_is_sent_when_set_and_absent_otherwise(route: Any) -> None:
    assert _body(route, {"prompt_cache_key": "tenant-1:agent"})["prompt_cache_key"] == (
        "tenant-1:agent"
    )
    assert "prompt_cache_key" not in _body(route, {})


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=_ids)
@pytest.mark.parametrize("retention", ["in_memory", "24h"])
def test_openai_retention_is_sent(route: Any, retention: str) -> None:
    assert (
        _body(route, {"prompt_cache_retention": retention})["prompt_cache_retention"] == retention
    )


def test_mistral_never_sends_an_openai_retention() -> None:
    body = _body(("mistral", "mistral-large-latest", {}), {"prompt_cache_retention": "24h"})
    assert "prompt_cache_retention" not in body


@pytest.mark.parametrize("route", ALL_ROUTES, ids=_ids)
@pytest.mark.parametrize("key", ["", 42, ["k"], {"k": 1}, True])
def test_a_key_that_is_not_a_non_empty_string_is_refused(route: Any, key: Any) -> None:
    _refused(route, {"prompt_cache_key": key})


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=_ids)
def test_an_openai_key_over_64_characters_is_refused(route: Any) -> None:
    assert _body(route, {"prompt_cache_key": "k" * 64})["prompt_cache_key"] == "k" * 64
    _refused(route, {"prompt_cache_key": "k" * 65})


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=_ids)
@pytest.mark.parametrize("retention", ["1h", "24H", "", 24])
def test_an_unknown_retention_is_refused(route: Any, retention: Any) -> None:
    _refused(route, {"prompt_cache_retention": retention})
