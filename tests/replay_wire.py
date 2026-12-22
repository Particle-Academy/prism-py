"""Drive a conversation through the public API and read back what was SENT.

Shared by the replay-guard wire tests. Nothing here knows any pairing or
refusal rule: it records the request body a provider would have been sent, or
the refusal raised before anything was, and nothing else.

The transport records the request and then stops the call by raising
:class:`_Stop`, a ``BaseException`` no provider code catches, so the same
harness serves text, structured and stream without a canned answer per shape,
and no request can go further than the recording.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from prism import HttpRequest, HttpResponse, Prism, PrismError
from prism.schema import ObjectSchema, StringSchema
from prism.value_objects.messages import Message

__all__ = ["ENTRIES", "ROUTES", "Outcome", "send", "wire_messages"]

#: OpenAI Responses, OpenAI Chat Completions, Anthropic and Mistral.
ROUTES = ("anthropic", "openai", "chat_completions", "mistral")
ENTRIES = ("text", "structured", "stream")

_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-5",
    "chat_completions": "gpt-5",
    "mistral": "mistral-large-latest",
}

_SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("answer", "The answer"),), ("answer",))


class _Stop(BaseException):
    """Raised by the transport once the request is recorded."""


@dataclass
class _Recorder:
    sent: list[HttpRequest] = field(default_factory=list)

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        raise _Stop

    def stream(self, request: HttpRequest) -> Any:
        self.sent.append(request)
        raise _Stop


def _refuse_network(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a replay-guard wire test reached for the network")


@contextmanager
def _no_network() -> Iterator[None]:
    """Name resolution and connections fail loudly for the whole call."""
    saved = (socket.getaddrinfo, socket.create_connection, socket.socket.connect)
    socket.getaddrinfo = _refuse_network  # type: ignore[assignment]
    socket.create_connection = _refuse_network  # type: ignore[assignment]
    socket.socket.connect = _refuse_network  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.getaddrinfo, socket.create_connection, socket.socket.connect = saved  # type: ignore[method-assign]


@dataclass
class Outcome:
    """A refusal (its code, and how many requests went out first) or the body sent."""

    refused: str | None = None
    requests: int = 0
    body: dict[str, Any] | None = None


def _config(route: str, transport: _Recorder) -> dict[str, Any]:
    config: dict[str, Any] = {
        "api_key": "sk-test",
        "transport": transport,
        "stream_transport": transport,
    }
    if route == "chat_completions":
        config["api_format"] = "chat_completions"
        config["url"] = "https://llm.example.test/v1"
    return config


def _drive(
    route: str,
    messages: list[Message],
    entry: str,
    system_prompts: list[Any] | None,
    recorder: _Recorder,
    provider_options: dict[str, Any] | None = None,
) -> None:
    provider = "openai" if route == "chat_completions" else route
    pending: Any = Prism.structured() if entry == "structured" else Prism.text()
    if entry == "structured":
        pending.with_schema(_SCHEMA)
    pending.using(provider, _MODELS[route], _config(route, recorder))
    pending.with_messages(messages)
    if provider_options is not None:
        pending.with_provider_options(provider_options)
    if system_prompts is not None:
        pending.with_system_prompts(system_prompts)
    if entry == "structured":
        pending.as_structured()
    elif entry == "stream":
        list(pending.as_stream())
    else:
        pending.as_text()


def send(
    route: str,
    messages: list[Message],
    *,
    entry: str = "text",
    system_prompts: list[Any] | None = None,
    provider_options: dict[str, Any] | None = None,
) -> Outcome:
    """Send ``messages`` on ``route`` through ``entry``; never reaches a network."""
    recorder = _Recorder()
    with _no_network():
        try:
            _drive(route, messages, entry, system_prompts, recorder, provider_options)
        except _Stop:
            pass
        except PrismError as error:
            return Outcome(refused=error.code, requests=len(recorder.sent))
    assert len(recorder.sent) == 1, "exactly one request is recorded before the stop"
    body = recorder.sent[0].body
    assert body is not None
    return Outcome(body=json.loads(body.decode("utf-8")))


def wire_messages(route: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    """The message list of a sent body: ``input`` on Responses, ``messages`` elsewhere."""
    return list(body["input"] if route == "openai" else body["messages"])
