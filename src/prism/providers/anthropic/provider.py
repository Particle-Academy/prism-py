"""The Anthropic provider, Messages API."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import closing
from typing import Any

from prism import canonical
from prism._php import data_get
from prism.errors import PrismError
from prism.http import (
    DEFAULT_TIMEOUT,
    HttpRequest,
    StreamTransport,
    Transport,
    UrllibStreamTransport,
    UrllibTransport,
)
from prism.providers.anthropic.rate_limits import parse_rate_limits
from prism.providers.anthropic.request_body import build_request_body, build_structured_body
from prism.providers.anthropic.response import last_text, parse_text_response
from prism.providers.anthropic.stream_events import AnthropicStreamMapper
from prism.providers.base import Provider
from prism.providers.config import (
    UNSET,
    Unset,
    anthropic_beta,
    configured_string,
    configured_url,
    inherits_environment_credentials,
    key_header,
    other_header,
    refuse_call_ids_restart,
    scoped_string,
    thinking_budget_default,
)
from prism.providers.replay_guards import names_the_way_out
from prism.streaming.events import ErrorEvent, StreamEvent
from prism.streaming.failure_usage import failure_aware_sse
from prism.structured.from_text import structured_from_text_response
from prism.structured.request import StructuredRequest
from prism.structured.response import StructuredResponse
from prism.text.request import Request
from prism.text.response import Response

__all__ = ["Anthropic"]

DEFAULT_URL = "https://api.anthropic.com/v1"

#: Pinned rather than tracking latest.
#:
#: The version header decides the response SHAPE. Floating it would let a
#: provider-side release change what this parser receives without a line of code
#: changing here — the drift the conformance corpus exists to catch, arriving
#: through a door the corpus cannot see.
DEFAULT_API_VERSION = "2023-06-01"


class Anthropic(Provider):
    """Talks to Anthropic's Messages API.

    Configuration comes from explicit constructor arguments, falling back to
    ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_URL`` / ``ANTHROPIC_API_VERSION`` /
    ``ANTHROPIC_BETA``. The legacy ``ANTHROPIC_BETA_FEATURES`` fallback warns
    only when consumed. Explicit ``None`` remains distinct from omission.

    ``transport`` is injectable so nothing here has to reach the network in a
    test.
    """

    def __init__(
        self,
        api_key: str | Unset | None = UNSET,
        url: str | Unset | None = UNSET,
        api_version: str | Unset | None = UNSET,
        beta_features: str | Unset | None = UNSET,
        transport: Transport | None = None,
        stream_transport: StreamTransport | None = None,
        timeout: float | None = None,
        default_thinking_budget: Any = UNSET,
        call_ids_restart_per_reply: object = UNSET,
    ) -> None:
        refuse_call_ids_restart(call_ids_restart_per_reply, "Anthropic")
        resolved_url = configured_url(url, "ANTHROPIC_URL", DEFAULT_URL, DEFAULT_URL)
        # Environment credentials belong to the environment's endpoint only.
        inherit = url is UNSET or inherits_environment_credentials(
            resolved_url, "ANTHROPIC_URL", DEFAULT_URL, DEFAULT_URL
        )
        self.url = resolved_url.rstrip("/")
        self.api_key = scoped_string(api_key, "ANTHROPIC_API_KEY", inherit, "")
        self.api_version = configured_string(
            api_version, "ANTHROPIC_API_VERSION", DEFAULT_API_VERSION
        )
        self.beta_features = anthropic_beta(beta_features)
        self.default_thinking_budget = thinking_budget_default(default_thinking_budget)
        self.timeout = timeout
        self._transport: Transport = transport or UrllibTransport()
        self._stream_transport: StreamTransport = stream_transport or UrllibStreamTransport()

    @names_the_way_out
    def text(self, request: Request) -> Response:
        return self._send(request, build_request_body(request, self.default_thinking_budget))

    def _send(self, request: Request, payload: dict[str, Any]) -> Response:
        body = canonical.encode(payload).encode("utf-8")
        response = self._transport.send(
            HttpRequest(
                method="POST",
                url=f"{self.url}/messages",
                headers=self._headers(len(body)),
                body=body,
                timeout=self.timeout if self.timeout is not None else DEFAULT_TIMEOUT,
                client_options=request.client_options,
            )
        )

        decoded = self._decode(response.status, response.body)

        if response.status >= 400:
            raise PrismError.provider_response_error(
                f"Anthropic error [{response.status}]: "
                f"{data_get(decoded, 'error.message', 'unknown')}",
                status=response.status,
                body=response.body.decode("utf-8", errors="replace"),
            )

        return parse_text_response(request, decoded, parse_rate_limits(response.headers))

    @names_the_way_out
    def stream(self, request: Request) -> Iterator[StreamEvent]:
        """The same generation, delivered as it arrives.

        The mapper is constructed PER CALL, not shared. It carries the message
        id, the accumulated text and the stop reason for one stream; a shared
        instance would let two concurrent generations read each other's blocks,
        which is the kind of bug that only appears under load and looks like the
        model hallucinating.
        """
        payload = {**build_request_body(request, self.default_thinking_budget), "stream": True}
        body = canonical.encode(payload).encode("utf-8")
        headers = {**self._headers(len(body)), "Accept": "text/event-stream"}

        response = self._stream_transport.stream(
            HttpRequest(
                method="POST",
                url=f"{self.url}/messages",
                headers=headers,
                body=body,
                timeout=self.timeout if self.timeout is not None else DEFAULT_TIMEOUT,
                client_options=request.client_options,
            )
        )

        if response.status >= 400:
            text = "".join(response.chunks)
            raise PrismError.provider_response_error(
                f"Anthropic error [{response.status}]: "
                f"{data_get(_loads(text), 'error.message', 'unknown')}",
                status=response.status,
                body=text,
            )

        return self._events(response.chunks, request)

    def _events(self, chunks: Iterator[str], request: Request) -> Iterator[StreamEvent]:
        mapper = AnthropicStreamMapper(request.messages)

        with closing(failure_aware_sse(chunks, mapper.failure_usage)) as payloads:
            for payload in payloads:
                if isinstance(payload, ErrorEvent):
                    yield payload
                    continue
                parsed = _stream_loads(payload)
                if parsed is None:
                    yield mapper.decode_failure()
                    break
                event = mapper.map(parsed)

                if event is not None:
                    yield event
                # The stream ends at message_stop, or at a failure: the calls
                # and the end are released by finish(), and nothing after is read.
                if mapper.stopped() or mapper.failed():
                    break

        yield from mapper.finish()

    @names_the_way_out
    def structured(self, request: StructuredRequest) -> StructuredResponse:
        """Structured output through Anthropic's native output_config.format."""
        return structured_from_text_response(
            self._send(request, build_structured_body(request, self.default_thinking_budget)),
            native_output_format=True,
            last_text_of=last_text,
        )

    # -- internals ---------------------------------------------------------

    def _headers(self, content_length: int) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Content-Length": str(content_length),
            "anthropic-version": other_header("Anthropic", "anthropic-version", self.api_version),
        }

        # Anthropic authenticates with x-api-key, not a bearer token. Omitted
        # entirely when not configured, rather than sent empty.
        if key := key_header("Anthropic", self.api_key):
            headers["x-api-key"] = key
        if beta := other_header("Anthropic", "anthropic-beta", self.beta_features):
            headers["anthropic-beta"] = beta

        return headers

    def _decode(self, status: int, body: bytes) -> dict[str, Any]:
        text = body.decode("utf-8", errors="replace")

        try:
            decoded = json.loads(text) if text else None
        except (ValueError, RecursionError):
            decoded = None

        if not isinstance(decoded, dict):
            raise PrismError.provider_response_error(
                f"Anthropic returned a body that is not a JSON object (status {status}).",
                status=status,
                body=text,
            )

        return decoded


def _loads(text: str) -> dict[str, Any]:
    return _stream_loads(text) or {}


def _stream_loads(text: str) -> dict[str, Any] | None:
    """What a stream sent, None when it is no object. Nothing at all is an empty one."""
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return None

    if parsed in (None, "", []):
        return {}
    return parsed if isinstance(parsed, dict) else None
