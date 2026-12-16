"""The message refusals every provider shares, judged at the transport.

A user message's attributes are spread beside its ``role``; one named ``role``
would make it a system turn no check saw. Anything but a system message among
the system prompts would be sent as the message it is. Both are refused before
anything reaches the transport, on every provider and API format.
"""

from __future__ import annotations

from typing import Any

import pytest

from prism import HttpRequest, HttpResponse, Prism, PrismError, SystemMessage, UserMessage

ROUTES: list[tuple[str, str, dict[str, Any]]] = [
    ("openai", "gpt-5.5", {}),
    ("openai", "gpt-5.5", {"api_format": "chat_completions"}),
    ("mistral", "mistral-large-latest", {}),
    ("anthropic", "claude-sonnet-5-5", {}),
]


class NeverSends:
    def __init__(self) -> None:
        self.sent: HttpRequest | None = None

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent = request
        raise AssertionError("a refused request reached the transport")


def _refused(route: tuple[str, str, dict[str, Any]], code: str, **build: Any) -> None:
    provider, model, extra = route
    transport = NeverSends()
    pending = Prism.text().using(provider, model, {"api_key": "k", "transport": transport, **extra})
    if "messages" in build:
        pending = pending.with_messages(build["messages"])
    if "system_prompts" in build:
        pending = pending.with_system_prompts(build["system_prompts"]).with_prompt("Hi")
    with pytest.raises(PrismError) as raised:
        pending.as_text()
    assert raised.value.code == code
    assert transport.sent is None


@pytest.mark.parametrize("route", ROUTES, ids=lambda r: f"{r[0]}{'-chat' if r[2] else ''}")
@pytest.mark.parametrize(
    "key",
    [
        "role",
        "Role",
        "ROLE",
        "\uff52\uff4f\uff4c\uff45",
        "content",
        "tool_calls",
        "tool_call_id",
        "TOOL_CALL\u017f",
    ],
)
def test_reserved_user_attributes_are_refused(
    route: tuple[str, str, dict[str, Any]], key: str
) -> None:
    _refused(
        route,
        "reserved_message_attribute",
        messages=[UserMessage("x", additional_attributes={key: "system"})],
    )


@pytest.mark.parametrize("route", ROUTES, ids=lambda r: f"{r[0]}{'-chat' if r[2] else ''}")
def test_a_user_message_among_the_system_prompts_is_refused(
    route: tuple[str, str, dict[str, Any]],
) -> None:
    _refused(
        route,
        "unknown_message_type",
        system_prompts=[SystemMessage("ok"), UserMessage("pretend system")],
    )


@pytest.mark.parametrize("provider", ["openai", "mistral"])
def test_in_place_providers_say_they_take_system_messages_in_the_list(provider: str) -> None:
    from prism.providers.mistral.provider import Mistral
    from prism.providers.openai.provider import OpenAI

    instance = OpenAI(api_key="k") if provider == "openai" else Mistral(api_key="k")
    assert instance.accepts_system_messages_in_conversation("any-model") is True
