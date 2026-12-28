"""A setting sent in a request header: its ends are cut, and what a header cannot carry is refused.

A key read from a file often ends in a newline, which is cut. Anything else a
header cannot carry is refused before a request is sent. The error names the
setting, and neither it nor anything it holds repeats the value.

Assertions read only the headers that were sent and the error an app gets.
"""

from __future__ import annotations

import traceback
from typing import Any

import pytest

from prism import Prism, PrismError
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.providers.anthropic.provider import Anthropic
from prism.providers.mistral.provider import Mistral
from prism.providers.openai.provider import OpenAI

VALUE = "dummy-value"
#: provider, its class, the setting, how the error names it, the header, the text before the value
SETTINGS = [
    ("openai", OpenAI, "api_key", "OpenAI API key", "Authorization", "Bearer "),
    ("openai", OpenAI, "organization", "OpenAI organization", "OpenAI-Organization", ""),
    ("openai", OpenAI, "project", "OpenAI project", "OpenAI-Project", ""),
    ("anthropic", Anthropic, "api_key", "Anthropic API key", "x-api-key", ""),
    ("mistral", Mistral, "api_key", "Mistral API key", "Authorization", "Bearer "),
]
#: Not a key or an account id, so any value the HTTP library sends is still sent.
OTHERS = [
    ("anthropic", Anthropic, "beta_features", "anthropic-beta header", "anthropic-beta", ""),
    ("anthropic", Anthropic, "api_version", "anthropic-version header", "anthropic-version", ""),
]
FIELDS = ("name", "kind", "setting", "called", "header", "before")


def ids(rows: list[Any]) -> list[str]:
    return [f"{provider}-{setting}" for provider, _, setting, *_ in rows]


secrets = pytest.mark.parametrize(FIELDS, SETTINGS, ids=ids(SETTINGS))
others = pytest.mark.parametrize(FIELDS, OTHERS, ids=ids(OTHERS))
settings = pytest.mark.parametrize(FIELDS, SETTINGS + OTHERS, ids=ids(SETTINGS + OTHERS))


class Recorder:
    def __init__(self) -> None:
        self.sent: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        return HttpResponse(status=500, headers={}, body=b'{"error":{"message":"fixture"}}')

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.sent.append(request)
        return HttpStreamResponse(status=500, headers={}, chunks=iter(['{"error":{}}']))


def ask(name: str, how: str, config: dict[str, Any]) -> tuple[Recorder, PrismError]:
    """The requests sent and the error: every reply is a failure, so there always is one."""
    recorder = Recorder()
    config = {"api_key": "k", "transport": recorder, "stream_transport": recorder, **config}
    with pytest.raises(PrismError) as raised:
        if how == "embeddings":
            Prism.embeddings().using(name, "m", config).from_input("p").as_embeddings()
        else:
            pending = Prism.text().using(name, "m", config).with_prompt("p")
            _ = pending.as_text() if how == "text" else list(pending.as_stream())
    return recorder, raised.value


REFUSED = {
    "newline-inside": f"{VALUE}\n{VALUE}",
    "null": f"{VALUE}\x00",
    "delete": f"{VALUE}\x7f",
    "control-after-the-end-was-cut": f"{VALUE}\x1f \r\n",
    "accented": f"{VALUE}\u00e9",
    "no-break-space": f"{VALUE}\u00a0",
    "outside-latin-1": f"{VALUE}\u200b",
    "surrogate": f"{VALUE}\ud800",
}
ANYWHERE = {name: REFUSED[name] for name in ("newline-inside", "outside-latin-1", "surrogate")}


def assert_refused(recorder: Recorder, error: PrismError, called: str) -> None:
    assert recorder.sent == []
    assert error.code == "invalid_request_header"
    assert called in str(error)
    assert (error.__cause__, error.__context__) == (None, None)
    shown = [str(error), repr(error), repr(error.args), repr(vars(error)), repr(error.to_dict())]
    # A traceback quotes source lines, never this value.
    shown.extend(traceback.format_exception(error))
    assert not [text for text in shown if VALUE in text]


@secrets
@pytest.mark.parametrize("value", REFUSED.values(), ids=REFUSED)
def test_a_character_a_header_cannot_carry_is_refused_before_sending(
    name: str, kind: Any, setting: str, called: str, header: str, before: str, value: str
) -> None:
    assert_refused(*ask(name, "text", {setting: value}), called)


@others
@pytest.mark.parametrize("value", ANYWHERE.values(), ids=ANYWHERE)
def test_so_is_one_the_http_library_refuses_in_another_header(
    name: str, kind: Any, setting: str, called: str, header: str, before: str, value: str
) -> None:
    assert_refused(*ask(name, "text", {setting: value}), called)


@others
@pytest.mark.parametrize(
    "value", ["caf\u00e9", "a\x7fb", "a\r\n b"], ids=["accent", "control", "fold"]
)
def test_another_header_that_was_sent_before_is_still_sent(
    name: str, kind: Any, setting: str, called: str, header: str, before: str, value: str
) -> None:
    recorder, _ = ask(name, "text", {setting: value})
    [request] = recorder.sent
    assert request.headers[header] == value


@settings
@pytest.mark.parametrize("ends", [("", "\n"), ("", "\r\n"), (" \t", " \t\r\n")])
def test_white_space_at_its_ends_is_not_sent(
    name: str,
    kind: Any,
    setting: str,
    called: str,
    header: str,
    before: str,
    ends: tuple[str, str],
) -> None:
    recorder, error = ask(name, "text", {setting: ends[0] + VALUE + ends[1]})
    assert error.code == "provider_response_error"
    [request] = recorder.sent
    assert request.headers[header] == before + VALUE


@settings
def test_what_a_header_can_carry_is_sent_as_it_is(
    name: str, kind: Any, setting: str, called: str, header: str, before: str
) -> None:
    value = "!a b\tc~"
    recorder, _ = ask(name, "text", {setting: value})
    [request] = recorder.sent
    assert request.headers[header] == before + value


@settings
def test_so_it_is_for_a_provider_built_by_the_app(
    name: str, kind: Any, setting: str, called: str, header: str, before: str
) -> None:
    from prism import register_provider

    recorder = Recorder()

    def built(value: str) -> str:
        provider = kind(**{"api_key": "k", "transport": recorder, setting: value})
        alias = f"header-{name}-{setting}-{len(value)}"
        register_provider(alias, lambda **_: provider)
        with pytest.raises(PrismError) as raised:
            Prism.text().using(alias, "m").with_prompt("p").as_text()
        return str(raised.value.code)

    assert (built(f"{VALUE}\n{VALUE}"), len(recorder.sent)) == ("invalid_request_header", 0)
    assert (built(f"{VALUE}\n"), len(recorder.sent)) == ("provider_response_error", 1)


OTHER_REQUESTS = [
    ("openai", "stream"),
    ("openai", "embeddings"),
    ("anthropic", "stream"),
    ("mistral", "stream"),
    ("mistral", "embeddings"),
]


@pytest.mark.parametrize(("name", "how"), OTHER_REQUESTS)
def test_every_kind_of_request_is_checked(name: str, how: str) -> None:
    refused, error = ask(name, how, {"api_key": f"{VALUE}\n{VALUE}"})
    assert (error.code, refused.sent) == ("invalid_request_header", [])
    sent, error = ask(name, how, {"api_key": f"{VALUE}\n"})
    assert (error.code, len(sent.sent)) == ("provider_response_error", 1)


KEYS = [
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("mistral", "MISTRAL_API_KEY"),
]


@pytest.mark.parametrize(("name", "variable"), KEYS)
def test_a_key_from_the_environment_is_checked_the_same_way(
    name: str, variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def asked(value: str) -> tuple[int, str]:
        monkeypatch.setenv(variable, value)
        recorder = Recorder()
        with pytest.raises(PrismError) as raised:
            config = {"transport": recorder}
            Prism.text().using(name, "m", config).with_prompt("p").as_text()
        return len(recorder.sent), str(raised.value.code)

    assert asked(f"{VALUE}\r{VALUE}") == (0, "invalid_request_header")
    assert asked(f"{VALUE}\r\n") == (1, "provider_response_error")


keys = pytest.mark.parametrize(
    ("name", "called", "header"),
    [
        (name, called, header)
        for name, _, setting, called, header, _ in SETTINGS
        if "key" in setting
    ],
    ids=["openai", "anthropic", "mistral"],
)


@keys
def test_an_empty_key_is_no_key(name: str, called: str, header: str) -> None:
    # A local server may need none.
    recorder, _ = ask(name, "text", {"api_key": ""})
    [request] = recorder.sent
    assert header not in request.headers


@keys
def test_a_key_of_only_white_space_is_refused(name: str, called: str, header: str) -> None:
    recorder, error = ask(name, "text", {"api_key": " \t\r\n"})
    assert (recorder.sent, error.code) == ([], "invalid_request_header")
    rest = "is empty after white space was cut. The request was not sent."
    assert str(error) == f"The {called} {rest}"


def test_the_error_reads_as_agreed() -> None:
    rest = "contains a character that can't be sent in a request header. The request was not sent."
    _, error = ask("openai", "text", {"api_key": "a\nb"})
    assert str(error) == f"The OpenAI API key {rest}"
    _, error = ask("anthropic", "text", {"beta_features": "a\nb"})
    assert str(error) == f"The Anthropic anthropic-beta header {rest}"
