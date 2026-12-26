"""A url that cannot be read is not on the error that refuses it, nor behind it.

The error a url parser raises quotes parts of the url, and a url can hold a
password. Python keeps an error raised while another was handled, also when the
traceback does not show it.

Assertions read only the error an app gets.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from http.client import HTTPException
from typing import Any

import pytest
from tests.test_guarded_fetch import FakeTransport, Resolver
from tests.test_provider_redirects import Server

from prism import (
    HttpRequest,
    HttpResponse,
    Image,
    Prism,
    PrismError,
    UrllibTransport,
    configure_providers,
)
from prism.http import UrllibStreamTransport

SECRET = "dummy-word"
#: Read as a port, so the parser quotes it.
URL = f"https://user:{SECRET}"


def fetch(url: str, *replies: HttpResponse) -> Any:
    return Image.from_url(url).fetch_public(transport=FakeTransport(replies), resolver=Resolver())


REFUSED: dict[str, Callable[[], Any]] = {
    "sent-as-it-is": lambda: UrllibTransport().send(HttpRequest("GET", f"{SECRET}@host/v1")),
    "passed-with-the-call": lambda: Prism.text().using("openai", "m", {"url": URL}),
    "in-a-provider-entry": lambda: configure_providers(
        {"url-errors": {"driver": "openai-compatible", "url": URL}}
    ),
    "of-media-to-fetch": lambda: fetch(URL),
    "of-a-redirect": lambda: fetch(
        "https://public.test/a", HttpResponse(302, b"", {"Location": f"//u:{SECRET}@[bad"})
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_the_error_holds_no_part_of_the_url(name: str) -> None:
    with pytest.raises((PrismError, ValueError)) as raised:
        pending = REFUSED[name]()
        pending.with_prompt("p").as_text()
    error = raised.value
    assert SECRET not in str(error)
    assert (error.__cause__, error.__context__) == (None, None)


@pytest.mark.parametrize("addresses", [(), ("10.0.0.5",)], ids=["unknown", "private"])
def test_nor_is_the_name_of_a_host_that_cannot_be_used(addresses: tuple[str, ...]) -> None:
    with pytest.raises(PrismError) as raised:
        Image.from_url(f"https://{SECRET}.test/a").fetch_public(resolver=Resolver(addresses))
    assert SECRET not in readable(raised.value)
    assert (raised.value.__cause__, raised.value.__context__) == (None, None)


def readable(error: BaseException) -> str:
    """Everything an app can read on an error, and on those kept behind it."""
    shown = [str(error), repr(error), repr(error.args), repr(vars(error))]
    shown.append(repr(getattr(error, "object", None)))
    shown += [readable(one) for one in (error.__cause__, error.__context__) if one is not None]
    return "\n".join(shown)


def assert_refused(ask: Callable[[], Any]) -> None:
    with pytest.raises((PrismError, ValueError, HTTPException)) as raised:
        ask()
    assert SECRET not in readable(raised.value)
    assert (raised.value.__cause__, raised.value.__context__) == (None, None)
    assert getattr(raised.value, "code", None) == "scheme_not_allowed"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    monkeypatch.setenv("NO_PROXY", "*")
    running = Server()
    yield running
    running.close()


@pytest.mark.parametrize(
    ("name", "how"),
    [("openai", "text"), ("openai", "stream"), ("anthropic", "text"), ("mistral", "text")],
)
def test_nor_is_one_with_a_letter_outside_ascii_after_the_host(
    name: str, how: str, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask(path: str) -> None:
        monkeypatch.setenv(f"{name.upper()}_URL", f"{server.url}/{path}?key={SECRET}")
        pending = Prism.text().using(name, "m", {"api_key": "k"}).with_prompt("p")
        _ = pending.as_text() if how == "text" else list(pending.as_stream())

    assert_refused(lambda: ask("caf\u00e9"))
    assert server.seen == []
    # The same url with that letter percent-encoded is sent, and answered 400.
    with pytest.raises(PrismError) as raised:
        ask("caf%C3%A9")
    assert (raised.value.code, len(server.seen)) == ("provider_response_error", 1)


@pytest.mark.parametrize(
    ("name", "how"),
    [("openai", "text"), ("openai", "stream"), ("anthropic", "text"), ("mistral", "text")],
)
def test_nor_is_one_that_stops_before_its_host(
    name: str, how: str, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask(url: str) -> None:
        monkeypatch.setenv(f"{name.upper()}_URL", url)
        pending = Prism.text().using(name, "m", {"api_key": "k"}).with_prompt("p")
        _ = pending.as_text() if how == "text" else list(pending.as_stream())

    # Without "@host" the password stands where a port would.
    assert_refused(lambda: ask(URL))
    with pytest.raises(PrismError) as raised:
        ask(server.url)
    assert (raised.value.code, len(server.seen)) == ("provider_response_error", 1)


@pytest.mark.parametrize("char", ["\u00e9", "\x7f"], ids=["accent", "delete"])
def test_nor_is_one_of_media_with_a_character_a_request_cannot_carry(char: str) -> None:
    url = f"https://public.test/a{char}.png?sig={SECRET}"
    assert_refused(lambda: Image.from_url(url).fetch_public(resolver=Resolver()))


@pytest.mark.parametrize("transport", [UrllibTransport().send, UrllibStreamTransport().stream])
@pytest.mark.parametrize(
    "char", [" ", "\n", "\x7f", "\u00e9"], ids=["space", "lf", "del", "accent"]
)
def test_nor_is_one_the_default_transports_are_given(
    transport: Callable[[HttpRequest], Any], char: str, server: Server
) -> None:
    url = f"{server.url}/a?key={SECRET}"
    assert_refused(lambda: transport(HttpRequest("GET", f"{url}{char}b")))
    assert server.seen == []
    assert transport(HttpRequest("GET", url)).status == 400
    assert len(server.seen) == 1


class ToServer:
    """The default transport, its pinned address replaced by the test server's."""

    def send(self, request: HttpRequest) -> HttpResponse:
        return UrllibTransport().send(replace(request, resolved_addresses=("127.0.0.1",)))


def test_media_redirected_to_an_invalid_url_is_refused_by_the_real_transport(
    server: Server,
) -> None:
    server.redirect = (302, f"http://[{SECRET}")
    url = server.url.replace("127.0.0.1", "public.test")
    with pytest.raises(PrismError) as raised:
        Image.from_url(f"{url}/a").fetch_public(transport=ToServer(), resolver=Resolver())
    assert raised.value.code == "redirect_refused"
    assert SECRET not in readable(raised.value)
    assert (raised.value.__cause__, raised.value.__context__, len(server.seen)) == (None, None, 1)
