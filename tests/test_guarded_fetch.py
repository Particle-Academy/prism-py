"""Behavioral evidence supplements the cross-language refusal table."""

from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from prism import ErrorCode, HttpRequest, HttpResponse, Image, PrismError, UrllibTransport


class Resolver:
    def __init__(self, addresses: Sequence[str] = ("93.184.216.34",)) -> None:
        self.addresses = addresses
        self.hosts: list[str] = []

    def resolve(self, host: str) -> Sequence[str]:
        self.hosts.append(host)
        return self.addresses


class FakeTransport:
    def __init__(self, responses: Sequence[HttpResponse] = ()) -> None:
        self.sent: list[HttpRequest] = []
        self.responses = iter(responses)

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        assert not request.follow_redirects
        return next(self.responses, HttpResponse(200, b"image", {"Content-Type": "image/png"}))


@pytest.mark.parametrize(
    "url,code",
    [
        ("file:///etc/passwd", "scheme_not_allowed"),
        ("gopher://public.test/x", "scheme_not_allowed"),
        ("//public.test/x", "scheme_not_allowed"),
        ("http:public.test/x", "scheme_not_allowed"),
        ("https://[bad]/x", "scheme_not_allowed"),
        ("https://public.test:bad/x", "scheme_not_allowed"),
        ("https://public.test/\nx", "scheme_not_allowed"),
        ("http://169.254.169.254/x", "private_address_refused"),
        ("http://127.0.0.1/x", "private_address_refused"),
        ("http://127.1/x", "private_address_refused"),
        ("http://0x7f000001/x", "private_address_refused"),
        ("http://2130706433/x", "private_address_refused"),
        ("http://0177.0.0.1/x", "private_address_refused"),
        ("http://10.0.0.5/x", "private_address_refused"),
        ("http://172.16.0.1/x", "private_address_refused"),
        ("http://192.168.0.1/x", "private_address_refused"),
        ("http://0.1.2.3/x", "private_address_refused"),
        ("http://240.0.0.1/x", "private_address_refused"),
        ("http://[::1]/x", "private_address_refused"),
        ("http://[::]/x", "private_address_refused"),
        ("http://[fd00::1]/x", "private_address_refused"),
        ("http://[fe80::1]/x", "private_address_refused"),
        ("http://[fe80::1%25eth0]/x", "private_address_refused"),
        ("http://[::127.0.0.1]/x", "private_address_refused"),
        ("http://[::7f00:1]/x", "private_address_refused"),
        ("http://[::2]/x", "private_address_refused"),
        ("http://[::ffff:93.184.216.34]/x", "private_address_refused"),
    ],
)
def test_initial_refusal_sends_nothing(url: str, code: str) -> None:
    transport, resolver = FakeTransport(), Resolver()
    with pytest.raises(PrismError) as refused:
        Image.from_url(url).fetch_public(transport=transport, resolver=resolver)
    assert refused.value.code == code
    assert transport.sent == []
    assert resolver.hosts == []


@pytest.mark.parametrize(
    "addresses,code",
    [
        ([], "host_did_not_resolve"),
        (["10.0.0.5"], "private_address_refused"),
        (["93.184.216.34", "10.0.0.5"], "private_address_refused"),
        (["10.0.0.5", "93.184.216.34"], "private_address_refused"),
        (["2001:4860:4860::8888", "::1"], "private_address_refused"),
        (["not-an-ip"], "private_address_refused"),
        (["::7f00:1"], "private_address_refused"),
    ],
)
def test_every_dns_answer_is_checked(addresses: list[str], code: str) -> None:
    transport = FakeTransport()
    with pytest.raises(PrismError) as refused:
        Image.from_url("https://evil.test/x").fetch_public(
            transport=transport, resolver=Resolver(addresses)
        )
    assert refused.value.code == code
    assert transport.sent == []


@pytest.mark.parametrize("url", ["https://93.184.216.34/x", "https://[2001:4860:4860::8888]/x"])
def test_public_literal_fetches_without_dns(url: str) -> None:
    transport, resolver = FakeTransport(), Resolver()
    image = Image.from_url(url)
    assert image.fetch_public(transport=transport, resolver=resolver) is image
    assert resolver.hosts == []
    assert image.raw_content() == b"image"
    assert image.mime_type() == "image/png"


@pytest.mark.parametrize(
    "target",
    [
        "http://169.254.169.254/x",
        "//127.0.0.1/x",
        "file:///etc/passwd",
        "http://[bad]/x",
        # Corpus url-0022 (G-366): loopback in a dotted IPv4 tail behind an
        # ISATAP interface identifier, reached by a redirect hop.
        "http://[2606:4700::5efe:127.0.0.1]/x.png",
        "http://[2002:808:808::5efe:169.254.169.254]/latest/meta-data/",
    ],
)
def test_redirect_is_checked_before_target_request(target: str) -> None:
    transport = FakeTransport([HttpResponse(302, b"", {"Location": target})])
    with pytest.raises(PrismError) as refused:
        Image.from_url("https://public.test/x").fetch_public(
            transport=transport, resolver=Resolver()
        )
    assert refused.value.code == "redirect_refused"
    assert [request.url for request in transport.sent] == ["https://public.test/x"]


def test_dns_is_rechecked_for_same_hostname() -> None:
    answers = iter([["93.184.216.34"], ["10.0.0.5"]])

    class RebindingResolver:
        def resolve(self, host: str) -> Sequence[str]:
            return next(answers)

    transport = FakeTransport([HttpResponse(302, b"", {"location": "/next"})])
    with pytest.raises(PrismError) as refused:
        Image.from_url("https://public.test/x").fetch_public(
            transport=transport, resolver=RebindingResolver()
        )
    assert refused.value.code == "redirect_refused"
    assert len(transport.sent) == 1


@pytest.mark.parametrize("answers", [[], ["10.0.0.5"]])
def test_redirect_hostname_must_resolve_publicly(answers: list[str]) -> None:
    class RedirectResolver:
        def resolve(self, host: str) -> Sequence[str]:
            return ["93.184.216.34"] if host == "public.test" else answers

    transport = FakeTransport([HttpResponse(302, b"", {"location": "https://private.test/target"})])
    with pytest.raises(PrismError) as refused:
        Image.from_url("https://public.test/x").fetch_public(
            transport=transport, resolver=RedirectResolver()
        )
    assert refused.value.code == "redirect_refused"
    assert [request.url for request in transport.sent] == ["https://public.test/x"]


@pytest.mark.parametrize("bound", [0, 2, 5])
def test_endless_public_redirect_chain_has_exact_bound_and_code(bound: int) -> None:
    transport = FakeTransport([HttpResponse(302, b"", {"location": "/next"})] * (bound + 2))
    with pytest.raises(PrismError) as refused:
        Image.from_url("https://public.test/x").fetch_public(
            transport=transport, resolver=Resolver(), max_redirects=bound
        )
    assert refused.value.code == "too_many_redirects"
    assert len(transport.sent) == bound + 1


@pytest.mark.parametrize("bound", [0, 2, 5])
def test_exactly_allowed_hops_still_succeed(bound: int) -> None:
    # Discrimination control: refusing every redirect would satisfy the refusal
    # above. Five allowed redirects must reach a sixth, successful request.
    transport = FakeTransport(
        [HttpResponse(302, b"", {"location": f"/{i}"}) for i in range(1, bound + 1)]
    )
    image = Image.from_url("https://public.test/0")
    image.fetch_public(transport=transport, resolver=Resolver(), max_redirects=bound)
    assert len(transport.sent) == bound + 1
    assert image.raw_content() == b"image"


def test_default_hop_allowance_is_five() -> None:
    transport = FakeTransport([HttpResponse(302, b"", {"location": "/next"})] * 7)
    with pytest.raises(PrismError) as refused:
        Image.from_url("https://public.test/x").fetch_public(
            transport=transport, resolver=Resolver()
        )
    assert refused.value.code == "too_many_redirects"
    assert len(transport.sent) == 6


@pytest.mark.parametrize("bound", [-1, 1.5, True])
def test_invalid_bound_never_sends(bound: int) -> None:
    transport = FakeTransport()
    with pytest.raises(ValueError):
        Image.from_url("https://public.test/x").fetch_public(
            transport=transport, resolver=Resolver(), max_redirects=bound
        )
    assert transport.sent == []


def test_public_redirects_preserve_mime_and_refresh_cached_bytes() -> None:
    transport = FakeTransport(
        [
            HttpResponse(302, b"", {"location": "../next"}),
            HttpResponse(307, b"", {"location": "https://other.test/end"}),
            HttpResponse(200, b"new", {"content-type": "application/octet-stream"}),
        ]
    )
    image = Image.from_url("https://public.test/a/start", "image/png")
    image._base64 = "b2xk"
    image.fetch_public(transport=transport, resolver=Resolver())
    assert [request.url for request in transport.sent] == [
        "https://public.test/a/start",
        "https://public.test/next",
        "https://other.test/end",
    ]
    assert image.mime_type() == "image/png"
    assert image.raw_content() == b"new"
    assert image.base64() == "bmV3"


def test_generated_failure_redacts_credentials_and_query() -> None:
    transport = FakeTransport([HttpResponse(403, b"secret")])
    with pytest.raises(PrismError) as failure:
        Image.from_url("https://alice:password@public.test/x?token=SECRET#secret").fetch_public(
            transport=transport, resolver=Resolver()
        )
    assert failure.value.code == "unfetchable_media"
    assert str(failure.value) == "Could not fetch the media payload: the server responded 403."
    assert failure.value.body is None


def test_missing_url_and_no_implicit_or_unguarded_fetch() -> None:
    with pytest.raises(PrismError) as failure:
        Image.from_base64("aGk=").fetch_public()
    assert failure.value.code == ErrorCode.UNFETCHABLE_MEDIA
    assert Image.from_url("http://127.0.0.1/x").raw_content() is None
    assert not hasattr(Image, "fetch")


def test_unrelated_resolver_and_transport_errors_propagate() -> None:
    error = RuntimeError("unrelated failure")

    class BrokenResolver:
        def resolve(self, host: str) -> Sequence[str]:
            raise error

    class BrokenTransport:
        def send(self, request: HttpRequest) -> HttpResponse:
            raise error

    for options in (
        {"resolver": BrokenResolver()},
        {"resolver": Resolver(), "transport": BrokenTransport()},
    ):
        with pytest.raises(RuntimeError) as failure:
            Image.from_url("https://public.test/x").fetch_public(**options)
        assert failure.value is error


@pytest.fixture
def local_server() -> Iterator[tuple[str, list[str]]]:
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            redirect = self.path.startswith("/redirect")
            status = int(self.path.rsplit("/", 1)[1]) if self.path.count("/") == 2 else 302
            self.send_response(status if redirect else 200)
            if redirect:
                self.send_header("Location", "/target")
            self.end_headers()
            self.wfile.write(b"bytes")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_real_loopback_is_refused_before_request(local_server: tuple[str, list[str]]) -> None:
    url, requests = local_server
    with pytest.raises(PrismError) as refused:
        Image.from_url(url).fetch_public()
    assert refused.value.code == "private_address_refused"
    assert requests == []


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_default_transport_returns_redirect_without_following(
    local_server: tuple[str, list[str]],
    status: int,
) -> None:
    # Exercise urllib itself, through the existing Transport API, not a
    # monkeypatched urlopen. Only the direct transport is used for loopback.
    url, requests = local_server
    response = UrllibTransport().send(
        HttpRequest("GET", url + f"/redirect/{status}", follow_redirects=False)
    )
    assert response.status == status
    assert requests == [f"/redirect/{status}"]
    assert response.headers["location"] == "/target"


def test_existing_transport_default_still_follows_redirects(
    local_server: tuple[str, list[str]],
) -> None:
    url, requests = local_server
    response = UrllibTransport().send(HttpRequest("GET", url + "/redirect"))
    assert response.status == 200
    assert requests == ["/redirect", "/target"]


# G-89. Every spelling below was ADMITTED by all three languages, so no
# cross-language comparison could see it. CGNAT holds Alibaba Cloud's metadata
# endpoint, and NAT64/6to4 addresses are 169.254.169.254 written in IPv6.
NON_PUBLIC = [
    "100.100.100.200",
    "100.64.0.1",
    "192.0.0.170",
    "192.0.2.1",
    "198.18.0.1",
    "198.51.100.1",
    "203.0.113.1",
    "224.0.0.1",
    "64:ff9b::a9fe:a9fe",
    "64:ff9b::169.254.169.254",
    "64:ff9b::7f00:1",
    "64:ff9b:1::a9fe:a9fe",
    "2002:a9fe:a9fe::",
    "2002:a00:5::1",
    "2001:0:4136:e378:8000:63bf:3fff:fdd2",
    "2001:db8::1",
    "100::1",
    "fec0::1",
    "ff02::1",
    "::ffff:7f00:1",
    "::7f00:1",
    "2002:808:808::5efe:7f00:1",
    "2002:808:808::5efe:169.254.169.254",
    "2002:808:808::200:5efe:a9fe:a9fe",
    "2001:4860::5efe:10.0.0.5",
    "2606:4700::5efe:127.0.0.1",
]


@pytest.mark.parametrize("address", NON_PUBLIC)
def test_non_public_literal_is_refused(address: str) -> None:
    transport, resolver = FakeTransport(), Resolver()
    host = f"[{address}]" if ":" in address else address
    with pytest.raises(PrismError) as caught:
        Image.from_url(f"http://{host}/x.png").fetch_public(transport=transport, resolver=resolver)
    assert caught.value.code == ErrorCode.PRIVATE_ADDRESS_REFUSED
    assert transport.sent == []


@pytest.mark.parametrize("address", NON_PUBLIC)
def test_non_public_dns_answer_is_refused(address: str) -> None:
    transport, resolver = FakeTransport(), Resolver([address])
    with pytest.raises(PrismError) as caught:
        Image.from_url("http://evil.test/x.png").fetch_public(
            transport=transport, resolver=resolver
        )
    assert caught.value.code == ErrorCode.PRIVATE_ADDRESS_REFUSED
    assert transport.sent == []


# The controls. An IPv6-only host behind DNS64 is TOLD 64:ff9b:: addresses for
# public sites, so refusing NAT64 outright would break every fetch there.
@pytest.mark.parametrize(
    "address",
    [
        "8.8.8.8",
        "64:ff9b::808:808",
        "2002:808:808::1",
        "2606:4700:4700::1111",
        "2606:4700::8.8.8.8",
        "2606:4700::5efe:8.8.8.8",
        "2002:808:808::5efe:808:808",
    ],
)
def test_public_answers_still_fetch_including_nat64_and_6to4(address: str) -> None:
    transport, resolver = FakeTransport(), Resolver([address])
    image = Image.from_url("https://public.test/x.png")
    assert image.fetch_public(transport=transport, resolver=resolver) is image
    assert len(transport.sent) == 1


# G-90. The URL is one the caller does not trust, so the size of its answer is
# not theirs to choose either. The cap reaches the TRANSPORT, which reads at most
# one byte past it, so an oversized answer is never held whole.
@pytest.fixture
def endless_server() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            if self.path == "/declared":
                self.send_header("Content-Length", "999999999")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b"x" * 65536)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_default_transport_reads_at_most_one_byte_past_the_cap(endless_server: str) -> None:
    response = UrllibTransport().send(
        HttpRequest("GET", endless_server + "/endless", max_body_bytes=4096)
    )
    assert len(response.body) == 4097


def test_the_default_transport_reads_nothing_past_a_declared_length_over_the_cap(
    endless_server: str,
) -> None:
    response = UrllibTransport().send(
        HttpRequest("GET", endless_server + "/declared", max_body_bytes=4096)
    )
    assert response.body == b""
    assert response.headers["content-length"] == "999999999"


class SizedTransport:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.body, self.headers = body, headers or {}
        self.sent: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent.append(request)
        return HttpResponse(200, self.body, self.headers)


def test_fetch_public_refuses_a_body_over_the_cap_and_asks_the_transport_to_bound_it() -> None:
    transport = SizedTransport(b"x" * 4097)
    with pytest.raises(PrismError) as caught:
        Image.from_url("https://public.test/x.png").fetch_public(
            transport=transport, resolver=Resolver(), max_bytes=4096
        )
    assert caught.value.code == ErrorCode.MEDIA_TOO_LARGE
    assert transport.sent[0].max_body_bytes == 4096


def test_fetch_public_refuses_a_declared_length_over_the_cap() -> None:
    transport = SizedTransport(b"", {"Content-Length": "999999999"})
    with pytest.raises(PrismError) as caught:
        Image.from_url("https://public.test/x.png").fetch_public(
            transport=transport, resolver=Resolver(), max_bytes=4096
        )
    assert caught.value.code == ErrorCode.MEDIA_TOO_LARGE


def test_fetch_public_accepts_a_body_exactly_at_the_cap() -> None:
    image = Image.from_url("https://public.test/x.png")
    assert (
        image.fetch_public(
            transport=SizedTransport(b"x" * 4096), resolver=Resolver(), max_bytes=4096
        )
        is image
    )


def test_fetch_public_caps_at_32_mib_by_default() -> None:
    transport = SizedTransport(b"x" * (32 * 1024 * 1024 + 1))
    with pytest.raises(PrismError) as caught:
        Image.from_url("https://public.test/x.png").fetch_public(
            transport=transport, resolver=Resolver()
        )
    assert caught.value.code == ErrorCode.MEDIA_TOO_LARGE
    assert transport.sent[0].max_body_bytes == 32 * 1024 * 1024


@pytest.mark.parametrize(
    ("replies", "text"),
    [
        (
            [(302, "http://10.0.0.1/a", b"")],
            "The media URL redirected to a refused destination.",
        ),
        ([(302, "/dummy-path/next", b"")] * 3, "The media URL redirected more than 2 times."),
        ([(302, "http://[bad", b"")], "The media URL redirected to an invalid URL."),
        ([(404, "", b"")], "Could not fetch the media payload: the server responded 404."),
        (
            [(302, "/dummy-path/next", b""), (404, "", b"")],
            "Could not fetch the media payload: the server responded 404.",
        ),
        ([(200, "9", b"abc")], "The media response declares 9 bytes, over the 3-byte cap."),
        ([(200, "", b"four")], "The media response sent more than the 3-byte cap."),
        ([(200, "3", b"four")], "The media response sent more than the 3-byte cap."),
    ],
    ids=[
        "refused",
        "endless",
        "invalid",
        "status",
        "status-after-a-redirect",
        "declared",
        "sent",
        "sent-more-than-declared",
    ],
)
def test_no_media_error_holds_a_part_of_the_url(
    replies: list[tuple[int, str, bytes]], text: str
) -> None:
    # A path can be a secret too, in a signed link.
    answers = [
        HttpResponse(status, body, {"Location" if status == 302 else "Content-Length": value})
        for status, value, body in replies
    ]
    with pytest.raises(PrismError) as failure:
        Image.from_url("https://public.test/dummy-path/a").fetch_public(
            transport=FakeTransport(answers), resolver=Resolver(), max_redirects=2, max_bytes=3
        )
    assert str(failure.value) == text
