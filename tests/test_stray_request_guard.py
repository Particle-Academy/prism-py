"""No test reaches a host other than this one.

Every test runs with name lookups, connections and datagrams refused unless
they are for loopback (127.0.0.0/8, ::1, ``localhost``) or a local socket
path. A refused call raises ``StrayNetworkRequest``, which no code under test
can catch as an ordinary error, and the test fails. There is no switch to turn
it off; only a test marked ``live_network`` runs without it.

Every call made here stays on this host even where nothing refuses it: the
lookup is numeric-only (no name is resolved) and the connections are to
0.0.0.0, which the operating system refuses or routes to loopback.
"""

from __future__ import annotations

import socket

import pytest

REFUSED = "StrayNetworkRequest"

#: Each refusal here is asserted by the test; it is not reported again at teardown.
pytestmark = pytest.mark.stray_request_expected


def _refusal(call: object) -> str:
    try:
        call()  # type: ignore[operator]
    except BaseException as error:  # the refusal is not an Exception
        return type(error).__name__
    return "nothing raised"


def test_a_lookup_of_an_address_off_this_host_is_refused() -> None:
    assert (
        _refusal(
            lambda: socket.getaddrinfo(
                "192.0.2.1", 9, 0, socket.SOCK_STREAM, 0, socket.AI_NUMERICHOST
            )
        )
        == REFUSED
    )


def test_a_connect_to_an_address_off_loopback_is_refused() -> None:
    sock = socket.socket()
    sock.settimeout(0.05)
    try:
        assert _refusal(lambda: sock.connect(("0.0.0.0", 9))) == REFUSED
        assert _refusal(lambda: sock.connect_ex(("0.0.0.0", 9))) == REFUSED
    finally:
        sock.close()


def test_a_connection_to_an_address_off_loopback_is_refused() -> None:
    assert _refusal(lambda: socket.create_connection(("0.0.0.0", 9), timeout=0.05)) == REFUSED


def test_a_datagram_to_an_address_off_loopback_is_refused() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        assert _refusal(lambda: sock.sendto(b"x", ("0.0.0.0", 9))) == REFUSED
    finally:
        sock.close()


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_control_a_connection_to_loopback_is_allowed(host: str) -> None:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    try:
        client = socket.create_connection((host, port), timeout=1)
        client.close()
    finally:
        server.close()
