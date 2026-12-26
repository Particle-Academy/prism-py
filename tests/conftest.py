"""Every test runs with the network beyond this host refused.

Name lookups, connections and datagrams are allowed only for loopback
(127.0.0.0/8, ::1, ``localhost``) and local socket paths. Anything else
raises :class:`StrayNetworkRequest`, a ``BaseException`` so that no code under
test can catch it as an ordinary error, and is also recorded so the test fails
at teardown even if something swallowed it. The guard is installed for the
whole session, in CI and locally, and has no switch: only a test marked
``live_network`` runs without it.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from typing import Any

import pytest

LIVE_MARKER = "live_network"
#: For the guard's own tests: the refusal is still raised, and the test asserts
#: it; only the teardown report of the refused call is left out.
EXPECTED_MARKER = "stray_request_expected"


class StrayNetworkRequest(BaseException):
    """A test reached for a host other than this one."""


_ORIGINAL = {
    "getaddrinfo": socket.getaddrinfo,
    "gethostbyname": socket.gethostbyname,
    "gethostbyname_ex": socket.gethostbyname_ex,
    "create_connection": socket.create_connection,
    "connect": socket.socket.connect,
    "connect_ex": socket.socket.connect_ex,
    "sendto": socket.socket.sendto,
}
_stray: list[str] = []
_live = False


def _is_loopback_host(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _is_local_address(address: Any) -> bool:
    if isinstance(address, (str, bytes)):  # a local socket path
        return True
    if isinstance(address, tuple) and address:
        return _is_loopback_host(address[0])
    return False


def _refuse(what: str) -> None:
    _stray.append(what)
    raise StrayNetworkRequest(f"a test reached for a host other than this one: {what}")


def _getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    if not _live and not _is_loopback_host(host):
        _refuse(f"lookup of {host!r}")
    return _ORIGINAL["getaddrinfo"](host, *args, **kwargs)


def _gethostbyname(host: Any) -> Any:
    if not _live and not _is_loopback_host(host):
        _refuse(f"lookup of {host!r}")
    return _ORIGINAL["gethostbyname"](host)


def _gethostbyname_ex(host: Any) -> Any:
    if not _live and not _is_loopback_host(host):
        _refuse(f"lookup of {host!r}")
    return _ORIGINAL["gethostbyname_ex"](host)


def _create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
    if not _live and not _is_local_address(address):
        _refuse(f"connection to {address!r}")
    return _ORIGINAL["create_connection"](address, *args, **kwargs)


def _connect(self: socket.socket, address: Any) -> Any:
    if not _live and not _is_local_address(address):
        _refuse(f"connection to {address!r}")
    return _ORIGINAL["connect"](self, address)


def _connect_ex(self: socket.socket, address: Any) -> Any:
    if not _live and not _is_local_address(address):
        _refuse(f"connection to {address!r}")
    return _ORIGINAL["connect_ex"](self, address)


def _sendto(self: socket.socket, data: Any, *args: Any) -> Any:
    address = args[-1] if args else None
    if not _live and not _is_local_address(address):
        _refuse(f"datagram to {address!r}")
    return _ORIGINAL["sendto"](self, data, *args)


def _install() -> None:
    socket.getaddrinfo = _getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = _gethostbyname  # type: ignore[assignment]
    socket.gethostbyname_ex = _gethostbyname_ex  # type: ignore[assignment]
    socket.create_connection = _create_connection  # type: ignore[assignment]
    socket.socket.connect = _connect  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = _connect_ex  # type: ignore[method-assign,assignment]
    socket.socket.sendto = _sendto  # type: ignore[method-assign,assignment]


_install()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{LIVE_MARKER}: the test talks to a real host; it is the only test run without "
        "the guard that refuses the network beyond this host.",
    )
    config.addinivalue_line(
        "markers",
        f"{EXPECTED_MARKER}: the test asserts the guard's refusal itself; the refusal is "
        "still raised.",
    )


@pytest.fixture(autouse=True)
def _no_stray_network_requests(request: pytest.FixtureRequest) -> Iterator[None]:
    global _live
    _stray.clear()
    _live = request.node.get_closest_marker(LIVE_MARKER) is not None
    try:
        yield
    finally:
        _live = False
        caught = list(_stray)
        _stray.clear()
    if caught and request.node.get_closest_marker(EXPECTED_MARKER) is None:
        pytest.fail(f"a test reached for a host other than this one: {caught}", pytrace=False)
