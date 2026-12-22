"""Fetching a URL a user or a model supplied, without reaching our own network.

The address is resolved and checked once, then dialled by that address, so a
name that resolves differently a second later cannot redirect the request.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import socket
import ssl
import threading
import time
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from collections.abc import Callable


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Dials one pre-checked address; the Host header keeps the URL's name."""

    def __init__(self, host: str, port: int | None, *, address: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self._pinned = address

    def connect(self) -> None:
        self.sock = self.raw_sock = socket.create_connection(
            (self._pinned, self.port), self.timeout
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """As above, with the certificate checked against the URL's hostname."""

    def __init__(self, host: str, port: int | None, *, address: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._pinned = address

    def connect(self) -> None:
        self.raw_sock = socket.create_connection((self._pinned, self.port), self.timeout)
        self.sock = self._context.wrap_socket(self.raw_sock, server_hostname=self.host)


def _resolve_host(host: str) -> list[str]:
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def _is_global(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return ip.is_global


def fetch_public_bytes(
    url: str,
    *,
    max_bytes: int,
    deadline_s: float,
    allow: Callable[[ipaddress.IPv4Address | ipaddress.IPv6Address], bool] = _is_global,
    resolve: Callable[[str], list[str]] = _resolve_host,
) -> tuple[bytes, str] | None:
    """GET a URL a user supplied: ``(body, content type)``, or None.

    The host is resolved once, every address must pass ``allow`` (globally
    routable by default), and the connection goes to the address that was
    checked, so DNS rebinding cannot swap in an internal one between the
    check and the connect. Only a 200 is accepted: a redirect could name a
    host the check never saw. ``deadline_s`` bounds the whole fetch, since a
    per-read timeout lets a server that drips bytes stall the caller
    indefinitely. Never raises.
    """
    deadline = time.monotonic() + deadline_s
    try:
        parts = urlparse(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    try:
        addresses = resolve(host)
        if not addresses or not all(allow(ipaddress.ip_address(a)) for a in addresses):
            return None
    except Exception:  # noqa: BLE001 — getaddrinfo raises UnicodeEncodeError on IDNA
        return None
    conn_cls = _PinnedHTTPSConnection if parts.scheme == "https" else _PinnedHTTPConnection
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    conn = conn_cls(host, port, address=addresses[0], timeout=deadline_s)
    # Socket timeouts are per read, so a server that drips the handshake or
    # the headers would outlast any of them: at the deadline, shut the
    # socket whatever phase the fetch is in.
    watchdog = threading.Timer(deadline_s, _shut, args=(conn,))
    watchdog.daemon = True
    watchdog.start()
    try:
        conn.request("GET", path, headers={"User-Agent": "VibeBot/8"})
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        chunks: list[bytes] = []
        size = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if conn.sock is not None:
                conn.sock.settimeout(remaining)
            chunk = resp.read1(65536)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                return None
            chunks.append(chunk)
        # The watchdog's shutdown reads as end-of-body: a body that "ended"
        # at the deadline was cut off, not complete.
        if time.monotonic() >= deadline:
            return None
        return b"".join(chunks), resp.getheader("Content-Type", "")
    except OSError, http.client.HTTPException, ValueError:
        return None
    finally:
        watchdog.cancel()
        conn.close()


def _shut(conn: _PinnedHTTPConnection | _PinnedHTTPSConnection) -> None:
    """Wake a read blocked on ``conn``; the fetch then fails with OSError."""
    sock = getattr(conn, "raw_sock", None)
    if sock is not None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)


def validate_external_url(url: str) -> bool:
    """Validate an external URL for safety (SSRF prevention).

    Checks applied:
    - Only http/https schemes allowed (blocks javascript:, data:, file:, ftp:, etc.)
    - Blocks private/reserved IPs (RFC 1918), loopback (127.x), and link-local (169.254.x)
    - Does NOT perform DNS resolution — hostnames are accepted and resolved at fetch time

    Args:
        url: URL to validate

    Returns:
        True if the URL appears safe, False otherwise
    """
    if not url or not url.startswith(("http://", "https://")):
        return False

    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
    except Exception:  # noqa: BLE001 — urlparse/hostname can raise on malformed input, not just ValueError
        return False
    if not hostname:
        return False

    # Check if hostname is a literal IP address
    try:
        ip_obj = ipaddress.ip_address(hostname)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            return False
    except ValueError:
        pass  # Not an IP literal — regular hostname, allow it

    return True


def resolves_to_public(url: str) -> bool:
    """Return True only if every resolved IP for the URL's host is globally
    routable. Closes the DNS-rebinding gap in validate_external_url (which
    accepts hostnames without resolving them)."""
    try:
        host = urlparse(url).hostname
    except ValueError:
        # urlparse raises on malformed authorities (e.g. "http://[").
        # Inside the try so this helper never raises for any caller.
        return False
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except Exception:  # noqa: BLE001 — getaddrinfo raises UnicodeEncodeError on IDNA
        # encoding failure, which is not an OSError subclass and would
        # otherwise escape as a bare exception.
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return bool(infos)
