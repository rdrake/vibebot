"""Where the pages and images the bot links to are stored and served from."""

from __future__ import annotations

import contextlib
import re
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urljoin, urlparse

import supybot.conf as conf
from supybot.utils.file import AtomicFile

from .pages import render_page, title_from_markdown
from .pictures import MIME_TYPES, image_format, png_to_jpeg
from .redirects import no_redirect_opener
from .reply_guards import image_url_host
from .safe_fetch import resolves_to_public, validate_external_url

if TYPE_CHECKING:
    import logging

_MAX_FILES = 1000
_UPLOAD_TIMEOUT = 120
_PUBLISHED_SUFFIXES = frozenset({".html", *(f".{extension}" for extension in MIME_TYPES)})


class WebHost(Protocol):
    """What this module uses from the plugin."""

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802
    def filehost_endpoint(self) -> str | None: ...
    def filehost_token(self, endpoint: str) -> str | None: ...


class WebRoot:
    """The bot's web directory, and the network's file host when it has one."""

    def __init__(self, host: WebHost, log: logging.Logger) -> None:
        self._host = host
        self._log = log

    def paths(self) -> tuple[str, str]:
        """The directory files go in and the public URL it is served at."""
        http_root = self._host.registryValue("httpRoot")
        url_base = self._host.registryValue("httpUrlBase")
        if not http_root:
            http_root = conf.supybot.directories.data.web.dirize("llm")
        if not url_base:
            server = conf.supybot.servers.http
            public_url = server.publicUrl() or f"http://localhost:{server.port()}"
            url_base = public_url.rstrip("/") + "/llm"
        return http_root, url_base

    def save_page(
        self, content: str | None, *, title: str | None = None, style: str = "answer"
    ) -> str | None:
        """Publish Markdown as a page: its URL, or None if there is nothing to save.

        ``title`` is what URL-title bots echo; without one it comes from the
        content. ``style`` is ``"answer"`` (plain, with maths) or ``"story"``
        (parchment).
        """
        if not content:
            return None
        bases = [self.paths()[1].rstrip("/") + "/"]
        if endpoint := self._endpoint():
            parsed = urlparse(endpoint)
            bases.append(f"{parsed.scheme}://{parsed.netloc}/")
        page = render_page(
            content, title=title or title_from_markdown(content), style=style, image_bases=bases
        )
        return self._write(style, "html", page.encode())

    def save_image(self, image_bytes: bytes, extension: str = "png") -> str | None:
        """Publish an image: its URL, or None if it could not be stored.

        It goes to the network's file host when there is one, and to the local
        directory otherwise or when that upload fails. ``extension`` is only used
        when the bytes don't say what they are.
        """
        extension = image_format(image_bytes) or extension
        if extension == "png":
            image_bytes, extension = png_to_jpeg(image_bytes)
        return self._upload(image_bytes, extension) or self._write("img", extension, image_bytes)

    def image_ref(self, url: str) -> str:
        """Reference to embed in a generated page: a bare filename for images we
        host next to the page, the absolute URL for externally-hosted ones."""
        _, url_base = self.paths()
        return url.rsplit("/", 1)[-1] if url.startswith(url_base.rstrip("/") + "/") else url

    def image_hosts(self) -> frozenset[str]:
        """Hosts that only this bot can legitimately publish images to.

        Both destinations `save_image` can return: the configured
        network's file host and the local HTTP root it falls back to
        (``httpUrlBase``). An image URL on one of these that the
        current turn did not mint is stale or invented -- see
        :func:`unminted_image_urls`. A URL anywhere else is somebody else's
        image and is none of our business.
        """
        candidates = [self.paths()[1], self._endpoint()]
        return frozenset(h for c in candidates if (h := image_url_host(c)))

    def clean_up(self) -> None:
        """Delete files past ``fileCleanupAge`` hours, then the oldest over the cap."""
        self._prune(
            self.paths()[0],
            max_age_hours=self._host.registryValue("fileCleanupAge"),
            max_files=_MAX_FILES,
        )

    def _write(self, prefix: str, extension: str, data: bytes) -> str | None:
        http_root, url_base = self.paths()
        filename = f"{prefix}_{secrets.token_hex(8)}.{extension}"
        try:
            Path(http_root).mkdir(parents=True, exist_ok=True)
            with AtomicFile(str(Path(http_root) / filename), "wb") as f:
                f.write(data)
        except OSError as e:
            self._log.error("Failed to save %s: %s", filename, e)
            return None
        return f"{url_base}/{filename}"

    def _endpoint(self) -> str:
        """Upload URL the IRC network advertises (draft/FILEHOST), or "" for none."""
        url = self._host.filehost_endpoint()
        return url if isinstance(url, str) and validate_external_url(url) else ""

    def _upload(self, image_bytes: bytes, extension: str) -> str | None:
        """Upload to the network's file host and return the public link.

        Returns None for every failure, so the caller stores the image locally.
        Each upload asks for its own token: they are single-use. The link gets
        posted to channels, so only an image on the host we uploaded to counts.
        """
        # The server chooses this address, and validate_external_url does no DNS.
        endpoint = self._endpoint()
        if not endpoint or not resolves_to_public(endpoint):
            return None
        token = self._host.filehost_token(endpoint)
        if not token:
            return None
        req = urllib.request.Request(
            endpoint,
            data=image_bytes,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": MIME_TYPES.get(extension, "application/octet-stream"),
                "User-Agent": "VibeBot/8",
            },
        )
        # A redirect could carry the bearer token to a host nobody checked.
        try:
            with no_redirect_opener().open(req, timeout=_UPLOAD_TIMEOUT) as resp:  # noqa: S310
                location = resp.headers.get("Location") or ""
        except urllib.error.HTTPError as e:
            reason = e.read(200).decode("utf-8", "replace")
            self._log.warning("Filehost upload to %s failed: HTTP %i: %s", endpoint, e.code, reason)
            return None
        except Exception as e:
            self._log.warning("Filehost upload to %s failed: %s", endpoint, e)
            return None

        # Comparing scheme and netloc also refuses "evil.example\\@host/x.png", which
        # urlparse calls host but a browser opens on evil.example.
        try:
            url = urljoin(endpoint, location)
            parsed = urlparse(url)
            ours = urlparse(endpoint)
            usable = (
                (parsed.scheme, parsed.netloc) == (ours.scheme, ours.netloc)
                and not re.search(r"[\s\\]", url)
                and ".." not in parsed.path
                and parsed.path.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif"))
            )
        except ValueError:
            usable = False
        if not usable:
            self._log.warning("Filehost upload returned an unusable link: %s", location[:200])
            return None
        return url

    def _prune(self, directory: str, *, max_age_hours: int, max_files: int) -> None:
        oldest_allowed = time.time() - max_age_hours * 3600
        files: list[tuple[float, Path]] = []
        for path in Path(directory).glob("*"):
            if path.suffix in _PUBLISHED_SUFFIXES:
                with contextlib.suppress(OSError):
                    files.append((path.stat().st_mtime, path))
        files.sort(reverse=True)
        for kept, (modified, path) in enumerate(files):
            if kept >= max_files or modified < oldest_allowed:
                with contextlib.suppress(OSError):
                    path.unlink()
