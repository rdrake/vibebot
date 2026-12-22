"""Images as bytes: what format they are, and fetching one somebody linked."""

from __future__ import annotations

import base64
import time
from io import BytesIO
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from .safe_fetch import fetch_public_bytes, resolves_to_public, validate_external_url

if TYPE_CHECKING:
    import logging
    from collections.abc import Sequence

MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}
_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}

# Anthropic's ceiling for one image. Images are fetched before the model is
# called, so it is time the user waits: a few of them, a short deadline each,
# and one budget for the turn.
_CHAT_MAX_BYTES = 5 * 1024 * 1024
_CHAT_MAX_COUNT = 4
_CHAT_SECONDS = 10.0
_CHAT_TURN_SECONDS = 20.0


def image_format(image_bytes: bytes) -> str | None:
    """Detect image format from magic bytes.

    Returns:
        Extension string ("png", "jpg", "webp", "gif") or None if unknown.
    """
    if image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if image_bytes[:3] == b"\xff\xd8\xff":
        return "jpg"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "webp"
    if image_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return None


def png_to_jpeg(image_bytes: bytes, quality: int = 85) -> tuple[bytes, str]:
    """``(bytes, extension)``: smaller as JPEG, or the PNG unchanged on any error."""
    try:
        from PIL import Image

        with Image.open(BytesIO(image_bytes)) as img:
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            return buf.getvalue(), "jpg"
    except Exception:
        return image_bytes, "png"


def is_image_url(url: str) -> bool:
    """A public http(s) link that ends in an image extension.

    The name may resolve differently by the time it is fetched, so the fetch
    checks again and pins the address it checked.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return False

    if ".." in parsed.path:
        return False

    valid_extensions = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp")
    if not any(parsed.path.lower().endswith(ext) for ext in valid_extensions):
        return False

    # Cheap static policy first (scheme, literal private IPs), DNS last.
    return validate_external_url(url) and resolves_to_public(url)


def download(
    url: str, *, log: logging.Logger, max_bytes: int = 20 * 1024 * 1024, deadline_s: float = 120
) -> tuple[bytes, str] | None:
    """Fetch an image from an untrusted URL: ``(bytes, extension)``.

    None for an unsafe URL, a private host, a redirect, too many bytes, or any
    failure. The extension comes from Content-Type, then the URL, then ``png``.
    """
    if not validate_external_url(url):
        log.warning("Refusing to fetch unsafe image URL: %s", url[:200])
        return None
    fetched = fetch_public_bytes(url, max_bytes=max_bytes, deadline_s=deadline_s)
    if fetched is None:
        log.warning("Failed to download image from %s", url[:200])
        return None
    data, content_type = fetched
    extension = _EXTENSIONS.get(content_type.split(";")[0].strip().lower())
    if extension is None:
        path = urlparse(url).path.lower()
        extension = next((e for e in MIME_TYPES if path.endswith(f".{e}")), "png")
    return data, extension


def chat_parts(urls: Sequence[str], log: logging.Logger) -> list[dict[str, Any]]:
    """The message parts that show the model these images.

    One that can't be loaded is named in text instead, so the model neither
    fails the turn nor describes a picture it never saw.
    """
    parts: list[dict[str, Any]] = []
    budget_end = time.monotonic() + _CHAT_TURN_SECONDS
    for i, url in enumerate(urls):
        remaining = min(_CHAT_SECONDS, budget_end - time.monotonic())
        inline = (
            _data_url(url, deadline_s=remaining, log=log)
            if i < _CHAT_MAX_COUNT and remaining > 0
            else None
        )
        if inline:
            parts.append({"type": "image_url", "image_url": {"url": inline}})
        else:
            parts.append({"type": "text", "text": f"(The image at {url} could not be loaded.)"})
    return parts


def _data_url(url: str, *, deadline_s: float, log: logging.Logger) -> str | None:
    """The image at ``url`` as a ``data:`` URL, or None if it can't be sent.

    The bot fetches it rather than the provider: Anthropic fetches a URL
    source itself and obeys robots.txt, so a host that disallows crawlers
    failed the whole turn with HTTP 400 (2026-10-22). The type comes from
    the bytes, since a host can serve an HTML page under an image URL.
    """
    fetched = download(url, log=log, max_bytes=_CHAT_MAX_BYTES, deadline_s=deadline_s)
    if fetched is None:
        return None
    data, _ = fetched
    media_type = MIME_TYPES.get(image_format(data) or "")
    if media_type is None or len(data) > _CHAT_MAX_BYTES:
        log.warning("image_not_inlined url=%s bytes=%i type=%s", url[:200], len(data), media_type)
        return None
    return f"data:{media_type};base64,{base64.b64encode(data).decode()}"
