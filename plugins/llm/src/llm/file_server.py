"""Serves the bot's pages and images through Limnoria's web server.

Used only when ``httpRoot`` is unset. Set, it names a directory that another
web server, such as nginx, serves.
"""

from __future__ import annotations

import contextlib
import mimetypes
from pathlib import Path
from typing import Any, Protocol

import supybot.conf as conf
import supybot.httpserver as httpserver


class FileServerHost(Protocol):
    """What this module uses from the plugin."""

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802


class FileServer(httpserver.SupyHTTPServerCallback):
    """Files from one directory, by name; no listing and no way out of it."""

    name = "LLM"
    public = True

    def __init__(self, host: FileServerHost) -> None:
        super().__init__()
        self._host = host

    def _web_dir(self) -> Path:
        root = self._host.registryValue("httpRoot")
        return Path(root or conf.supybot.directories.data.web.dirize("llm"))

    def doGet(self, handler: httpserver.RequestHandler, path: str) -> None:  # noqa: N802
        """Answer with the file, 403 for a path outside the directory, or 404."""
        path = path.lstrip("/")
        if not path:
            return self._refuse(handler, 404)
        if ".." in path:
            return self._refuse(handler, 403)

        # Resolved, so a symlink cannot lead outside the directory either.
        try:
            root = self._web_dir().resolve()
            file = (root / path).resolve()
        except OSError, ValueError:
            return self._refuse(handler, 403)
        if not file.is_relative_to(root):
            return self._refuse(handler, 403)
        if not file.is_file():
            return self._refuse(handler, 404)

        content_type, _encoding = mimetypes.guess_type(str(file))
        try:
            content = file.read_bytes()
            handler.send_response(200)
            handler.send_header("Content-Type", content_type or "application/octet-stream")
            handler.send_header("Content-Length", str(len(content)))
            handler.end_headers()
            handler.wfile.write(content)
        except BrokenPipeError, ConnectionResetError:
            pass  # The reader hung up.
        except OSError:
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self._refuse(handler, 500)

    @staticmethod
    def _refuse(handler: httpserver.RequestHandler, status: int) -> None:
        handler.send_response(status)
        handler.end_headers()
