"""The one urllib opener that refuses redirects. A leaf module: stdlib only."""

from __future__ import annotations

import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every 3xx (fail closed).

    A redirect could name a host the original URL check never saw (a 302 to
    169.254.169.254 lands instance metadata in the channel), and urllib would
    carry an API key or bearer token there with it.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        raise urllib.error.HTTPError(
            req.full_url, code, f"refused redirect to {newurl}", headers, fp
        )


def no_redirect_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(NoRedirect)
