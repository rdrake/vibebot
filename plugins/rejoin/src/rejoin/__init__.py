"""Rejoin: get the bot back into its configured channels."""

from __future__ import annotations

__version__ = "0.1.0"

from . import config, plugin

Class = plugin.Rejoin
configure = config.configure

__all__ = ["Class", "__version__", "configure"]
