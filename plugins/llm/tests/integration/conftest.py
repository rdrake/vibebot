from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from .bot import LiveBot, running_bot


@pytest.fixture
def bot(tmp_path: Path) -> Generator[LiveBot]:
    """The whole bot on a real server, in #chan with alice and bob."""
    with running_bot(tmp_path) as live:
        yield live
