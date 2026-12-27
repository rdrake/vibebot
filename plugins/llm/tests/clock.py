"""The one clock of the test process, which the integration tests move forward.

``__init__`` imports this before anything imports the plugin: a
``clock=time.time`` in a signature keeps whatever ``time.time`` was then.
Until a test skips ahead it is the real time.
"""

import sys
import time

assert "llm" not in sys.modules, "the clock must be in place before the plugin is imported"

_real_time = time.time
_skipped = 0.0


def _now() -> float:
    return _real_time() + _skipped


def skip(seconds: float) -> None:
    global _skipped
    _skipped += seconds


def skipped() -> float:
    return _skipped


def reset() -> None:
    global _skipped
    _skipped = 0.0


time.time = _now
