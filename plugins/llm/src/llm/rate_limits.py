"""How often each person may use a command.

A person's tier decides their limit: owners and admins have none, and trusted,
registered and unregistered users each have a count and a window per command
in the registry. A count of 0 means no limit.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any, Protocol

import supybot.ircdb as ircdb

UNLIMITED_TIERS = ("owner", "admin")
# Part of the setting's name for a tier: askRateLimitCount, askUnregRateLimitCount.
_TIER_SETTING = {"trusted": "Trusted", "unregistered": "Unreg", "registered": ""}


class Host(Protocol):
    log: logging.Logger

    def registryValue(self, name: str) -> Any: ...  # noqa: N802


def tier_of(prefix: str, account: str | None) -> str:
    """The tier of a sender: ``owner``, ``admin``, ``trusted``, ``registered``
    or ``unregistered``."""
    for capability in ("owner", "admin", "trusted"):
        if ircdb.checkCapability(prefix, capability):
            return capability
    return "registered" if account else "unregistered"


class RateLimits:
    """A sliding window of recent uses per command and person, in memory."""

    def __init__(self, host: Host) -> None:
        self._host = host
        self._lock = threading.Lock()
        self._uses: dict[tuple[str, str], collections.deque[float]] = {}

    def limit(self, command: str, tier: str) -> tuple[int, int]:
        """``(count, window in seconds)`` for a tier; a count of 0 is no limit."""
        prefix = f"{command}{_TIER_SETTING.get(tier, '')}RateLimit"
        return (
            self._host.registryValue(f"{prefix}Count"),
            self._host.registryValue(f"{prefix}Window"),
        )

    def is_over(self, command: str, who: str, tier: str, *, now: float | None = None) -> bool:
        """Whether ``who`` has used ``command`` up, without counting this as a use.

        Reminders and scheduled tasks ask this way: a busy chain must not
        spend its owner's own ``@ask`` allowance.
        """
        return self._check(command, who, tier, now, record=False)

    def use(self, command: str, who: str, tier: str, *, now: float | None = None) -> bool:
        """Count a use, and say whether it is allowed. A refused try counts too."""
        return not self._check(command, who, tier, now, record=True)

    def _check(self, command: str, who: str, tier: str, now: float | None, *, record: bool) -> bool:
        now = time.time() if now is None else now
        count, window = self.limit(command, tier)
        key = (command, who)
        with self._lock:
            uses = self._uses.pop(key, collections.deque())
            if count == 0:
                # Nothing kept: without a limit no later check would prune it.
                return False
            while uses and uses[0] <= now - window:
                uses.popleft()
            over = len(uses) >= count
            if record:
                uses.append(now)
            if uses:
                self._uses[key] = uses
            used = len(uses)
        if over:
            self._host.log.info(
                "rate_limited command=%s account=%s tier=%s count=%i limit=%i window=%ss",
                command,
                who,
                tier,
                used,
                count,
                window,
            )
        return over
