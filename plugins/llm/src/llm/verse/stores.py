"""One open :class:`VerseStore` per channel, and whose avatar is whose."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

from supybot import ircutils

from .store import VerseStore, db_path_for_channel

if TYPE_CHECKING:
    from ..identity import Identity
    from .store import Entity


class VerseStores:
    """Opens a channel's store on first use and keeps it.

    A store is safe to use without the lock here; it carries its own.
    """

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._open: dict[str, VerseStore] = {}
        self._lock = threading.Lock()

    def open(self, channel: str) -> VerseStore:
        key = ircutils.toLower(channel)
        with self._lock:
            store = self._open.get(key)
            if store is None:
                store = self._open[key] = VerseStore(self._data_dir, channel)
            return store

    def purge(self, channel: str) -> None:
        """Forget the channel's store and delete its files.

        Both under the lock :meth:`open` takes, so a worker cannot reopen the
        store on files that are halfway gone. A worker already holding the
        store keeps its own connection; a write it has in flight may be lost.
        """
        with self._lock:
            store = self._open.pop(ircutils.toLower(channel), None)
            # Stores open lazily, so after a restart there is none to ask.
            path = Path(store.path) if store else db_path_for_channel(self._data_dir, channel)
            path.unlink(missing_ok=True)
            path.with_suffix(".db-wal").unlink(missing_ok=True)
            path.with_suffix(".db-shm").unlink(missing_ok=True)


def find_avatar(store: VerseStore, who: Identity) -> int | None:
    """The caller's avatar: by account if one is linked, else by nick.

    By nick only when the avatar has no account, as ``opt_in_avatar`` does:
    whoever holds a nick now need not be who made the avatar with it.
    """
    by_account = store.find_avatar_by_account(who.account) if who.account else None
    return by_account or store.find_avatar_by_nick(who.raw_nick, unowned_only=True)


def avatar_place(store: VerseStore, avatar_id: int) -> Entity | None:
    """Where the avatar is. The ``location`` attribute holds the place's name."""
    location = store.get_attribute(avatar_id, "location")
    if location is None:
        return None
    return store.find_entity_by_name(location, kind="place", active_only=True)


def scene_line(store: VerseStore, avatar_id: int) -> str:
    place = avatar_place(store, avatar_id)
    if place is None:
        return "You are nowhere in particular."
    return f"You are at {place.name}. {place.summary}".rstrip()
