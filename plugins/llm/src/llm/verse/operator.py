"""What an operator can do to a channel's verse: edit it, dump it, purge it.

:func:`edit` is ``@versedit``. Each verb is one small function in
:data:`VERBS`, and every change goes through ``VerseStore.apply_direct``, which
validates it and leaves an audit row.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .store import VerseStore

DUMP_EVENT_LIMIT = 200
DUMP_PROPOSAL_LIMIT = 1000
PURGE_TOKEN_SECONDS = 60.0

_KINDS = ("avatar", "npc", "place", "faction", "item")


def edit(store: VerseStore, verb: str, body: str) -> str:
    """Run one ``@versedit`` verb and return the line to reply with.

    Raises ``ValueError``, ``LookupError`` or ``PermissionError`` with a
    message meant for the operator.
    """
    handler = VERBS.get(verb)
    if handler is None:
        raise ValueError(f"unknown verb: {verb!r}")
    return handler(store, verb, body)


def _apply(store: VerseStore, verb: str, op: str, **payload: Any) -> Any:
    return store.apply_direct(
        op=op, payload=payload, source="operator", provenance=f"@versedit {verb}"
    )


def _require_free_name(store: VerseStore, name: str) -> None:
    if store.active_name_exists(name):
        raise ValueError(f"an active entity named {name!r} already exists")


def _add(store: VerseStore, verb: str, body: str) -> str:
    parts = body.split(None, 1)
    if len(parts) < 2:
        raise ValueError("usage: versedit add <kind> <name> [:: summary]")
    kind, rest = parts
    name, _, summary = rest.partition("::")
    name = name.strip()
    if kind not in _KINDS:
        raise ValueError(f"kind must be {'|'.join(_KINDS)}")
    _require_free_name(store, name)
    new_id = _apply(store, verb, "add_entity", kind=kind, name=name, summary=summary.strip())
    return f"added {kind} #{new_id}: {name}"


def _pin(store: VerseStore, verb: str, body: str) -> str:
    eid = store.resolve_ref(body.strip())
    _apply(store, verb, "set_pinned", entity_id=eid, pinned=verb == "pin")
    return f"{verb}ned #{eid}"


def _set(store: VerseStore, verb: str, body: str) -> str:
    parts = body.split(None, 2)
    if len(parts) < 3:
        raise ValueError("usage: versedit set <ref> <key> <value>")
    ref, key, value = parts
    eid = store.resolve_ref(ref)
    _apply(store, verb, "set_attribute", entity_id=eid, key=key, value=value)
    return f"set {key} on #{eid}"


def _name(store: VerseStore, verb: str, body: str) -> str:
    ref, _, new_name = body.partition(" ")
    new_name = new_name.strip()
    if not new_name:
        raise ValueError("usage: versedit name <ref> <new-name>")
    eid = store.resolve_ref(ref)
    _require_free_name(store, new_name)
    _apply(store, verb, "update_entity", entity_id=eid, name=new_name)
    return f"renamed #{eid} -> {new_name}"


def _desc(store: VerseStore, verb: str, body: str) -> str:
    ref, _, summary = body.partition("::")
    eid = store.resolve_ref(ref.strip())
    _apply(store, verb, "update_entity", entity_id=eid, summary=summary.strip())
    return f"updated summary of #{eid}"


def _set_status(store: VerseStore, verb: str, body: str) -> str:
    eid = store.resolve_ref(body.strip())
    status = "retired" if verb == "retire" else "active"
    _apply(store, verb, "set_status", entity_id=eid, status=status)
    return f"{verb}d #{eid}"


def _relate(store: VerseStore, verb: str, body: str) -> str:
    head, _, note = body.partition("::")
    parts = head.split()
    if len(parts) != 3:
        raise ValueError("usage: versedit relate <ref> <kind> <ref> [:: note]")
    from_id, kind, to_id = store.resolve_ref(parts[0]), parts[1], store.resolve_ref(parts[2])
    rid = _apply(
        store, verb, "add_relation", from_id=from_id, to_id=to_id, kind=kind, note=note.strip()
    )
    return f"related #{from_id} -{kind}-> #{to_id} (relation #{rid})"


def _unrelate(store: VerseStore, verb: str, body: str) -> str:
    rid = int(body.strip())
    _apply(store, verb, "delete_relation", relation_id=rid)
    return f"deleted relation #{rid}"


def _event(store: VerseStore, verb: str, body: str) -> str:
    summary, _, ids = body.partition("@")
    entity_ids = [int(x) for x in ids.split(",") if x.strip().isdigit()]
    new_id = _apply(store, verb, "add_event", summary=summary.strip(), entity_ids=entity_ids)
    return f"added event #{new_id}"


def _edit_event(store: VerseStore, verb: str, body: str) -> str:
    ref, _, summary = body.partition("::")
    event_id = int(ref.strip())
    _apply(store, verb, "edit_event", event_id=event_id, summary=summary.strip())
    return f"edited event #{event_id}"


def _delete_event(store: VerseStore, verb: str, body: str) -> str:
    event_id = int(body.strip())
    _apply(store, verb, "delete_event", event_id=event_id)
    return f"deleted event #{event_id}"


def _show(store: VerseStore, verb: str, body: str) -> str:
    eid = store.resolve_ref(body.strip())
    ent = store.get_entity(eid)
    if ent is None:
        raise LookupError(f"entity #{eid} does not exist")
    attrs = store.list_attributes(eid)
    return f"#{eid} {ent.kind} {ent.name} [{ent.status}] — {ent.summary} | attrs={attrs}"


VERBS: dict[str, Callable[[VerseStore, str, str], str]] = {
    "add": _add,
    "pin": _pin,
    "unpin": _pin,
    "set": _set,
    "name": _name,
    "desc": _desc,
    "retire": _set_status,
    "restore": _set_status,
    "relate": _relate,
    "unrelate": _unrelate,
    "event": _event,
    "editevent": _edit_event,
    "delevent": _delete_event,
    "show": _show,
}


def dump(store: VerseStore, channel: str) -> dict[str, Any]:
    """The whole verse as plain data, for ``@versedump``.

    Proposals are ``apply_direct``'s audit trail, so with them the dump is a
    faithful backup. Events and proposals stop at the newest few.
    """
    with store.read_connection() as conn:
        entities = conn.execute(
            "SELECT id, kind, name, summary, status, created_at, updated_at"
            " FROM entities ORDER BY id ASC"
        ).fetchall()
        avatar_links = conn.execute(
            "SELECT entity_id, nick, account FROM avatar_link ORDER BY entity_id ASC"
        ).fetchall()
        aliases = conn.execute(
            "SELECT entity_id, alias FROM entity_alias ORDER BY entity_id ASC, alias ASC"
        ).fetchall()
    entity_keys = ("id", "kind", "name", "summary", "status", "created_at", "updated_at")
    return {
        "schema_version": 2,
        "channel": channel,
        "entities": [
            {
                **dict(zip(entity_keys, row, strict=True)),
                "attributes": store.list_attributes(row[0]),
            }
            for row in entities
        ],
        "relations": [
            {"id": r.id, "from_id": r.from_id, "to_id": r.to_id, "kind": r.kind, "note": r.note}
            for r in store.list_relations()
        ],
        "events": [
            {
                "id": ev.id,
                "ts": ev.ts,
                "summary": ev.summary,
                "entity_ids": list(ev.entity_ids),
                "source": ev.source,
            }
            for ev in store.recent_events(limit=DUMP_EVENT_LIMIT)
        ],
        "avatar_links": [
            {"entity_id": entity_id, "nick": nick, "account": account}
            for entity_id, nick, account in avatar_links
        ],
        "aliases": [{"entity_id": entity_id, "alias": alias} for entity_id, alias in aliases],
        "proposals": [
            {
                "id": pr.id,
                "created_at": pr.created_at,
                "op": pr.op,
                "payload": pr.payload,
                "provenance": pr.provenance,
                "status": pr.status,
            }
            for pr in store.list_proposals(limit=DUMP_PROPOSAL_LIMIT)
        ],
    }


class PurgeTokens:
    """The second step of ``@versepurge``: one short-lived token per channel.

    In memory only, so a restart forgets them.
    """

    def __init__(self) -> None:
        self._tokens: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def issue(self, channel: str) -> tuple[str, bool]:
        """A new token, and whether it replaced one that was still good."""
        token = secrets.token_hex(3)
        now = time.time()
        with self._lock:
            _, expires_at = self._tokens.get(channel, ("", 0.0))
            self._tokens[channel] = (token, now + PURGE_TOKEN_SECONDS)
        return token, now < expires_at

    def redeem(self, channel: str, presented: str) -> bool:
        """Use up the channel's token. False if it is wrong or too old."""
        # Read, compare and delete under one lock, so two confirmations
        # cannot both spend the same token.
        with self._lock:
            token, expires_at = self._tokens.get(channel, ("", 0.0))
            if time.time() >= expires_at:
                self._tokens.pop(channel, None)
                return False
            if not secrets.compare_digest(token.encode(), presented.encode()):
                return False
            del self._tokens[channel]
            return True
