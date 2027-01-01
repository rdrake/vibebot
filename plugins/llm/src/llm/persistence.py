"""SQLite persistence layer for LLM plugin.

Provides thread-safe database operations for reminders, scheduled tasks,
memories and usage tracking.  Uses thread-local connections with WAL mode for
concurrent read performance without the overhead of reconnecting on every call.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

# Stored in the database as ``PRAGMA user_version``.
SCHEMA_VERSION = 25
_SCHEMA_SQL = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")

# Reminders older than 24 hours past their fire_at are considered expired
EXPIRY_THRESHOLD_SECONDS = 86400  # 24 hours
# In private they wait for the person to come online, so they get longer.
PRIVATE_EXPIRY_SECONDS = 7 * 86400


class ReminderRow(NamedTuple):
    """A reminder loaded from the database."""

    id: int
    event_name: str
    nick: str
    channel: str
    message: str
    action_prompt: str
    account: str | None
    fire_at: float
    created_at: float
    chain_position: int
    recurrence_seconds: int | None
    recurrence_rrule: str | None
    watch_mode: bool
    reply_msgid: str = ""
    network: str = ""  # "" when set before the network was stored


class ScheduledLlmTaskRow(NamedTuple):
    """A scheduled LLM task loaded from the database."""

    id: int
    event_name: str
    creator_nick: str
    account: str | None
    channel: str
    network: str
    wire_msg: str
    prompt: str
    fire_at: float
    created_at: float
    recurrence_seconds: int | None
    recurrence_rrule: str | None
    chain_position: int
    watch_mode: bool
    reply_target: str | None = None

    def rehydrate_msg(self):
        """Build a fresh ``IrcMsg`` from the persisted wire string."""
        from supybot.ircmsgs import IrcMsg

        return IrcMsg(s=self.wire_msg)


def expiry_seconds(row: ReminderRow | ScheduledLlmTaskRow) -> int:
    """How long after its time a one-off entry may still be delivered."""
    place = (row.reply_target if isinstance(row, ScheduledLlmTaskRow) else None) or row.channel
    return EXPIRY_THRESHOLD_SECONDS if _is_channel(place) else PRIVATE_EXPIRY_SECONDS


def _is_channel(place: str) -> bool:
    return place.startswith(("#", "&", "+", "!"))


class FlightWatch(NamedTuple):
    """Someone waiting to hear that a flight landed. The fields are the columns
    of ``flight_watches``, in order."""

    id: int
    network: str
    target: str
    nick: str
    account: str | None
    ident: str
    created_at: float
    checked_at: float = 0.0
    flying: bool = False
    seen_at: float | None = None
    lat: float | None = None
    lon: float | None = None
    altitude_ft: int | None = None
    descending: bool = False
    outbox: str = ""
    ended: bool = False


class UsageSummary(NamedTuple):
    """Aggregated usage statistics."""

    total_requests: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost: float


class UsageBreakdown(NamedTuple):
    """Usage statistics grouped by a dimension (nick or channel)."""

    name: str
    total_requests: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost: float


class UsageRank(NamedTuple):
    """Rank position within a leaderboard.

    rank=0 means the entry has no usage data; rank=1 is the top spender.
    """

    rank: int  # 1-based position, 0 = no data
    total: int  # total entries in the leaderboard


class MemoryRow(NamedTuple):
    """A long-term memory (fact) about a user."""

    id: int
    nick: str
    fact: str
    source_channel: str
    created_at: float


class MemoryCandidate(NamedTuple):
    """A provisional fact about a user, awaiting enough mentions to promote.

    Candidates accumulate ``mentions`` each time the extractor reinforces
    them. Once ``mentions`` reaches the promotion threshold the row is
    moved into ``memories``. Untouched candidates are pruned after
    a TTL (the plugin uses 2 mentions and 14 days).
    """

    id: int
    nick: str
    fact: str
    mentions: int
    first_seen: float
    last_seen: float
    source_channel: str


class LLMDatabase:
    """SQLite database for LLM plugin persistence.

    Uses thread-local connections for thread safety: each thread gets its
    own long-lived connection (created lazily on first use).  WAL mode is
    set once per connection for concurrent read performance.
    """

    def __init__(self, db_path: str) -> None:
        """Create or open the database.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = db_path
        self._local = threading.local()
        # Set by close() (die()/__del__). A straggler worker or untracked
        # daemon thread that touches the DB after teardown then fails loudly
        # in _connect() instead of silently reopening a connection to a
        # database the process is finished with.
        self._closed = False
        self._create_schema()

    def _connect(self) -> sqlite3.Connection:
        """Return a thread-local connection, creating one if needed.

        Reuses connections within the same thread to avoid the overhead of
        opening a new connection (and re-setting WAL mode) on every call.
        WAL mode is persistent on the database file so it only needs to be
        set once per connection.

        If the cached connection was closed externally (e.g. by a caller
        that obtained it via ``_connect()`` and called ``conn.close()``),
        a fresh connection is created transparently.

        Returns:
            A sqlite3.Connection with WAL journal mode.
        """
        if self._closed:
            raise RuntimeError("LLMDatabase is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                # Cheapest possible liveness probe — never hits disk.
                conn.execute("SELECT 1")
                return conn
            except sqlite3.ProgrammingError:
                self._local.conn = None
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        self._local.conn = conn
        return conn

    @contextmanager
    def _write_txn(self) -> Generator[sqlite3.Connection]:
        """Yield a connection, commit on clean exit, rollback+raise on exception.

        Use for any write that relies on sqlite3's implicit transaction. Callers
        that issue their own ``BEGIN IMMEDIATE``
        must NOT use this helper -- they manage commit/rollback themselves.

        Reads should not use this helper; it adds a commit on every successful
        SELECT, which is harmless but obscures intent.
        """
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _create_schema(self) -> None:
        """Create the tables that are missing.

        To change a table: edit ``schema.sql``, raise ``SCHEMA_VERSION`` and add
        the step from the version before it here. Once the bot has started with
        it, the step can go.

        Raises:
            RuntimeError: The database is older than the code can read.
        """
        conn = self._connect()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version == 24:
            with self._write_txn():
                conn.execute("BEGIN")
                conn.execute("ALTER TABLE reminders ADD COLUMN network TEXT NOT NULL DEFAULT ''")
                conn.execute("PRAGMA user_version = 25")
            version = 25
        if 0 < version < SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.db_path} has schema version {version}; this version of the "
                f"plugin needs {SCHEMA_VERSION} and cannot upgrade it"
            )
        conn.executescript(_SCHEMA_SQL)
        if version == 0:
            # A PRAGMA takes no bound parameter.
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()

    def close(self) -> None:
        """Close the current thread's connection and mark the DB closed.

        Called only from ``die()`` and ``__del__`` (teardown), so marking
        the whole object closed is safe — it does not interfere with the
        per-connection transparent-reconnect path in ``_connect()``, which
        operates on a caller-closed borrowed connection rather than this
        method.
        """
        self._closed = True
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def __del__(self) -> None:
        """Best-effort cleanup of the current thread's connection."""
        self.close()

    # ------------------------------------------------------------------
    # Conversation persistence
    # ------------------------------------------------------------------

    def save_conversation(
        self,
        nick: str,
        channel: str,
        messages: list[dict[str, str]],
        last_activity: float,
    ) -> None:
        """Persist a conversation's messages to the database.

        Args:
            nick: User's IRC nick (lowercased before storage).
            channel: IRC channel (lowercased before storage).
            messages: List of message dicts (role + content).
            last_activity: Timestamp of last activity.
        """
        with self._write_txn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO conversations (nick, channel, messages, last_activity) "
                "VALUES (?, ?, ?, ?)",
                (nick.lower(), channel.lower(), json.dumps(messages), last_activity),
            )

    def delete_conversation(self, nick: str, channel: str) -> None:
        """Delete a conversation from the database.

        Args:
            nick: User's IRC nick.
            channel: IRC channel.
        """
        with self._write_txn() as conn:
            conn.execute(
                "DELETE FROM conversations WHERE nick = ? AND channel = ?",
                (nick.lower(), channel.lower()),
            )

    def load_conversations(self) -> list[tuple[str, str, list[dict[str, str]], float]]:
        """Load all conversations from the database.

        Returns:
            List of (nick, channel, messages, last_activity) tuples.
            Rows with corrupt JSON are logged and skipped.
        """
        log = logging.getLogger("supybot.plugins.LLM")
        conn = self._connect()
        rows = conn.execute(
            "SELECT nick, channel, messages, last_activity FROM conversations"
        ).fetchall()

        result: list[tuple[str, str, list[dict[str, str]], float]] = []
        corrupt: list[tuple[str, str]] = []
        for nick, channel, messages_json, last_activity in rows:
            try:
                messages = json.loads(messages_json)
            except json.JSONDecodeError, TypeError:
                log.warning("Skipping corrupt conversation for %s/%s", nick, channel)
                corrupt.append((nick, channel))
                continue
            result.append((nick, channel, messages, last_activity))

        # Delete all corrupt rows in a single transaction after iterating, so a
        # failure mid-cleanup can't leave a half-deleted set committed.
        if corrupt:
            with self._write_txn() as wconn:
                wconn.executemany(
                    "DELETE FROM conversations WHERE nick = ? AND channel = ?",
                    corrupt,
                )
        return result

    # ------------------------------------------------------------------
    # Reminder operations
    # ------------------------------------------------------------------

    def save_reminder(
        self,
        event_name: str,
        nick: str,
        channel: str,
        message: str,
        fire_at: float,
        *,
        action_prompt: str = "",
        account: str | None = None,
        chain_position: int = 1,
        recurrence_seconds: int | None = None,
        recurrence_rrule: str | None = None,
        watch_mode: bool = False,
        reply_msgid: str = "",
        network: str = "",
    ) -> int:
        """Save a reminder to the database.

        Args:
            event_name: Unique identifier for the reminder event.
            nick: IRC nick that created the reminder.
            channel: IRC channel the reminder was created in.
            message: Reminder message text.
            fire_at: Unix timestamp when the reminder should fire.
            action_prompt: Optional follow-up LLM prompt to run when reminder fires.
            account: Requester's resolved account name, or None if unknown.
            chain_position: 1-based position within the chain.
            recurrence_seconds: Numeric cadence (seconds) for recurring fires,
                or None for one-shot / RRULE-driven rows.
            recurrence_rrule: RFC 5545 RRULE string for calendar-driven cadences,
                or None for one-shot / numeric rows.
            watch_mode: True when the action LLM may emit ``[silent]`` to skip
                user-visible delivery for a fire (long-running watch).
            reply_msgid: msgid of the message that set the reminder, used to
                thread the fire under it. Empty when the server never
                negotiated message-tags or the setter was synthetic.
            network: Name of the network it was set on, the only one it is
                said on.

        Returns:
            The row ID of the inserted reminder.

        Raises:
            ValueError: If both ``recurrence_seconds`` and ``recurrence_rrule``
                are non-null (they are mutually exclusive).
            sqlite3.IntegrityError: If event_name already exists.
        """
        if recurrence_seconds is not None and recurrence_rrule is not None:
            raise ValueError("recurrence_seconds and recurrence_rrule are mutually exclusive")
        now = time.time()
        with self._write_txn() as conn:
            cursor = conn.execute(
                "INSERT INTO reminders "
                "(event_name, nick, channel, message, action_prompt, account, "
                "fire_at, created_at, chain_position, "
                "recurrence_seconds, recurrence_rrule, watch_mode, reply_msgid, network) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_name,
                    nick,
                    channel,
                    message,
                    action_prompt,
                    account,
                    fire_at,
                    now,
                    chain_position,
                    recurrence_seconds,
                    recurrence_rrule,
                    int(watch_mode),
                    reply_msgid,
                    network,
                ),
            )
            assert cursor.lastrowid is not None, "INSERT must produce a lastrowid"
            return cursor.lastrowid

    def delete_reminder(self, event_name: str) -> bool:
        """Delete a reminder by event name.

        Args:
            event_name: Unique identifier for the reminder event.

        Returns:
            True if a reminder was deleted, False if not found.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM reminders WHERE event_name = ?",
                (event_name,),
            )
            return cursor.rowcount > 0

    _REMINDER_COLUMNS = (
        "id, event_name, nick, channel, message, action_prompt, account, "
        "fire_at, created_at, chain_position, "
        "recurrence_seconds, recurrence_rrule, watch_mode, reply_msgid, network"
    )

    # A row is still live until ``expiry_seconds`` past its time, or recurring.
    # Recurring rows load however overdue they are, so a long outage does not
    # end a chain (see agenda.py).
    # The parameter is the time of the query. ``{place}`` is a column expression.
    _LIVE = (
        "(fire_at > ? - CASE WHEN substr({place}, 1, 1) IN ('#', '&', '+', '!') "
        f"THEN {EXPIRY_THRESHOLD_SECONDS} ELSE {PRIVATE_EXPIRY_SECONDS} END "
        "OR recurrence_seconds IS NOT NULL OR recurrence_rrule IS NOT NULL)"
    )
    _LIVE_REMINDER = _LIVE.format(place="channel")
    _LIVE_TASK = _LIVE.format(place="COALESCE(NULLIF(reply_target, ''), channel)")

    @staticmethod
    def _row_to_reminder(row: tuple) -> ReminderRow:
        # watch_mode is stored as INTEGER 0/1; expose as bool on the row.
        return ReminderRow(
            id=row[0],
            event_name=row[1],
            nick=row[2],
            channel=row[3],
            message=row[4],
            action_prompt=row[5],
            account=row[6],
            fire_at=row[7],
            created_at=row[8],
            chain_position=row[9],
            recurrence_seconds=row[10],
            recurrence_rrule=row[11],
            watch_mode=bool(row[12]),
            reply_msgid=row[13],
            network=row[14],
        )

    def load_pending_reminders(self) -> list[ReminderRow]:
        """Load reminders that are still pending delivery.

        Returns reminders in the future or overdue by less than
        ``expiry_seconds``. This allows delivery of slightly overdue reminders (e.g., after
        a bot restart) while excluding very old ones. Recurring chains load
        however overdue they are, so a long outage does not end them.

        Returns:
            List of ReminderRow ordered by fire_at ascending.
        """
        conn = self._connect()
        rows = conn.execute(
            f"SELECT {self._REMINDER_COLUMNS} FROM reminders "
            f"WHERE {self._LIVE_REMINDER} ORDER BY fire_at",
            (time.time(),),
        ).fetchall()
        return [self._row_to_reminder(row) for row in rows]

    def get_reminder(self, event_name: str) -> ReminderRow | None:
        """Indexed point-lookup by event_name."""
        row = (
            self._connect()
            .execute(
                f"SELECT {self._REMINDER_COLUMNS} FROM reminders WHERE event_name = ?",
                (event_name,),
            )
            .fetchone()
        )
        return self._row_to_reminder(row) if row else None

    def load_due_reminders(self, now: float) -> list[ReminderRow]:
        """Every reminder whose fire_at has come, however overdue, oldest first."""
        rows = (
            self._connect()
            .execute(
                f"SELECT {self._REMINDER_COLUMNS} FROM reminders "
                "WHERE fire_at <= ? ORDER BY fire_at",
                (now,),
            )
            .fetchall()
        )
        return [self._row_to_reminder(row) for row in rows]

    def reminder_fire_times(self) -> list[tuple[str, float]]:
        """``(event_name, fire_at)`` for every reminder, soonest first."""
        rows = (
            self._connect()
            .execute("SELECT event_name, fire_at FROM reminders ORDER BY fire_at")
            .fetchall()
        )
        return [(name, at) for name, at in rows]

    def update_reminder_fire_at(
        self, event_name: str, fire_at: float, *, chain_position: int
    ) -> None:
        """Move a recurring reminder to its next fire, keeping its row and id."""
        with self._write_txn() as conn:
            conn.execute(
                "UPDATE reminders SET fire_at = ?, chain_position = ? WHERE event_name = ?",
                (fire_at, chain_position, event_name),
            )

    # ------------------------------------------------------------------
    # Scheduled LLM task operations
    # ------------------------------------------------------------------

    _SCHEDULED_LLM_TASK_COLUMNS = (
        "id, event_name, creator_nick, account, channel, network, wire_msg, "
        "prompt, fire_at, created_at, recurrence_seconds, recurrence_rrule, "
        "chain_position, watch_mode, reply_target"
    )

    @staticmethod
    def _row_to_scheduled_llm_task(row: tuple) -> ScheduledLlmTaskRow:
        return ScheduledLlmTaskRow(
            id=row[0],
            event_name=row[1],
            creator_nick=row[2],
            account=row[3],
            channel=row[4],
            network=row[5],
            wire_msg=row[6],
            prompt=row[7],
            fire_at=row[8],
            created_at=row[9],
            recurrence_seconds=row[10],
            recurrence_rrule=row[11],
            chain_position=row[12],
            watch_mode=bool(row[13]),
            reply_target=row[14],
        )

    @staticmethod
    def _owner_where(*, account: str | None, nick: str) -> tuple[str, list[object]]:
        """Return SQL fragment + params matching scheduled-task ownership.

        If ``account`` is set, match by account (case-insensitive). Otherwise
        match by ``creator_nick`` among rows with ``NULL`` account
        (case-insensitive).
        """
        if account is not None:
            return "lower(account) = lower(?)", [account]
        return "account IS NULL AND lower(creator_nick) = lower(?)", [nick]

    def save_scheduled_llm_task(
        self,
        event_name: str,
        creator_nick: str,
        account: str | None,
        channel: str,
        network: str,
        wire_msg: str,
        prompt: str,
        fire_at: float,
        *,
        recurrence_seconds: int | None = None,
        recurrence_rrule: str | None = None,
        chain_position: int = 1,
        watch_mode: bool = False,
        reply_target: str | None = None,
    ) -> int:
        """Save a scheduled LLM task row.

        Raises:
            ValueError: if both recurrence kinds are non-null.
            sqlite3.IntegrityError: if event_name already exists.
        """
        if recurrence_seconds is not None and recurrence_rrule is not None:
            raise ValueError("recurrence_seconds and recurrence_rrule are mutually exclusive")
        now = time.time()
        with self._write_txn() as conn:
            cursor = conn.execute(
                "INSERT INTO scheduled_llm_tasks "
                "(event_name, creator_nick, account, channel, network, wire_msg, "
                "prompt, fire_at, created_at, recurrence_seconds, recurrence_rrule, "
                "chain_position, watch_mode, reply_target) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_name,
                    creator_nick,
                    account,
                    channel,
                    network,
                    wire_msg,
                    prompt,
                    fire_at,
                    now,
                    recurrence_seconds,
                    recurrence_rrule,
                    chain_position,
                    int(watch_mode),
                    reply_target,
                ),
            )
            assert cursor.lastrowid is not None, "INSERT must produce a lastrowid"
            return cursor.lastrowid

    def update_scheduled_llm_task_fire_at(
        self,
        event_name: str,
        fire_at: float,
        *,
        chain_position: int | None = None,
    ) -> None:
        """Update fire_at (and optionally chain_position) for a row."""
        with self._write_txn() as conn:
            if chain_position is None:
                conn.execute(
                    "UPDATE scheduled_llm_tasks SET fire_at = ? WHERE event_name = ?",
                    (fire_at, event_name),
                )
            else:
                conn.execute(
                    "UPDATE scheduled_llm_tasks SET fire_at = ?, chain_position = ? "
                    "WHERE event_name = ?",
                    (fire_at, chain_position, event_name),
                )

    def delete_scheduled_llm_task(self, event_name: str) -> bool:
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM scheduled_llm_tasks WHERE event_name = ?",
                (event_name,),
            )
            return cursor.rowcount > 0

    def load_due_scheduled_llm_tasks(self, now: float) -> list[ScheduledLlmTaskRow]:
        """Every task whose fire_at has come, however overdue, oldest first."""
        rows = (
            self._connect()
            .execute(
                f"SELECT {self._SCHEDULED_LLM_TASK_COLUMNS} FROM scheduled_llm_tasks "
                "WHERE fire_at <= ? ORDER BY fire_at",
                (now,),
            )
            .fetchall()
        )
        return [self._row_to_scheduled_llm_task(r) for r in rows]

    def scheduled_llm_task_fire_times(self) -> list[tuple[str, float]]:
        """``(event_name, fire_at)`` for every scheduled task, soonest first."""
        rows = (
            self._connect()
            .execute("SELECT event_name, fire_at FROM scheduled_llm_tasks ORDER BY fire_at")
            .fetchall()
        )
        return [(name, at) for name, at in rows]

    def get_scheduled_llm_task(self, event_name: str) -> ScheduledLlmTaskRow | None:
        """Indexed point-lookup by event_name."""
        conn = self._connect()
        row = conn.execute(
            f"SELECT {self._SCHEDULED_LLM_TASK_COLUMNS} "
            "FROM scheduled_llm_tasks WHERE event_name = ?",
            (event_name,),
        ).fetchone()
        return self._row_to_scheduled_llm_task(row) if row else None

    def load_scheduled_llm_tasks_for_target(self, target: str) -> list[ScheduledLlmTaskRow]:
        """Active rows whose creator_nick OR account matches ``target``.

        Owner-only callers identify another user by either the nick that
        scheduled the task or the account it was stored under,
        case-insensitively.
        """
        conn = self._connect()
        rows = conn.execute(
            f"SELECT {self._SCHEDULED_LLM_TASK_COLUMNS} "
            "FROM scheduled_llm_tasks "
            "WHERE (lower(creator_nick) = lower(?) OR lower(account) = lower(?)) "
            f"AND {self._LIVE_TASK} ORDER BY fire_at",
            (target, target, time.time()),
        ).fetchall()
        return [self._row_to_scheduled_llm_task(r) for r in rows]

    def load_scheduled_llm_tasks_for(
        self, *, account: str | None, nick: str
    ) -> list[ScheduledLlmTaskRow]:
        """Active rows owned by the caller. Case-insensitive Identity semantics."""
        where, params = self._owner_where(account=account, nick=nick)
        conn = self._connect()
        rows = conn.execute(
            f"SELECT {self._SCHEDULED_LLM_TASK_COLUMNS} "
            "FROM scheduled_llm_tasks "
            f"WHERE {where} AND {self._LIVE_TASK} ORDER BY fire_at",
            (*params, time.time()),
        ).fetchall()
        return [self._row_to_scheduled_llm_task(r) for r in rows]

    def count_scheduled_llm_tasks_for(self, *, account: str | None, nick: str, channel: str) -> int:
        """Count active rows owned by the caller in this channel.

        When ``account`` is non-None, count rows with that account regardless of
        nick. Otherwise count by raw nick. Comparisons are case-insensitive to
        match ``Identity.matches``.
        """
        where, params = self._owner_where(account=account, nick=nick)
        row = (
            self._connect()
            .execute(
                "SELECT COUNT(*) FROM scheduled_llm_tasks "
                f"WHERE {where} AND channel = ? AND {self._LIVE_TASK}",
                (*params, channel, time.time()),
            )
            .fetchone()
        )
        return int(row[0])

    # ------------------------------------------------------------------
    # Usage operations
    # ------------------------------------------------------------------

    def log_usage(
        self,
        nick: str,
        channel: str,
        command: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        prompt: str = "",
        status: str = "success",
        error_detail: str = "",
    ) -> None:
        """Log a usage event.

        Args:
            nick: IRC nick that triggered the command.
            channel: IRC channel or PM target.
            command: Command name (ask, code, draw).
            model: Model identifier used.
            prompt_tokens: Number of prompt tokens consumed.
            completion_tokens: Number of completion tokens generated.
            cost: Estimated cost in USD.
            prompt: The user's prompt text (for audit/flagging).
            status: Outcome status.  Known values: ``"success"``,
                ``"error"``, ``"content_blocked"``, ``"timeout"``,
                ``"silent"``, ``"auth_failure"``, ``"rate_limited"``.
                Audit-only: no usage query filters on it, so every row's
                spend counts toward the totals whatever its status.
            error_detail: Additional error context when status is not success.
        """
        with self._write_txn() as conn:
            conn.execute(
                "INSERT INTO usage "
                "(timestamp, nick, channel, command, model, prompt_tokens, "
                "completion_tokens, cost, prompt, status, error_detail, rendered_prompt) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '')",
                (
                    time.time(),
                    nick,
                    channel,
                    command,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cost,
                    prompt,
                    status,
                    error_detail,
                ),
            )

    _USAGE_SELECT = (
        "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), "
        "COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost), 0.0) FROM usage"
    )

    def _query_usage_summary(self, conditions: list[str], params: list[object]) -> UsageSummary:
        """Run the usage aggregation SELECT with optional AND-joined conditions.

        Conditions are conjunctive only. ``COUNT(*) + COALESCE`` guarantees a
        row, so no ``None``-row guard is needed.
        """
        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        row = (
            self._connect()
            .execute(
                f"{self._USAGE_SELECT}{where}",
                tuple(params),
            )
            .fetchone()
        )
        return UsageSummary(
            total_requests=row[0],
            total_prompt_tokens=row[1],
            total_completion_tokens=row[2],
            total_cost=row[3],
        )

    def get_usage_summary(self, since: float | None = None) -> UsageSummary:
        """Get aggregated usage statistics.

        Args:
            since: Optional Unix timestamp to filter results (only include
                   records after this time). If None, includes all records.

        Returns:
            UsageSummary with totals for requests, tokens, and cost.
        """
        conds: list[str] = []
        params: list[object] = []
        if since is not None:
            conds.append("timestamp >= ?")
            params.append(since)
        return self._query_usage_summary(conds, params)

    def get_usage_by_nick(self, since: float | None = None, limit: int = 5) -> list[UsageBreakdown]:
        """Get usage statistics grouped by nick, sorted by cost descending.

        Args:
            since: Optional Unix timestamp filter.
            limit: Maximum number of results to return.

        Returns:
            List of UsageBreakdown sorted by total_cost descending.
        """
        return self._get_usage_by_dimension("nick", since, limit)

    def get_usage_by_channel(
        self, since: float | None = None, limit: int = 5
    ) -> list[UsageBreakdown]:
        """Get usage statistics grouped by channel, sorted by cost descending.

        Args:
            since: Optional Unix timestamp filter.
            limit: Maximum number of results to return.

        Returns:
            List of UsageBreakdown sorted by total_cost descending.
        """
        return self._get_usage_by_dimension("channel", since, limit)

    def _get_usage_by_dimension(
        self, dimension: str, since: float | None, limit: int
    ) -> list[UsageBreakdown]:
        """Get usage grouped by a dimension (nick or channel).

        Args:
            dimension: Column name to group by ("nick" or "channel").
            since: Optional Unix timestamp filter.
            limit: Maximum number of results.

        Returns:
            List of UsageBreakdown sorted by total_cost descending.
        """
        assert dimension in ("nick", "channel"), f"Invalid dimension: {dimension}"
        # dimension is always a hardcoded column name from our own code,
        # never user input, so string interpolation is safe here.
        conn = self._connect()
        where, params = ("WHERE timestamp >= ? ", (since,)) if since is not None else ("", ())
        rows = conn.execute(
            f"SELECT {dimension}, COUNT(*), COALESCE(SUM(prompt_tokens), 0), "
            f"COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost), 0.0) "
            f"FROM usage {where}"
            f"GROUP BY {dimension} ORDER BY SUM(cost) DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [
            UsageBreakdown(
                name=row[0],
                total_requests=row[1],
                total_prompt_tokens=row[2],
                total_completion_tokens=row[3],
                total_cost=row[4],
            )
            for row in rows
        ]

    def get_usage_summary_for_channel(
        self, channel: str, since: float | None = None
    ) -> UsageSummary:
        """Get aggregated usage statistics for a specific channel.

        Args:
            channel: IRC channel name to filter by.
            since: Optional Unix timestamp filter.

        Returns:
            UsageSummary with totals for the given channel.
        """
        conds: list[str] = ["channel = ? COLLATE NOCASE"]
        params: list[object] = [channel]
        if since is not None:
            conds.append("timestamp >= ?")
            params.append(since)
        return self._query_usage_summary(conds, params)

    def get_usage_summary_for_nick(
        self, nick: str, since: float | None = None, channel: str | None = None
    ) -> UsageSummary:
        """Get aggregated usage statistics for a specific nick.

        Args:
            nick: IRC nick to filter by.
            since: Optional Unix timestamp filter.
            channel: Optional channel to further scope the query.

        Returns:
            UsageSummary with totals for the given nick (optionally in a channel).
        """
        conds: list[str] = ["nick = ? COLLATE NOCASE"]
        params: list[object] = [nick]
        if channel is not None:
            conds.append("channel = ? COLLATE NOCASE")
            params.append(channel)
        if since is not None:
            conds.append("timestamp >= ?")
            params.append(since)
        return self._query_usage_summary(conds, params)

    def get_channel_rank(self, channel: str, since: float | None = None) -> UsageRank:
        """Get the cost rank of a channel among all channels.

        Args:
            channel: IRC channel name.
            since: Optional Unix timestamp filter.

        Returns:
            UsageRank with 1-based rank (0 if channel has no usage).
        """
        return self._get_rank("channel", channel, since)

    def get_nick_rank(
        self, nick: str, since: float | None = None, channel: str | None = None
    ) -> UsageRank:
        """Get the cost rank of a nick among all nicks.

        Args:
            nick: IRC nick.
            since: Optional Unix timestamp filter.
            channel: Optional channel to scope the ranking.

        Returns:
            UsageRank with 1-based rank (0 if nick has no usage).
        """
        return self._get_rank("nick", nick, since, scope_channel=channel)

    def _get_rank(
        self,
        dimension: str,
        value: str,
        since: float | None,
        scope_channel: str | None = None,
    ) -> UsageRank:
        """Compute the cost rank of a value within a dimension.

        Uses a count-of-higher approach for SQLite compatibility (no window
        functions required): rank = number of entries with strictly higher
        total cost + 1.

        Args:
            dimension: Column to rank by ("nick" or "channel").
            value: The specific nick or channel to find the rank of.
            since: Optional Unix timestamp filter.
            scope_channel: Optional channel to scope the query (only for nick ranking).

        Returns:
            UsageRank with 1-based rank, or rank=0 if the value has no usage.
        """
        assert dimension in ("nick", "channel"), f"Invalid dimension: {dimension}"
        conn = self._connect()
        # Build WHERE clause fragments
        time_filter = "timestamp >= ?" if since is not None else None
        channel_filter = "channel = ? COLLATE NOCASE" if scope_channel is not None else None

        base_conditions = [c for c in (time_filter, channel_filter) if c]
        base_where = (" WHERE " + " AND ".join(base_conditions)) if base_conditions else ""
        base_params: list[object] = []
        if since is not None:
            base_params.append(since)
        if scope_channel is not None:
            base_params.append(scope_channel)

        # Total distinct entries
        total_row = conn.execute(
            f"SELECT COUNT(DISTINCT {dimension}) FROM usage{base_where}",
            tuple(base_params),
        ).fetchone()
        total = total_row[0] if total_row else 0

        # Get the value's total cost
        value_conditions = [f"{dimension} = ? COLLATE NOCASE"] + list(base_conditions)
        value_where = " AND ".join(value_conditions)
        value_params: list[object] = [value, *base_params]

        cost_row = conn.execute(
            f"SELECT COALESCE(SUM(cost), 0.0) FROM usage WHERE {value_where}",
            tuple(value_params),
        ).fetchone()
        value_cost = cost_row[0] if cost_row else 0.0

        if value_cost == 0.0:
            # Check if there's actually any usage for this value
            count_row = conn.execute(
                f"SELECT COUNT(*) FROM usage WHERE {value_where}",
                tuple(value_params),
            ).fetchone()
            if count_row is None or count_row[0] == 0:
                return UsageRank(rank=0, total=total)

        # Count entries with strictly higher cost
        rank_sql = (
            f"SELECT COUNT(*) FROM "
            f"(SELECT {dimension}, SUM(cost) AS total_cost "
            f"FROM usage{base_where} "
            f"GROUP BY {dimension}) sub "
            f"WHERE sub.total_cost > ?"
        )
        rank_params: list[object] = [*base_params, value_cost]
        rank_row = conn.execute(rank_sql, tuple(rank_params)).fetchone()
        rank = (rank_row[0] + 1) if rank_row else 1

        return UsageRank(rank=rank, total=total)

    # ------------------------------------------------------------------
    # Memory operations
    # ------------------------------------------------------------------

    def save_memory(self, nick: str, fact: str, source_channel: str) -> int:
        """Save a memory fact for a user.

        Args:
            nick: IRC nick (stored lowercased).
            fact: The fact to remember about the user.
            source_channel: Channel where the fact was learned.

        Returns:
            The row ID of the inserted memory.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "INSERT INTO memories (nick, fact, source_channel, created_at) VALUES (?, ?, ?, ?)",
                (nick.lower(), fact, source_channel.lower(), time.time()),
            )
            assert cursor.lastrowid is not None, "INSERT must produce a lastrowid"
            return cursor.lastrowid

    def get_memories(self, nick: str) -> list[MemoryRow]:
        """Get all memories for a user, most recent first.

        Args:
            nick: IRC nick (matched case-insensitively).

        Returns:
            List of MemoryRow ordered by created_at descending (newest first).
        """
        conn = self._connect()
        rows = conn.execute(
            "SELECT id, nick, fact, source_channel, created_at FROM memories "
            "WHERE nick = ? ORDER BY created_at DESC",
            (nick.lower(),),
        ).fetchall()
        return [MemoryRow(*row) for row in rows]

    def delete_memory(self, nick: str, memory_id: int) -> bool:
        """Delete a specific memory by ID and nick.

        The nick check prevents users from deleting other users' memories.

        Args:
            nick: IRC nick (must match the memory's owner).
            memory_id: Row ID of the memory to delete.

        Returns:
            True if a memory was deleted, False if not found or wrong owner.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM memories WHERE id = ? AND nick = ?",
                (memory_id, nick.lower()),
            )
            return cursor.rowcount > 0

    def update_memory(self, nick: str, memory_id: int, new_fact: str) -> bool:
        """Update the fact text of a specific memory.

        The nick check prevents users from editing other users' memories.

        Args:
            nick: IRC nick (must match the memory's owner).
            memory_id: Row ID of the memory to update.
            new_fact: The new fact text.

        Returns:
            True if a memory was updated, False if not found or wrong owner.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "UPDATE memories SET fact = ? WHERE id = ? AND nick = ?",
                (new_fact, memory_id, nick.lower()),
            )
            return cursor.rowcount > 0

    def delete_all_memories(self, nick: str) -> int:
        """Delete all memories for a user.

        Args:
            nick: IRC nick whose memories should be deleted.

        Returns:
            Number of memories deleted.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM memories WHERE nick = ?",
                (nick.lower(),),
            )
            return cursor.rowcount

    def increment_memory_saves(self, nick: str) -> int:
        """Increment the memory-saves-since-cleanup counter for a user.

        Args:
            nick: IRC nick (stored lowercased).

        Returns:
            The new counter value after incrementing.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "INSERT INTO memory_cleanup_state (nick, saves_since_cleanup) "
                "VALUES (?, 1) "
                "ON CONFLICT(nick) DO UPDATE SET saves_since_cleanup = saves_since_cleanup + 1 "
                "RETURNING saves_since_cleanup",
                (nick.lower(),),
            )
            row = cursor.fetchone()
            return row[0] if row else 0

    def reset_memory_saves(self, nick: str) -> None:
        """Reset the memory-saves-since-cleanup counter for a user.

        Args:
            nick: IRC nick (stored lowercased).
        """
        with self._write_txn() as conn:
            conn.execute(
                "UPDATE memory_cleanup_state SET saves_since_cleanup = 0 WHERE nick = ?",
                (nick.lower(),),
            )

    # ------------------------------------------------------------------
    # Memory candidate operations
    # ------------------------------------------------------------------

    def add_memory_candidate(self, nick: str, fact: str, source_channel: str) -> int:
        """Insert a new candidate fact for a user with mentions=1.

        Args:
            nick: IRC nick (stored lowercased).
            fact: The candidate fact text.
            source_channel: Channel where the fact was first observed.

        Returns:
            The row ID of the inserted candidate.
        """
        now = time.time()
        with self._write_txn() as conn:
            cursor = conn.execute(
                "INSERT INTO memory_candidates "
                "(nick, fact, mentions, first_seen, last_seen, source_channel) "
                "VALUES (?, ?, 1, ?, ?, ?)",
                (nick.lower(), fact, now, now, source_channel.lower()),
            )
            assert cursor.lastrowid is not None, "INSERT must produce a lastrowid"
            return cursor.lastrowid

    def get_memory_candidates(self, nick: str) -> list[MemoryCandidate]:
        """Get all candidates for a user, most-mentioned first.

        Args:
            nick: IRC nick (matched case-insensitively).

        Returns:
            Candidates ordered by mentions DESC, last_seen DESC.
        """
        conn = self._connect()
        rows = conn.execute(
            "SELECT id, nick, fact, mentions, first_seen, last_seen, source_channel "
            "FROM memory_candidates WHERE nick = ? "
            "ORDER BY mentions DESC, last_seen DESC",
            (nick.lower(),),
        ).fetchall()
        return [MemoryCandidate(*row) for row in rows]

    def reinforce_memory_candidate(
        self, candidate_id: int, nick: str, fact: str | None = None
    ) -> int:
        """Increment mentions and refresh last_seen for a candidate.

        The nick check prevents one user's extraction from mutating
        another's candidates.

        Args:
            candidate_id: Row ID of the candidate.
            nick: IRC nick (must match the candidate's owner).
            fact: Optional updated fact text (LLM may rephrase as it gathers
                evidence); ``None`` leaves the existing text untouched.

        Returns:
            The new mentions value, or 0 if the candidate was not found.
        """
        with self._write_txn() as conn:
            if fact is None:
                cursor = conn.execute(
                    "UPDATE memory_candidates "
                    "SET mentions = mentions + 1, last_seen = ? "
                    "WHERE id = ? AND nick = ? "
                    "RETURNING mentions",
                    (time.time(), candidate_id, nick.lower()),
                )
            else:
                cursor = conn.execute(
                    "UPDATE memory_candidates "
                    "SET mentions = mentions + 1, last_seen = ?, fact = ? "
                    "WHERE id = ? AND nick = ? "
                    "RETURNING mentions",
                    (time.time(), fact, candidate_id, nick.lower()),
                )
            row = cursor.fetchone()
            return row[0] if row else 0

    def delete_memory_candidate(self, candidate_id: int, nick: str) -> bool:
        """Delete a candidate by ID and nick.

        Args:
            candidate_id: Row ID of the candidate.
            nick: IRC nick (must match the candidate's owner).

        Returns:
            True if a candidate was deleted, False otherwise.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_candidates WHERE id = ? AND nick = ?",
                (candidate_id, nick.lower()),
            )
            return cursor.rowcount > 0

    def prune_memory_candidates(self, nick: str, older_than: float) -> int:
        """Delete a user's candidates whose last_seen is older than a cutoff.

        Args:
            nick: IRC nick (matched case-insensitively).
            older_than: Unix timestamp; candidates with last_seen strictly
                less than this are removed.

        Returns:
            Number of candidates deleted.
        """
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_candidates WHERE nick = ? AND last_seen < ?",
                (nick.lower(), older_than),
            )
            return cursor.rowcount

    # ------------------------------------------------------------------
    # User instruction operations
    # ------------------------------------------------------------------

    def get_instruction(self, nick: str) -> str | None:
        """Get the user's persistent instruction, or None if not set."""
        conn = self._connect()
        row = conn.execute(
            "SELECT instruction FROM user_instructions WHERE nick = ?",
            (nick.lower(),),
        ).fetchone()
        return row[0] if row else None

    def save_instruction(self, nick: str, instruction: str) -> None:
        """Save or overwrite the user's persistent instruction."""
        with self._write_txn() as conn:
            conn.execute(
                "INSERT INTO user_instructions (nick, instruction, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(nick) DO UPDATE SET instruction = excluded.instruction, "
                "updated_at = excluded.updated_at",
                (nick.lower(), instruction, time.time()),
            )

    def delete_instruction(self, nick: str) -> bool:
        """Delete the user's instruction. Returns True if one was deleted."""
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM user_instructions WHERE nick = ?",
                (nick.lower(),),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Per-user time zone (IANA name, set with @tz)
    # ------------------------------------------------------------------

    def get_user_timezone(self, nick: str) -> str | None:
        """Get the user's IANA time zone name, or None if not set."""
        conn = self._connect()
        row = conn.execute(
            "SELECT tz FROM user_timezones WHERE nick = ?",
            (nick.lower(),),
        ).fetchone()
        return row[0] if row else None

    def save_user_timezone(self, nick: str, tz: str) -> None:
        """Save or overwrite the user's time zone."""
        with self._write_txn() as conn:
            conn.execute(
                "INSERT INTO user_timezones (nick, tz, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(nick) DO UPDATE SET tz = excluded.tz, "
                "updated_at = excluded.updated_at",
                (nick.lower(), tz, time.time()),
            )

    def delete_user_timezone(self, nick: str) -> bool:
        """Delete the user's time zone. Returns True if one was deleted."""
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM user_timezones WHERE nick = ?",
                (nick.lower(),),
            )
            return cursor.rowcount > 0

    def get_clock_offset(self, nick: str) -> tuple[int | None, float] | None:
        """``(offset_seconds, probed_at)`` from the last CTCP TIME probe.

        ``offset_seconds`` is None when the client never answered; the whole
        result is None when the user was never probed.
        """
        conn = self._connect()
        row = conn.execute(
            "SELECT offset_seconds, probed_at FROM user_clock_offsets WHERE nick = ?",
            (nick.lower(),),
        ).fetchone()
        return (row[0], row[1]) if row else None

    def save_clock_offset(self, nick: str, offset_seconds: int | None) -> None:
        """Record a CTCP TIME probe's answer (None for silence)."""
        with self._write_txn() as conn:
            conn.execute(
                "INSERT INTO user_clock_offsets (nick, offset_seconds, probed_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(nick) DO UPDATE SET offset_seconds = excluded.offset_seconds, "
                "probed_at = excluded.probed_at",
                (nick.lower(), offset_seconds, time.time()),
            )

    def save_last_msgids(self, rows: list[tuple[str, str, str, str, float]], *, keep: int) -> None:
        """Upsert ``(network, channel, nick, msgid, seen_at)`` rows, then
        trim the table to the ``keep`` most recently seen."""
        with self._write_txn() as conn:
            conn.executemany(
                "INSERT INTO last_msgids (network, channel, nick, msgid, seen_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(network, channel, nick) DO UPDATE SET "
                "msgid = excluded.msgid, seen_at = excluded.seen_at",
                rows,
            )
            conn.execute(
                "DELETE FROM last_msgids WHERE rowid NOT IN "
                "(SELECT rowid FROM last_msgids ORDER BY seen_at DESC LIMIT ?)",
                (keep,),
            )

    def load_last_msgids(self, limit: int) -> list[tuple[str, str, str, str]]:
        """``(network, channel, nick, msgid)`` rows, oldest first, newest ``limit``."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT network, channel, nick, msgid FROM ("
            "SELECT network, channel, nick, msgid, seen_at FROM last_msgids "
            "ORDER BY seen_at DESC LIMIT ?) ORDER BY seen_at ASC",
            (limit,),
        ).fetchall()
        return [(r[0], r[1], r[2], r[3]) for r in rows]

    def add_nick_watch(self, network: str, nick: str, requester: str, target: str) -> None:
        """Record (or refresh) ``requester``'s watch on ``nick``."""
        with self._write_txn() as conn:
            conn.execute(
                "INSERT INTO nick_watches (network, nick, requester, target, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(network, nick, requester) DO UPDATE SET "
                "target = excluded.target, created_at = excluded.created_at",
                (network, nick.lower(), requester.lower(), target, time.time()),
            )

    def pop_nick_watches(
        self, network: str, nick: str, *, max_age: float | None = None
    ) -> list[tuple[str, str]]:
        """Remove every watch on ``nick``; return the ``(requester, target)``
        pairs younger than ``max_age`` seconds (all of them when None)."""
        cutoff = time.time() - max_age if max_age is not None else float("-inf")
        with self._write_txn() as conn:
            rows = conn.execute(
                "SELECT requester, target FROM nick_watches "
                "WHERE network = ? AND nick = ? AND created_at >= ?",
                (network, nick.lower(), cutoff),
            ).fetchall()
            conn.execute(
                "DELETE FROM nick_watches WHERE network = ? AND nick = ?",
                (network, nick.lower()),
            )
        return [(r[0], r[1]) for r in rows]

    def delete_nick_watch(self, network: str, nick: str, requester: str) -> bool:
        with self._write_txn() as conn:
            cur = conn.execute(
                "DELETE FROM nick_watches WHERE network = ? AND nick = ? AND requester = ?",
                (network, nick.lower(), requester.lower()),
            )
        return cur.rowcount > 0

    def list_nick_watches(
        self, network: str, requester: str | None = None, *, max_age: float | None = None
    ) -> list[str]:
        """Watched nicks on ``network`` (one requester's, or everyone's),
        dropping any older than ``max_age`` seconds first."""
        if max_age is not None:
            with self._write_txn() as conn:
                conn.execute(
                    "DELETE FROM nick_watches WHERE created_at < ?", (time.time() - max_age,)
                )
        conn = self._connect()
        if requester is None:
            rows = conn.execute(
                "SELECT DISTINCT nick FROM nick_watches WHERE network = ? ORDER BY nick",
                (network,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT nick FROM nick_watches WHERE network = ? AND requester = ? ORDER BY nick",
                (network, requester.lower()),
            ).fetchall()
        return [r[0] for r in rows]

    # ------------------------------------------------------------------
    # Flight watches
    # ------------------------------------------------------------------

    def add_flight_watch(self, watch: FlightWatch) -> None:
        """Store a new watch; its ``id`` is ignored and the database picks one."""
        columns = FlightWatch._fields[1:]
        with self._write_txn() as conn:
            conn.execute(
                f"INSERT INTO flight_watches ({', '.join(columns)}) "  # noqa: S608
                f"VALUES ({', '.join('?' * len(columns))})",
                watch[1:],
            )

    def flight_watches(self) -> list[FlightWatch]:
        """Every watch, oldest first, including one with only a line left to say."""
        columns = ", ".join(FlightWatch._fields)
        rows = self._connect().execute(
            f"SELECT {columns} FROM flight_watches ORDER BY id"  # noqa: S608
        )
        return [FlightWatch(*row) for row in rows]

    def update_flight_watch(self, watch: FlightWatch) -> None:
        """Store what a check found. Does nothing if the watch is gone."""
        columns = FlightWatch._fields[1:]
        with self._write_txn() as conn:
            conn.execute(
                f"UPDATE flight_watches SET {', '.join(f'{c} = ?' for c in columns)} "  # noqa: S608
                "WHERE id = ?",
                (*watch[1:], watch.id),
            )

    def delete_flight_watch(self, watch_id: int) -> bool:
        with self._write_txn() as conn:
            cur = conn.execute("DELETE FROM flight_watches WHERE id = ?", (watch_id,))
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # The commit last announced to the owner
    # ------------------------------------------------------------------

    def announced_commit(self) -> str | None:
        row = self._connect().execute("SELECT sha FROM announced_commit").fetchone()
        return row[0] if row else None

    def set_announced_commit(self, sha: str) -> None:
        with self._write_txn() as conn:
            conn.execute("INSERT OR REPLACE INTO announced_commit (id, sha) VALUES (1, ?)", (sha,))

    # ------------------------------------------------------------------
    # Avatar persona operations (verse-only, separate from user_instructions)
    # ------------------------------------------------------------------

    def get_avatar_persona(self, nick: str) -> str | None:
        """Get the user's avatar persona, or None if not set."""
        conn = self._connect()
        row = conn.execute(
            "SELECT persona FROM user_avatar_personas WHERE nick = ?",
            (nick.lower(),),
        ).fetchone()
        return row[0] if row else None

    def save_avatar_persona(self, nick: str, persona: str) -> None:
        """Save or overwrite the user's avatar persona."""
        with self._write_txn() as conn:
            conn.execute(
                "INSERT INTO user_avatar_personas (nick, persona, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(nick) DO UPDATE SET persona = excluded.persona, "
                "updated_at = excluded.updated_at",
                (nick.lower(), persona, time.time()),
            )

    def delete_avatar_persona(self, nick: str) -> bool:
        """Delete the user's avatar persona. Returns True if one was deleted."""
        with self._write_txn() as conn:
            cursor = conn.execute(
                "DELETE FROM user_avatar_personas WHERE nick = ?",
                (nick.lower(),),
            )
            return cursor.rowcount > 0
