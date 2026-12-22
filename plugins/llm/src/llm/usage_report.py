"""What ``@usage`` answers: the month's spending by channel and by person."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol

import supybot.ircdb as ircdb
import supybot.ircutils as ircutils
from supybot.i18n import PluginInternationalization

from .identity import UNAUTHENTICATED_KEY_PREFIX

if TYPE_CHECKING:
    from supybot import callbacks
    from supybot.ircmsgs import IrcMsg

    from .context import ConversationContext
    from .executor import LLMExecutor
    from .identity import Caller
    from .persistence import LLMDatabase, UsageRank, UsageSummary
    from .turn_log import TurnLog

_ = PluginInternationalization("LLM")


class UsageHost(Protocol):
    """What this module uses from the plugin."""

    db: LLMDatabase
    context: ConversationContext
    turn_log: TurnLog
    _llm_executor: LLMExecutor

    def _resolve_caller(self, irc: callbacks.Irc, msg: IrcMsg) -> Caller: ...
    def _resolve_nick_to_identity(self, irc: callbacks.Irc, nick: str) -> str: ...


def _midnight() -> datetime:
    """The start of today, UTC."""
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def _start_of_month() -> float:
    return _midnight().replace(day=1).timestamp()


def _usage_text(label: str, summary: UsageSummary, rank: UsageRank, group: str) -> str:
    """``label: $cost (N requests, rank r/t group)``; no rank without usage."""
    ranked = f", rank {rank.rank}/{rank.total} {group}" if rank.rank > 0 else ""
    return f"{label}: ${summary.total_cost:.4f} ({summary.total_requests} requests{ranked})"


class UsageReport:
    """Answers ``@usage`` for a person, a channel or, for an admin, everything."""

    def __init__(self, host: UsageHost) -> None:
        self._host = host

    def reply(self, irc: callbacks.Irc, msg: IrcMsg, target: str | None) -> None:
        """Answer for ``target``, or for where the question was asked."""
        # Strip IRC status prefixes (@op, +voice, %halfop) from nick targets
        if target and not ircutils.isChannel(target):
            target = target.lstrip("@+%")
        if target and ircutils.isChannel(target):
            irc.reply(self._channel_text(target, _start_of_month()), prefixNick=False)
        elif target:
            self._nick(irc, msg, target)
        elif msg.channel:
            self._here(irc, msg)
        elif ircdb.checkCapability(msg.prefix, "admin"):
            self._overview(irc)
        else:
            irc.error(_("You need the 'admin' capability to view global usage stats."))

    def _overview(self, irc: callbacks.Irc) -> None:
        """Show global usage overview via PM (admin only)."""
        month_start = _start_of_month()
        today = self._host.db.get_usage_summary(since=_midnight().timestamp())
        month = self._host.db.get_usage_summary(since=month_start)
        top_users = self._host.db.get_usage_by_nick(since=month_start, limit=5)
        top_channels = self._host.db.get_usage_by_channel(since=month_start, limit=5)

        # Format response
        parts = []
        parts.append(f"Today: ${today.total_cost:.4f} ({today.total_requests} requests)")
        parts.append(f"This month: ${month.total_cost:.4f} ({month.total_requests} requests)")

        if top_users:
            # Show the nick, not the unauthenticated storage key's "!" prefix.
            user_parts = [
                f"{u.name.removeprefix(UNAUTHENTICATED_KEY_PREFIX)} ${u.total_cost:.4f}"
                for u in top_users
            ]
            parts.append(f"Top users: {', '.join(user_parts)}")

        if top_channels:
            chan_parts = [f"{c.name} ${c.total_cost:.4f}" for c in top_channels]
            parts.append(f"Top channels: {', '.join(chan_parts)}")

        # Global context stats
        ctx_global = self._host.context.get_stats()
        parts.append(
            f"Context: {ctx_global['active_conversations']} conversations,"
            f" {ctx_global['total_messages']} messages"
        )

        # LLM executor utilization (running/queued/max).
        ex = self._host._llm_executor
        parts.append(f"executor: {ex.running()}/{ex.queued()}/{ex.max_concurrency}")

        irc.reply(" | ".join(parts), private=True)

    def _here(self, irc: callbacks.Irc, msg: IrcMsg) -> None:
        """Show channel and personal usage stats in-channel."""
        channel = msg.channel
        identity = self._host._resolve_caller(irc, msg).identity
        since = _start_of_month()

        ctx_cfg = self._host.turn_log.context_config(channel)
        ctx_stats = self._host.context.get_user_stats(identity.key, channel, config=ctx_cfg)
        if ctx_stats["message_count"] == 0:
            ctx_part = "Context: empty"
        else:
            minutes = ctx_stats["seconds_until_expiry"] // 60
            ctx_part = f"Context: {ctx_stats['message_count']}/{ctx_stats['max_messages']} msgs"
            ctx_part += f", expires in {minutes}m" if minutes > 0 else ", expiring soon"

        chan_part = self._channel_text(channel, since)
        nick_part = self._nick_text("You", identity.key, channel, since)
        irc.reply(f"{chan_part} | {nick_part} | {ctx_part}", prefixNick=False)

    def _nick(self, irc: callbacks.Irc, msg: IrcMsg, nick: str) -> None:
        """Show usage stats for a specific nick.

        Resolves the target nick to a NickServ account before querying the
        database, so ``@usage OldNick`` finds stats logged under the account.
        The display still uses the nick the caller typed.
        """
        channel = msg.channel
        scope = f" in {channel}" if channel else ""
        key = self._host._resolve_nick_to_identity(irc, nick)
        text = self._nick_text(f"{nick}{scope} this month", key, channel, _start_of_month())
        irc.reply(text, prefixNick=False)

    def _channel(self, irc: callbacks.Irc, msg: IrcMsg, channel: str) -> None:
        """Show usage stats for a specific channel."""
        irc.reply(self._channel_text(channel, _start_of_month()), prefixNick=False)

    def _channel_text(self, channel: str, since: float) -> str:
        return _usage_text(
            f"{channel} this month",
            self._host.db.get_usage_summary_for_channel(channel, since=since),
            self._host.db.get_channel_rank(channel, since=since),
            "channels",
        )

    def _nick_text(self, label: str, key: str, channel: str | None, since: float) -> str:
        return _usage_text(
            label,
            self._host.db.get_usage_summary_for_nick(key, since=since, channel=channel),
            self._host.db.get_nick_rank(key, since=since, channel=channel),
            "users",
        )
