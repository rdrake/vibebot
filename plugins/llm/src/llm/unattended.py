"""Model turns nobody is waiting on: a reminder's action, a scheduled task.

They run on a worker thread with no command in progress, so what the command
path would have done (rate limit, history, memories, usage row) is done here.
The callers keep their own delivery and rescheduling.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

from .identity import Caller, Identity
from .profile import PROFILE_REMIND_ACTION, PROFILES
from .turn import AssistantRequestContext

if TYPE_CHECKING:
    import supybot.callbacks as callbacks
    from supybot.ircmsgs import IrcMsg

    from .context import ConversationContext
    from .persistence import LLMDatabase
    from .reminders import Reminders
    from .service import LLMService
    from .turn import AssistantResult


class TurnHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    context: ConversationContext
    llm_service: LLMService
    reminders: Reminders

    def registryValue(  # noqa: N802
        self, name: str, channel: str | None = None
    ) -> Any: ...
    def _check_rate_limit(self, *args: Any, **kwargs: Any) -> bool: ...
    def _gather_history(self, caller: Caller) -> tuple[Any, Any]: ...
    def _get_user_memories(self, key: str) -> list[Any]: ...
    def _draw_for_assistant(self, irc: Any, msg: Any, prompt: str, **kwargs: Any) -> Any: ...
    def _run_memory_cleanup(self, nick: str, channel: str) -> Any: ...
    def _usage_status(self, result: AssistantResult, *, delivered: bool) -> tuple[str, str]: ...


class UnattendedTurns:
    def __init__(self, host: TurnHost) -> None:
        self._host = host

    def rate_limited(self, *, account: str | None, nick: str, now: float) -> bool:
        """Silent ask rate-limit PEEK for fires that bypass command preflight.

        ``silent=True`` suppresses the user-facing error and the
        ``rate_limited`` usage row — callers deliver their own skip notice.
        ``record=False`` means the fire is skipped when the user has maxed
        their own interactive use but never consumes an interactive slot
        itself. Shared by reminder action fires and scheduled LLM tasks.
        """
        rl_account = account if account else nick
        rl_tier = "registered" if account else "unregistered"
        return self._host._check_rate_limit(
            None,
            "ask",
            rl_account,
            "",
            "",
            "",
            tier=rl_tier,
            silent=True,
            record=False,
            now=now,
        )

    def run(
        self,
        *,
        irc: callbacks.Irc,
        msg: IrcMsg,
        prompt: str,
        caller: Caller,
        bot_nick: str,
        entry_route: str,
        exclude_tools: frozenset[str] = frozenset(),
    ) -> AssistantResult:
        """Fire an LLM action outside the normal command preflight.

        Shared plumbing for reminder action fires (``AgendaRunner``)
        and scheduled LLM tasks (``ScheduledTasks``): both
        dispatch ``assistant_completion`` from a worker thread with no live
        command context, so the synthetic request context, the
        history/memory/instruction gathering, and the standard tool-callback
        wiring live here. Callers keep their own rate-limit/capability
        policy, delivery, usage logging, and reschedule logic.

        The user's @instruct rides as user-role data (assistant_completion
        ``user_instruction``), never inside the system prompt, and the channel
        overlay is always the system prompt.
        """
        request_context = AssistantRequestContext(
            entry_route=entry_route,
            profile=PROFILE_REMIND_ACTION,
            caller=caller,
            is_owner=False,
            # Same per-feature caps as @ask/@draw; owner/admin excluded.
            capabilities=frozenset({"llm.ask", "llm.draw"}),
        )
        channel = caller.reply_target
        history, channel_history = self._host._gather_history(caller)
        personal_key = caller.identity.personal_key
        memories = self._host._get_user_memories(personal_key) if personal_key else []
        user_instruction = self._host.db.get_instruction(personal_key) if personal_key else None
        overlay = PROFILES[PROFILE_REMIND_ACTION].overlay_setting
        system_prompt = self._host.registryValue(overlay, channel) if overlay else ""
        return self._host.llm_service.assistant_completion(
            prompt=prompt,
            **request_context.completion_kwargs(),
            db=self._host.db,
            context=self._host.context,
            bot_nick=bot_nick,
            history=history,
            channel_history=channel_history,
            irc=irc,
            msg=msg,
            memories=memories,
            user_instruction=user_instruction,
            system_prompt=system_prompt,
            search_fn=lambda q: self._host.llm_service.search_completion(q, channel=channel),
            fetch_fn=lambda u: self._host.llm_service.url_completion(u, channel=channel),
            draw_fn=lambda p, _irc=irc, _msg=msg, **kw: self._host._draw_for_assistant(
                _irc, _msg, p, **kw
            ),
            cleanup_fn=lambda n: self._host._run_memory_cleanup(n, channel),
            exclude_tools=exclude_tools,
            **self._host.reminders.tool_callbacks(
                caller=caller,
                irc=irc,
                msg=msg,
                pass_irc_msg_to_callbacks=False,
            ),
        )

    def log_usage(
        self,
        *,
        nick: str,
        account: str | None,
        channel: str,
        command: str,
        prompt: str,
        result: AssistantResult,
        silent: bool,
        log_context: str,
    ) -> None:
        """Best-effort usage logging for fires that bypass command preflight.

        Attributes the fire's LLM cost to the chain owner (account, falling
        back to nick). Never raises — a logging failure must not break
        delivery or rescheduling. An empty reply counts as undelivered, the
        same as on the command path (see ``_usage_status``).
        """
        if silent:
            status, error_detail = "silent", (result.error or "")[:200]
        else:
            delivered = bool((result.content or "").strip())
            status, error_detail = self._host._usage_status(result, delivered=delivered)
        try:
            self._host.db.log_usage(
                Identity(nick, account).key,
                channel,
                command,
                result.model,
                result.prompt_tokens,
                result.completion_tokens,
                result.cost,
                prompt=prompt,
                status=status,
                error_detail=error_detail,
            )
        except Exception:
            self._host.log.exception("%s usage log failed: %s", command, log_context)
