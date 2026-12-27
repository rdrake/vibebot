"""Turns "tomorrow at 9 remind me to call Bob" into a time and a task.

The model reads the words. The arithmetic, and the check that a repeat is not
too frequent, are done here.
"""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime, tzinfo
from typing import TYPE_CHECKING, Any, NamedTuple

from supybot.i18n import PluginInternationalization

from . import agenda
from .json_reply import extract_json_object
from .usertz import SOURCE_CTCP, SOURCE_SET, UTC_DEFAULT, UserTz

if TYPE_CHECKING:
    import logging

    from .service import LLMService

_ = PluginInternationalization("LLM")

_MAX_REQUEST_CHARS = 500

_PROMPT = """You parse reminder requests. Return JSON only, no markdown fences.

Current time: {current_time}

Response format (choose one):
{{"action": "schedule", "fire_at": "<YYYY-MM-DDTHH:MM or null>", "seconds": <int or null>, "message": "<string>", "confirmation": "<string>", "note": "<string or null>", "action_prompt": "<string>", "recurrence_seconds": <int or null>, "recurrence_rrule": "<RRULE string or null>", "watch_mode": <bool>}}
or
{{"action": "clarify", "confirmation": "<question to ask user>"}}

Rules:
- "fire_at" = the local date and time the reminder fires, "YYYY-MM-DDTHH:MM" with no offset, in the user's local time above. Use it for every absolute or calendar time ("at 3pm", "tomorrow morning", "on March 3", "next year"); set "seconds" to null. Do NOT count the seconds yourself: the bot works them out from "fire_at".
- "seconds" = seconds from now until reminder fires (must be positive). Use it only for relative times ("in 30 minutes", "in 2 hours"); set "fire_at" to null.
- For relative times ("in 30 minutes"), set note to null — timezone is irrelevant
- Absolute and calendar times ("at 3pm", "tomorrow morning", "tonight") without a timezone are in the user's local time above; {zone_rule}. "Morning" means 09:00, "afternoon" 15:00, "evening" 19:00, "tonight" 21:00.
- RRULE BYHOUR/BYMINUTE are the user's local wall-clock time, not UTC.
- "Next year" with no date means one year from now: the same date and time next year (the same "fire_at" with the year plus one).
- If request is too vague (missing time or message), use "clarify"
- "confirmation" is shown to the user immediately at scheduling time. It MUST only state that the reminder was set and when. Do NOT speculate about what the bot can or cannot do at fire time, do NOT mention tool limits, do NOT add disclaimers like "though I can only ..." — capability decisions happen at fire time, not now.
- Keep confirmation concise (under 100 chars)
- Extract just the reminder message, not the time part
- For relative times ("in 30 minutes"), calculate seconds directly
- For absolute times ("at 3pm"), give "fire_at", not "seconds"
- Set "action_prompt" to a non-empty bare instruction whenever the message contains an imperative verb the BOT can execute. The bot can: search the web, fetch URLs, draw images, write/run code, summarize text, look up status, check builds/CVEs/feeds, generate content, query its own memory, send messages. If any of those verbs (draw, search, fetch, look up, check, summarize, generate, write, post, query, find, list, compute, ...) appears as the main verb of the user's request, that is an action — not an echo.
- Set "action_prompt" to "" (empty) only when the user is clearly asking THEMSELVES to do something later (passive "remind me to X" where X is a human action like "call Bob", "go to the store", "take a break") OR the message is a pure label/note with no verb at all.
- "action_prompt" is fed directly to the same engine that handles `@ask`. Write it as a self-contained instruction the user could literally type AFTER `@ask` and get the result they want — no `@ask` prefix, no time qualifier ("in 2 hours"), no "remind me", just the bare task. Preserve the user's wording where possible.
- "message" should still be a short human-readable description shown in `@remind list` (e.g., "check Debian CVE-2026-31431 status", "draw copy fail").
- Recurrence is now structured. For recurring requests, set "fire_at" (or "seconds", for a cadence starting from now) to the NEXT occurrence (the first fire time), then choose ONE of the following to populate:
  - For numeric cadences ("every 5 minutes", "every hour", "daily" interpreted as 86400 seconds), populate "recurrence_seconds" with the integer cadence in seconds; leave "recurrence_rrule" as null.
  - For calendar cadences ("every Monday at 9am", "first of the month", "every weekday at 5pm", "daily at 8am"), populate "recurrence_rrule" with a valid RFC 5545 RRULE string; leave "recurrence_seconds" as null. Do NOT include DTSTART in the rrule string — only the RRULE body (e.g. "FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=0").
  - For one-shot reminders, BOTH must be null.
  - The two recurrence fields are MUTUALLY EXCLUSIVE — exactly zero or one is non-null.
- Watch mode: if the user phrases the task as a *check-until*-style watch ("let me know when X is available", "tell me if Y appears", "alert me when Z happens", "watch for W"), set "watch_mode" to true. Otherwise set to false. Default false. The fire-time engine uses watch_mode to suppress noisy "still no news" replies; only positive results reach the user.
- DO NOT embed recurrence or watch hints into "action_prompt". "action_prompt" is now ONLY the bare action — no "(recurring: ...)" parenthetical, no "(watch — ...)" parenthetical.

Examples (imperative → action_prompt):
- "in 30m check if the build is green" → action_prompt: "check if the build is green", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "in 2h post a status update in #ops" → action_prompt: "post a status update in #ops", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "in 1m draw copy fail" → action_prompt: "draw copy fail", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "in 5m search for recent rust async news" → action_prompt: "search for recent rust async news", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "in 10m summarize the top 3 hn headlines about postgres" → action_prompt: "summarize the top 3 hn headlines about postgres", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "in 2h check status of CVE-2026-31431 in Debian" → action_prompt: "check status of CVE-2026-31431 in Debian", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "tomorrow at 9am fetch https://example.com/build and tell me if it's green" → action_prompt: "fetch https://example.com/build and tell me if it's green", recurrence_seconds: null, recurrence_rrule: null, watch_mode: false
- "every hour check the build" → action_prompt: "check the build", recurrence_seconds: 3600, recurrence_rrule: null, watch_mode: false
- "every Monday at 9am post the weekly summary" → action_prompt: "post the weekly summary", recurrence_seconds: null, recurrence_rrule: "FREQ=WEEKLY;BYDAY=MO;BYHOUR=9;BYMINUTE=0", watch_mode: false
- "daily at 8am search for new rust async news" → action_prompt: "search for new rust async news", recurrence_seconds: null, recurrence_rrule: "FREQ=DAILY;BYHOUR=8;BYMINUTE=0", watch_mode: false
- "every 5m let me know when Ubuntu 24.04 patches CVE-2026-31431" → action_prompt: "check Ubuntu 24.04 patch status for CVE-2026-31431", recurrence_seconds: 300, recurrence_rrule: null, watch_mode: true

Examples (echo → action_prompt: ""):
- "in 5m remind me to check the build" → action_prompt: "" (passive — user said "remind me to")
- "tomorrow at 3pm call Bob" → action_prompt: "" (the bot can't make phone calls)
- "in 1h take a break" → action_prompt: "" (action is for the user)
- "in 30m standup meeting" → action_prompt: "" (label, no verb directed at the bot)"""


class ReminderParseResult(NamedTuple):
    """Result of parsing a natural language reminder request."""

    action: str  # "schedule" or "clarify"
    seconds: int | None = None  # seconds until reminder fires
    message: str | None = None  # reminder message
    confirmation: str = ""  # message to show user
    note: str | None = None  # optional note (e.g., timezone assumption)
    action_prompt: str = ""  # optional @ask instruction for bot-perform-task intents
    recurrence_seconds: int | None = (
        None  # numeric cadence in seconds, mutually exclusive with rrule
    )
    recurrence_rrule: str | None = (
        None  # RFC 5545 RRULE body (no DTSTART), mutually exclusive with seconds
    )
    watch_mode: bool = False  # if true, fire-time engine suppresses negative-result replies


def parse_reminder(
    service: LLMService, text: str, channel: str | None = None, *, user_tz: UserTz = UTC_DEFAULT
) -> ReminderParseResult:
    """Read a reminder request. Never raises: a failure is a question back to the user."""
    if not text or not text.strip():
        return _ask(_("Please tell me what to remind you about and when."))
    if len(text) > _MAX_REQUEST_CHARS:
        return _ask(_("Reminder request is too long (max 500 characters)."))
    model = service.plugin.registryValue("assistantModel", service._channel_target(channel))
    if key_error := service._missing_key_error(model):
        return _ask(_("Error: %s") % key_error)
    try:
        reply = service._timed_completion(
            "reminder_parse",
            model=model,
            messages=[
                {"role": "system", "content": _prompt_for(user_tz)},
                {"role": "user", "content": text},
            ],
            channel=channel,
            timeout=service.plugin.registryValue("timeout"),
        )
        data = extract_json_object(reply.text)
        if data is None:
            service.log.warning("reminder_parse: no JSON object in the reply")
            return _ask(_("Sorry, I couldn't understand that. Try: 'in 30m check the build'"))
        if data.get("action") != "schedule":
            return _ask(data.get("confirmation") or _("When should I remind you, and about what?"))
        return _schedule(data, text, user_tz, service.log)
    except Exception as e:
        service.log.exception("Reminder parse failed: %s", service._sanitize(str(e)))
        return _ask(_("Sorry, couldn't parse that reminder. Try: 'in 30m check the build'"))


def _ask(question: str) -> ReminderParseResult:
    return ReminderParseResult(action="clarify", confirmation=question)


def _prompt_for(user_tz: UserTz) -> str:
    """The prompt with the user's wall clock, so "tomorrow morning" is their morning."""
    now = datetime.now(UTC)
    local = now.astimezone(user_tz.tz)
    if user_tz.source == SOURCE_SET:
        zone_rule = "the user set this zone themselves; set note to null"
    elif user_tz.source == SOURCE_CTCP:
        zone_rule = (
            "this offset was read from the user's IRC client clock; set note to "
            '"Using your client\'s clock (<offset>); set a zone with @tz <Area/City>"'
        )
    else:
        zone_rule = (
            "the user's zone is unknown so UTC is assumed; set note to "
            '"Assuming UTC; set your zone with @tz <Area/City>"'
        )
    current_time = (
        f"{local.strftime('%A %Y-%m-%d %H:%M:%S')} {user_tz.label(now)} "
        f"(user's local time; {now.strftime('%H:%M')} UTC)"
    )
    return _PROMPT.format(current_time=current_time, zone_rule=zone_rule)


def _schedule(
    data: dict[str, Any], text: str, user_tz: UserTz, log: logging.Logger
) -> ReminderParseResult:
    """The model's answer, with every field it may have got wrong checked."""
    # The model names the wall-clock time and the subtraction is ours, so a
    # year out lands on the right day across a 29 February or a DST change.
    seconds = seconds_until_local(data.get("fire_at"), user_tz.tz, time.time())
    if seconds is None:
        seconds = data.get("seconds")
    if not isinstance(seconds, int) or seconds <= 0:
        return _ask(_("I couldn't determine when to remind you. Please try again."))

    every = data.get("recurrence_seconds")
    if not isinstance(every, int) or every <= 0:
        every = None
    rrule = data.get("recurrence_rrule")
    if not isinstance(rrule, str) or not rrule.strip():
        rrule = None
    if every is not None and rrule is not None:
        log.warning("parser returned both recurrence kinds; preferring rrule")
        every = None
    try:
        too_short = agenda.cadence_too_short(every, rrule)
    except ValueError as exc:
        # Better a reminder that fires once than none at all.
        log.warning("parser returned invalid rrule %r: %s", rrule, exc)
        rrule, too_short = None, False
    # Every fire of a repeating task bills a model turn, and this is the only
    # way a cadence reaches storage, so the floor is checked here.
    if too_short:
        return _ask(_("The minimum repeat interval is one minute."))

    # The prompt forbids these notes in the task, and models add them anyway.
    action_prompt = re.sub(
        r"\s*\((?:recurring:|watch)[^)]*\)",
        "",
        data.get("action_prompt") or "",
        flags=re.IGNORECASE,
    ).strip()
    return ReminderParseResult(
        action="schedule",
        seconds=seconds,
        message=data.get("message") or text,
        confirmation=data.get("confirmation") or f"Reminder set for {seconds}s from now.",
        note=data.get("note"),
        action_prompt=action_prompt,
        recurrence_seconds=every,
        recurrence_rrule=rrule,
        watch_mode=bool(data.get("watch_mode", False)),
    )


def seconds_until_local(fire_at: object, tz: tzinfo, now: float) -> int | None:
    """Whole seconds from ``now`` until ``fire_at``, a local ISO date-time in ``tz``.

    ``fire_at`` comes from the reminder parser: "2027-11-26T09:00", read as
    wall-clock time in ``tz``. One that carries its own offset keeps it.
    Returns None when it is not a date-time; a past one gives a negative
    count, which the caller rejects.
    """
    if not isinstance(fire_at, str):
        return None
    try:
        when = datetime.fromisoformat(fire_at.strip())
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=tz)
    return round(when.timestamp() - now)
