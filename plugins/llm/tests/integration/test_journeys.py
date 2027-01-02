"""What people on IRC see the bot do, start to finish. See ``bot``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import supybot.ircdb as ircdb
from llm import provider, startup

from .bot import CHANNEL, NICK, LiveBot, setting

MINUTE = 60
HOUR = 60 * MINUTE
DAY = 24 * HOUR


def set_reminder(bot: LiveBot, *, seconds: int, message: str, **fields: object) -> None:
    """``alice`` asks for a reminder and the model reads the request as given."""
    bot.model.will_say(
        json.dumps({"action": "schedule", "seconds": seconds, "message": message, **fields})
    )
    assert bot.hears("alice", f"@remind {message}", account="alice") == ["⏰"]


class TestConversation:
    def test_it_answers_when_addressed_by_name(self, bot: LiveBot) -> None:
        bot.model.will_say("Paris.")
        assert bot.hears("alice", f"{NICK}: capital of France?") == ["Paris."]

    def test_it_stays_out_of_talk_that_is_not_addressed_to_it(self, bot: LiveBot) -> None:
        assert bot.hears("alice", "bob: lunch?") == []
        assert bot.model.requests == []

    @pytest.mark.parametrize("greeting", ["hi", "Good morning!", "happy new year"])
    def test_a_greeting_may_be_answered_in_kind(self, bot: LiveBot, greeting: str) -> None:
        """The guard against a model parroting the question took "hi" for one,
        paid for a second call and ended in an error."""
        bot.model.will_say(greeting)
        assert bot.hears("alice", f"{NICK}: {greeting}") == [greeting]

    def test_a_question_parroted_back_is_asked_again(self, bot: LiveBot) -> None:
        bot.model.will_say("Capital of France?", "Paris.")
        assert bot.hears("alice", f"{NICK}: capital of France?") == ["Paris."]

    def test_a_private_question_is_answered_in_private(self, bot: LiveBot) -> None:
        bot.model.will_say("Paris.")
        bot.person("alice").send(f"PRIVMSG {NICK} :capital of France?")
        assert [(line.to, line.text) for line in bot.lines()] == [("alice", "Paris.")]

    def test_a_follow_up_is_asked_with_what_was_said_before(self, bot: LiveBot) -> None:
        bot.model.will_say("Paris.", "About two million.")
        bot.hears("alice", f"{NICK}: capital of France?")
        bot.hears("alice", f"{NICK}: how many people live there?")
        said = [m["content"] for m in bot.model.requests[-1]["messages"]]
        assert any("capital of France?" in str(line) for line in said)
        assert any("Paris." in str(line) for line in said)

    def test_a_channel_can_set_its_own_conversation_timeout(self, bot: LiveBot) -> None:
        """The sweep over all channels used the global timeout, so a longer
        one in a single channel was ignored."""
        bot.join("#other")
        bot.model.will_say("Paris.", "Hi.", "Two million.")
        with setting("plugins.LLM.contextTimeoutMinutes", 60, CHANNEL):
            bot.hears("alice", f"{NICK}: capital of France?")
            bot.later(30 * MINUTE)
            bot.hears("bob", f"{NICK}: hello", to="#other")
            bot.hears("alice", f"{NICK}: how many people live there?")
        assert "capital of France?" in str(bot.model.requests[-1]["messages"])

    def test_a_conversation_is_forgotten_after_the_timeout(self, bot: LiveBot) -> None:
        bot.model.will_say("Paris.", "Where?")
        bot.hears("alice", f"{NICK}: capital of France?")
        bot.later(HOUR)
        bot.hears("alice", f"{NICK}: how many people live there?")
        assert "capital of France?" not in str(bot.model.requests[-1]["messages"])

    def test_a_long_answer_is_a_teaser_and_a_link_to_the_whole(
        self, bot: LiveBot, tmp_path: Path
    ) -> None:
        answer = "\n".join(f"{n}. fact number {n}" for n in range(1, 9))
        bot.model.will_say(answer, "Eight facts.")
        [line] = bot.hears("alice", f"{NICK}: tell me about Paris")
        teaser, link = line.split(" - Full answer: ")
        assert teaser == "Eight facts."
        [page] = tmp_path.rglob(link.rsplit("/", 1)[1])
        assert "fact number 8" in page.read_text()

    def test_a_provider_failure_is_reported_and_the_next_question_works(self, bot: LiveBot) -> None:
        bot.model.will_fail(provider.BadRequestError("no"))
        assert len(bot.hears("alice", f"{NICK}: capital of France?")) == 1
        bot.model.will_say("Rome.")
        assert bot.hears("alice", f"{NICK}: capital of Italy?") == ["Rome."]


class TestReminders:
    def test_a_reminder_is_said_once_at_its_time(self, bot: LiveBot) -> None:
        set_reminder(bot, seconds=HOUR, message="check the build")
        assert bot.later(HOUR - MINUTE) == []
        [said] = bot.later(2 * MINUTE)
        assert "alice" in said and "check the build" in said
        assert bot.later(HOUR) == []

    def test_a_reminder_due_while_offline_is_said_after_the_reconnect(self, bot: LiveBot) -> None:
        set_reminder(bot, seconds=HOUR, message="check the build")
        bot.cut_off()
        bot.later(2 * HOUR)
        bot.reconnect()
        assert bot.later(MINUTE) == []  # registered, but not back in the channel
        bot.join(CHANNEL)
        [said] = bot.later(MINUTE)
        assert "check the build" in said

    def test_a_reminder_survives_a_restart(self, bot: LiveBot) -> None:
        set_reminder(bot, seconds=HOUR, message="check the build")
        bot.stop()
        bot.later(2 * HOUR)
        bot.start(CHANNEL)
        [said] = bot.later(MINUTE)
        assert "check the build" in said

    def test_a_deleted_reminder_is_never_said(self, bot: LiveBot) -> None:
        set_reminder(bot, seconds=HOUR, message="check the build")
        [listed] = bot.hears("alice", "@remind list", account="alice")
        assert "check the build" in listed
        bot.hears("alice", "@remind clear", account="alice")
        assert bot.later(2 * HOUR) == []

    def test_a_reminder_to_do_something_asks_the_model_and_says_the_answer(
        self, bot: LiveBot
    ) -> None:
        set_reminder(
            bot, seconds=HOUR, message="check the build", action_prompt="check if it is green"
        )
        bot.model.will_say("It is green.")
        [said] = bot.later(HOUR + MINUTE)
        assert "It is green." in said


class TestTwoNetworks:
    """Both networks have a #chan and an alice, and neither is the other's."""

    def test_a_reminder_is_said_on_the_network_it_was_set_on(
        self, bot: LiveBot, elsewhere: LiveBot
    ) -> None:
        set_reminder(elsewhere, seconds=HOUR, message="check the build")
        [said] = elsewhere.later(HOUR + MINUTE)
        assert "check the build" in said
        assert bot.says() == []

    def test_a_private_reminder_does_not_reach_a_namesake(
        self, bot: LiveBot, elsewhere: LiveBot
    ) -> None:
        elsewhere.model.will_say(
            json.dumps({"action": "schedule", "seconds": HOUR, "message": "see the doctor"})
        )
        elsewhere.hears("alice", "@remind see the doctor", to=NICK)
        [said] = elsewhere.later(HOUR + MINUTE)
        assert "see the doctor" in said
        assert bot.says() == []

    def test_a_reminder_waits_for_its_own_network(self, bot: LiveBot, elsewhere: LiveBot) -> None:
        set_reminder(elsewhere, seconds=HOUR, message="check the build")
        elsewhere.cut_off()
        assert bot.later(2 * HOUR) == []
        elsewhere.reconnect(CHANNEL)
        [said] = elsewhere.later(MINUTE)
        assert "check the build" in said

    def test_a_scheduled_task_waits_for_its_own_network(
        self, bot: LiveBot, elsewhere: LiveBot
    ) -> None:
        """Leaving a network for good used to move its tasks to another one."""
        schedule_task(elsewhere)
        elsewhere.stop()
        assert bot.later(2 * HOUR) == []
        elsewhere.start_beside(bot, CHANNEL)
        bot.model.will_say("Nothing much happened.")
        [said] = elsewhere.later(MINUTE)
        assert "Nothing much happened." in said

    def test_cancelling_takes_the_clock_back_where_it_was_put(
        self, bot: LiveBot, elsewhere: LiveBot
    ) -> None:
        set_reminder(elsewhere, seconds=HOUR, message="check the build")
        bot.sent()
        elsewhere.sent()
        elsewhere.hears("alice", "@remind clear", account="alice")
        assert "+draft/unreact" in str(elsewhere.sent())
        assert bot.sent() == []


def schedule_task(bot: LiveBot, to: str = CHANNEL) -> None:
    """``alice`` asks for the news in an hour and the model schedules it."""
    bot.model.will_call("schedule_llm_task", when_natural="in an hour", prompt="check the news")
    bot.model.will_say(
        json.dumps({"action": "schedule", "seconds": HOUR, "message": "check the news"}),
        "I will look in an hour.",
    )
    bot.hears("alice", f"{NICK}: check the news in an hour", to=to, account="alice")


class TestScheduledTasks:
    """Work the model takes on for later: asked in chat, done in the channel."""

    @pytest.fixture(autouse=True)
    def _a_task_in_an_hour(self, bot: LiveBot) -> None:
        schedule_task(bot)

    def test_the_result_is_said_when_it_is_due(self, bot: LiveBot) -> None:
        assert bot.later(HOUR - MINUTE) == []
        bot.model.will_say("Nothing much happened.")
        [said] = bot.later(2 * MINUTE)
        assert "Nothing much happened." in said
        assert "check the news" in bot.model.asked

    def test_nothing_is_asked_until_the_result_can_be_said(self, bot: LiveBot) -> None:
        bot.cut_off()
        bot.later(2 * HOUR)
        bot.model.will_say("Nothing much happened.")
        bot.reconnect(CHANNEL)
        [said] = bot.later(MINUTE)
        assert "Nothing much happened." in said


def test_history_is_read_but_not_answered_again(bot: LiveBot) -> None:
    bot.hears("bob", "@help tz\nplease")
    bot.model.will_call("irc_lookup", kind="history")
    bot.model.will_say("Bob asked for help.")
    with setting("plugins.LLM.privacyOptInOnly", False, CHANNEL):
        assert bot.hears("alice", f"{NICK}: what did I miss?") == ["Bob asked for help."]
    replay = str(bot.model.requests[-1]["messages"])
    assert "? <bob>" not in replay  # every line has its time
    assert "<bob> @help tz" in replay
    assert f"<alice> {NICK}: what did I miss?" in replay  # said after a batch within the batch


@pytest.mark.parametrize("answer", ["Paris.", "Paris.\nLyon.\nNice."])
def test_the_last_answer_can_be_taken_back(bot: LiveBot, answer: str) -> None:
    bot.model.will_say(answer)
    bot.person("alice").say(CHANNEL, f"{NICK}: a city?")
    [said] = bot.lines()
    bot.model.will_call("delete_last_reply")
    assert bot.hears("alice", f"{NICK}: take that back") == []
    assert bot.person("bob").deleted == [said.msgid]


@pytest.mark.parametrize("line", ["I like Rome", "I like Rome\nand Milan"])
def test_it_can_react_to_what_someone_said(bot: LiveBot, line: str) -> None:
    bot.person("bob").say(CHANNEL, line)
    [liked] = bot.heard_by("alice")
    bot.model.will_call("react", emoji="👍", nick="bob")
    assert bot.hears("alice", f"{NICK}: give bob a thumbs up") == ["👍"]
    [reaction] = [m for m in bot.sent() if "+draft/react" in m.server_tags]
    assert reaction.server_tags["+draft/reply"] == liked.msgid


def test_a_sign_on_watch_outlives_the_connection(bot: LiveBot) -> None:
    bot.model.will_call("notify_when_online", nick="carol")
    bot.model.will_say("Will do.")
    assert bot.hears("alice", f"{NICK}: tell me when carol is on") == ["Will do."]
    bot.cut_off()
    bot.reconnect(CHANNEL)
    bot.person("carol")
    [said] = bot.says()
    assert "alice" in said and "carol" in said


def test_names_lists_bare_nicks(bot: LiveBot) -> None:
    bot.enters("carol", "#other")
    bot.enters("dave", "#other")
    [said] = bot.hears("alice", "@names #other")
    assert "carol" in said and "dave" in said
    assert bot.host_of("carol") not in said


def test_a_picture_is_billed_to_whoever_asked_for_it(
    bot: LiveBot,
) -> None:
    bot.model.will_call("generate_image", prompt="a cat")
    bot.model.will_say("Here you go.")
    link = " ".join(bot.hears("al", "@draw a cat", account="alice"))
    assert "http" in link
    [usage] = bot.hears("al", "@usage", account="alice")
    assert "$0.02" in usage.partition("You:")[2]
    [usage] = bot.hears("bob", "@usage")
    assert "$0.02" not in usage.partition("You:")[2]


class TestPrivateReminders:
    """One set by private message was sent at its time whether or not anyone
    was there to get it, and then forgotten."""

    def remind(self, bot: LiveBot, account: str | None = "alice", **fields: object) -> None:
        """``alice`` asks in private to be reminded in an hour."""
        request = {"action": "schedule", "seconds": HOUR, "message": "check the build"}
        bot.model.will_say(json.dumps(request | fields))
        assert bot.hears("alice", "@remind check the build", to=NICK, account=account) == ["⏰"]

    def told(self, bot: LiveBot, after: int = 6 * MINUTE) -> list[str]:
        """Who is reminded ``after`` that long, or once the server has said who is on."""
        lines = bot.lines_later(after) + bot.lines_later(1)
        assert all("check the build" in line.text for line in lines)
        return [line.to for line in lines]

    def test_it_waits_until_they_are_back(self, bot: LiveBot) -> None:
        self.remind(bot)
        bot.leaves("alice")
        assert self.told(bot, after=2 * HOUR) == []
        assert self.told(bot, after=3 * DAY) == []
        bot.person("alice", "alice")
        assert self.told(bot) == ["alice"]
        assert self.told(bot, after=HOUR) == []

    def test_it_is_dropped_after_a_week(self, bot: LiveBot) -> None:
        self.remind(bot)
        bot.leaves("alice")
        assert self.told(bot, after=8 * DAY) == []
        bot.person("alice", "alice")
        assert self.told(bot) == []

    def test_it_reaches_someone_who_is_in_no_channel_with_the_bot(self, bot: LiveBot) -> None:
        self.remind(bot)
        bot.person("alice", "alice").send("MODE alice +i")  # hidden from a WHO of others
        bot.leaves("alice", CHANNEL)
        assert self.told(bot, after=2 * HOUR) == ["alice"]

    def test_it_waits_for_someone_in_no_channel_to_be_back(self, bot: LiveBot) -> None:
        self.remind(bot)
        bot.leaves("alice")
        assert self.told(bot, after=2 * HOUR) == []
        bot.person("alice", "alice")
        bot.leaves("alice", CHANNEL)
        assert self.told(bot) == ["alice"]

    def test_it_follows_their_account_to_another_nick(self, bot: LiveBot) -> None:
        self.remind(bot)
        bot.changes_nick("alice", "ally")
        [line] = bot.lines_later(2 * HOUR)
        assert line.to == "ally"
        assert line.text.startswith("ally")

    def test_it_is_not_told_to_someone_else_who_took_the_nick(self, bot: LiveBot) -> None:
        self.remind(bot)
        bot.leaves("alice")
        bot.person("alice")
        assert self.told(bot, after=2 * HOUR) == []
        bot.leaves("alice", CHANNEL)
        assert self.told(bot) == []
        bot.leaves("alice")
        bot.person("alice", "alice")
        assert self.told(bot) == ["alice"]

    def test_without_an_account_it_waits_for_the_nick(self, bot: LiveBot) -> None:
        self.remind(bot, account=None)
        bot.leaves("alice")
        assert self.told(bot, after=2 * HOUR) == []
        bot.person("alice")
        assert self.told(bot) == ["alice"]

    def test_the_model_is_not_asked_until_they_are_there(self, bot: LiveBot) -> None:
        self.remind(bot, action_prompt="check if it is green")
        bot.leaves("alice")
        asked = len(bot.model.requests)
        assert self.told(bot, after=2 * HOUR) == []
        assert len(bot.model.requests) == asked
        bot.person("alice", "alice")
        bot.model.will_say("check the build: green")
        assert self.told(bot) == ["alice"]

    def test_a_scheduled_task_waits_and_follows_them_too(self, bot: LiveBot) -> None:
        bot.person("alice", "alice")
        schedule_task(bot, to=NICK)
        bot.leaves("alice")
        assert self.told(bot, after=2 * HOUR) == []
        bot.person("alice", "alice")
        bot.changes_nick("alice", "ally")
        bot.model.will_say("check the build")
        assert self.told(bot) == ["ally"]


def test_the_owner_hears_what_a_deploy_changed_in_one_message(
    bot: LiveBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = ircdb.users.newUser()
    owner.name = "alice"
    owner.addCapability("owner")
    old, new = startup.Commit("a" * 40, "feat: old"), startup.Commit("b" * 40, "feat: new")
    try:
        for commits in ([old], [new, old]):
            monkeypatch.setattr(startup, "recent_commits", lambda commits=commits: commits)
            bot.stop()
            bot.start(CHANNEL)
            [said] = bot.later(3)
    finally:
        ircdb.users.delUser(owner.id)
    started, updated, change = said.splitlines()
    assert started.startswith("VibeBot started")
    assert updated.startswith("Updated from aaaaaaa to bbbbbbb")
    assert change == "- feat: new"
