"""Which lines the bot answers, and what it takes the question to be."""

from __future__ import annotations

from collections.abc import Generator

import pytest
import supybot.conf as conf

from .live_bot import CHANNEL, NICK, LiveBot, setting


def action(text: str) -> str:
    return f"\x01ACTION {text}\x01"


@pytest.mark.parametrize(
    ("line", "asked"),
    [
        ("vibebot: draw a cat", "draw a cat"),
        ("vibebot, draw a cat", "draw a cat"),
        ("draw a cat, vibebot", "draw a cat"),
        ("can you, vibebot, tell me the weather", "can you, tell me the weather"),
        ("can you vibebot tell me", "can you tell me"),
        ("ok so vibebot: what now", "ok so what now"),
        ("why is that, vibebot?  what's up", "why is that, what's up"),
        ("can you, VibeBot, help", "can you, help"),
        ("ask @vibebot about it", "ask about it"),
        # Third-person talk is not told apart from a request.
        ("I asked vibebot about it", "I asked about it"),
        (action("prods vibebot"), "* alice prods"),
        (action("asks vibebot for a beer"), "* alice asks for a beer"),
        (action("@search things, vibebot"), "* alice @search things"),
    ],
)
def test_a_line_naming_the_bot_is_a_question_without_the_name(
    bot: LiveBot, line: str, asked: str
) -> None:
    bot.model.will_say("Sure.")
    assert bot.hears("alice", line) == ["Sure."]
    assert bot.model.asked == asked


@pytest.mark.parametrize(
    ("line", "asked"),
    [
        ("before\x1bafter", "beforeafter"),
        ("col1\tcol2", "col1\tcol2"),
        ("run [echo hello]", "run [echo hello]"),
        # Limnoria nests commands in brackets, so an unmatched one is a syntax error.
        ("explain array[0", "explain array［0"),
        ("\x1b[6n cursor position check", "［6n cursor position check"),
        (action("prods \x1b[6nvibebot"), "* alice prods ［6nvibebot"),
    ],
)
def test_control_codes_and_stray_brackets_do_not_break_a_question(
    bot: LiveBot, line: str, asked: str
) -> None:
    bot.model.will_say("Sure.")
    assert bot.hears("alice", line, to=NICK) == ["Sure."]
    assert bot.model.asked == asked


def test_a_topic_is_kept_exactly_as_sent(bot: LiveBot) -> None:
    bot.receive(f":alice!alice@home.example TOPIC {CHANNEL} :[unbalanced \x02topic")
    assert bot.irc.state.channels[CHANNEL].topic == "[unbalanced \x02topic"


@pytest.mark.parametrize(
    "line",
    [
        "hello world",
        "vibebotsomething",
        "hey myvibebotfriend do stuff",
        "is vibebot's answer right",
        "mail me@vibebot about it",
        ", vibebot, hello",
        action("waves at vibebotsomething today"),
        "\x01VERSION\x01",
    ],
)
def test_other_talk_is_not_answered(bot: LiveBot, line: str) -> None:
    assert bot.hears("alice", line) == []
    assert bot.model.asked is None


def test_a_command_naming_the_bot_stays_a_command(bot: LiveBot) -> None:
    bot.hears("alice", "@names vibebot")
    assert bot.model.asked is None


def test_a_private_line_needs_no_name(bot: LiveBot) -> None:
    bot.model.will_say("Done.")
    bot.hears("alice", "remove the memories about RMS", to=NICK)
    assert bot.model.asked == "remove the memories about RMS"


def test_a_command_the_bot_does_not_know_is_a_question(bot: LiveBot) -> None:
    bot.model.will_say("Hi.")
    assert bot.hears("alice", "@hello there") == ["Hi."]
    assert bot.model.asked == "hello there"


def test_an_alias_counts_as_the_name(bot: LiveBot) -> None:
    bot.model.will_say("La la.")
    with setting("reply.whenAddressedBy.nicks", ["helper"]):
        assert bot.hears("alice", "can you, helper, sing") == ["La la."]
    assert bot.model.asked == "can you, sing"


def test_a_channel_can_switch_mid_sentence_names_off_for_plain_lines(bot: LiveBot) -> None:
    with setting("plugins.LLM.nickInMiddle", False, CHANNEL):
        assert bot.hears("alice", "can you, vibebot, help") == []
        bot.model.will_say("Cheers.")
        assert bot.hears("alice", action("asks vibebot for a beer")) == ["Cheers."]


def test_overheard_talk_is_background_where_the_channel_allows_it(bot: LiveBot) -> None:
    with setting("plugins.LLM.privacyOptInOnly", False, CHANNEL):
        bot.hears("bob", "the build is red")
        bot.hears("bob", action("sighs"))
        bot.model.will_say("Bob says it is red.")
        bot.hears("alice", "vibebot: how is the build?")
    prompt = str(bot.model.requests[-1]["messages"])
    assert "the build is red" in prompt
    assert "* bob sighs" in prompt


def test_overheard_talk_never_reaches_the_model_by_default(bot: LiveBot) -> None:
    bot.hears("bob", "the build is red")
    bot.model.will_say("No idea.")
    bot.hears("alice", "vibebot: how is the build?")
    assert "the build is red" not in str(bot.model.requests[-1]["messages"])


class TestReplies:
    """A client's reply tag on one of the bot's lines addresses the bot."""

    @pytest.fixture(autouse=True)
    def _a_line_of_each(self, bot: LiveBot) -> None:
        # echo-message shows the bot the msgids of its own lines.
        bot.receive(f"@msgid=ours :{NICK}!bot@bot.example PRIVMSG {CHANNEL} :Paris.")
        bot.receive(f"@msgid=bobs :bob!bob@home.example PRIVMSG {CHANNEL} :I like Rome")

    @pytest.mark.parametrize("tag", ["+draft/reply", "+reply"])
    def test_a_reply_to_the_bot_needs_no_name(self, bot: LiveBot, tag: str) -> None:
        bot.model.will_say("Yes.")
        assert bot.hears("alice", "are you sure?", tags={tag: "ours"}) == ["Yes."]

    def test_a_reply_to_a_batched_answer_needs_no_name(self, bot: LiveBot) -> None:
        bot.receive(f"@msgid=long :{NICK}!bot@bot.example BATCH +r1 draft/multiline {CHANNEL}")
        bot.model.will_say("Yes.")
        assert bot.hears("alice", "are you sure?", tags={"+reply": "long"}) == ["Yes."]

    def test_a_reply_to_someone_else_is_not_for_the_bot(self, bot: LiveBot) -> None:
        assert bot.hears("alice", "are you sure?", tags={"+draft/reply": "bobs"}) == []

    def test_a_reply_from_another_bot_is_ignored(self, bot: LiveBot) -> None:
        """Ender answers every link with a reply; the two bots then talked for ever."""
        with setting("plugins.LLM.botLoopHostSuffixes", ["Bot.AfterNET.Org"]):
            said = bot.hears(
                "Ender",
                "Title: Example Domain",
                host="ender.Bot.AfterNET.Org",
                tags={"+draft/reply": "ours"},
            )
        assert said == []

    def test_only_the_latest_lines_are_remembered(
        self, bot: LiveBot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("llm.line_ids.OWN_LINES_CAP", 1)
        bot.receive(f"@msgid=new :{NICK}!bot@bot.example PRIVMSG {CHANNEL} :Rome.")
        assert bot.hears("alice", "are you sure?", tags={"+reply": "ours"}) == []
        bot.model.will_say("Yes.")
        assert bot.hears("alice", "are you sure?", tags={"+reply": "new"}) == ["Yes."]


class TestNeverAnswered:
    @pytest.mark.parametrize("line", ["\x01VERSION\x01", "@"])
    def test_a_private_line_that_asks_nothing(self, bot: LiveBot, line: str) -> None:
        bot.hears("alice", line, to=NICK)
        assert bot.model.asked is None

    def test_a_line_replayed_by_a_bouncer(self, bot: LiveBot) -> None:
        old = {"time": "2020-01-01T00:00:00.000Z"}
        assert bot.hears("alice", "vibebot: hi", tags=old) == []
        assert bot.hears("alice", "@ask hi", tags=old) == []
        assert bot.hears("alice", "@hello there", tags=old) == []

    def test_a_line_from_a_server(self, bot: LiveBot) -> None:
        """Services speak without a user@host, which crashed identity lookup."""
        bot.receive(f":services.test PRIVMSG {NICK} :some text")
        assert bot.says() == []

    def test_the_bots_own_private_line(self, bot: LiveBot) -> None:
        """The startup notice sent to its own nick came back and was answered."""
        assert bot.hears(NICK, "VibeBot started | 1 channel", to=NICK) == []

    @pytest.mark.parametrize("line", ["vibebot: hi", "@hello there"])
    def test_anyone_without_the_ask_capability(self, bot: LiveBot, line: str) -> None:
        with setting("capabilities", {*conf.supybot.capabilities(), "-llm.ask"}):
            assert bot.hears("alice", line) == []

    @pytest.mark.parametrize("command", ["ask", "draw"])
    def test_a_command_without_its_capability(self, bot: LiveBot, command: str) -> None:
        with setting("capabilities", {*conf.supybot.capabilities(), f"-llm.{command}"}):
            [refusal] = bot.hears("alice", f"@{command} a cat", account="alice")
        assert f"llm.{command}" in refusal


def test_past_the_rate_limit_the_model_is_not_asked(bot: LiveBot) -> None:
    with setting("plugins.LLM.askUnregRateLimitCount", 1):
        bot.model.will_say("Hi.")
        assert bot.hears("alice", "vibebot: hi") == ["Hi."]
        for line in ("vibebot: hi again", "@hello again"):
            [refusal] = bot.hears("alice", line)
            assert "Rate limit" in refusal
    assert len(bot.model.requests) == 1


class TestStory:
    """A channel with a verse: talk about it is told in character."""

    STORYTELLER = "xai/storyteller"

    @pytest.fixture(autouse=True)
    def _alice_and_bob_have_avatars(self, bot: LiveBot) -> Generator[None]:
        with (
            setting("plugins.LLM.verseEnabled", True, CHANNEL),
            setting("plugins.LLM.verseModel", self.STORYTELLER, CHANNEL),
        ):
            for who in ("alice", "bob"):
                assert bot.hears(who, "@verseopt in", account=who)
            yield

    def is_told_as_a_story(self, bot: LiveBot, line: str, reply: str = "Once upon a time.") -> bool:
        bot.model.will_say(reply)
        assert bot.hears("alice", f"vibebot: {line}", account="alice")
        return bot.model.requests[-1]["model"] == self.STORYTELLER

    def test_plain_talk_is_ordinary_chat(self, bot: LiveBot) -> None:
        assert not self.is_told_as_a_story(bot, "hello there")

    def test_plain_talk_is_in_character_while_roleplay_is_on(self, bot: LiveBot) -> None:
        bot.hears("alice", "@rp on", account="alice")
        assert self.is_told_as_a_story(bot, "hello there")
        bot.hears("alice", "@rp off", account="alice")
        assert not self.is_told_as_a_story(bot, "nice weather", "It is.")

    def test_naming_a_character_tells_a_story(self, bot: LiveBot) -> None:
        assert self.is_told_as_a_story(bot, "what has bob been up to")

    def test_an_out_of_character_line_never_does(self, bot: LiveBot) -> None:
        assert not self.is_told_as_a_story(bot, "((what has bob been up to))")


class TestOutOfCharacter:
    """((text)) and // step out of the story in a channel that has one."""

    @pytest.mark.parametrize("line", ["((which model?))", "// which model?"])
    def test_the_marker_is_removed_in_a_story_channel(self, bot: LiveBot, line: str) -> None:
        bot.model.will_say("Haiku.")
        with setting("plugins.LLM.verseEnabled", True, CHANNEL):
            bot.hears("alice", f"vibebot: {line}")
        assert bot.model.asked == "which model?"

    def test_parentheses_are_ordinary_text_elsewhere(self, bot: LiveBot) -> None:
        bot.model.will_say("An array access.")
        bot.hears("alice", "vibebot: ((array[0]))")
        assert bot.model.asked == "((array[0]))"


class TestJoining:
    """Limnoria asks a channel for its ban list and WHO on every join, which
    is slow on a busy network; the bot asks only for what it uses."""

    def test_joining_never_asks_for_the_ban_list(self, bot: LiveBot) -> None:
        bot.join("#other")
        modes = [m.args for m in bot.sent() if m.command == "MODE"]
        assert modes == [("#other",)]

    def test_someone_elses_join_asks_for_nothing(self, bot: LiveBot) -> None:
        bot.receive(f":carol!carol@home.example JOIN {CHANNEL}")
        assert bot.sent() == []

    @pytest.mark.parametrize(
        ("caps", "asks"), [({"account-tag", "extended-join"}, False), ({"extended-join"}, True)]
    )
    def test_who_is_asked_only_when_accounts_are_not_announced(
        self, bot: LiveBot, caps: set[str], asks: bool
    ) -> None:
        bot.irc.state.capabilities_ack.update(caps)
        bot.join("#other")
        assert ("WHO" in [m.command for m in bot.sent()]) is asks
