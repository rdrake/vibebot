"""@inspect: the owner asks the bot why it said something.

Contract (docs/guide/user/ai-commands.md, "inspect"): the answer comes from a
record of what the reply's model was really sent and what the bot did with it.
Only an owner may ask. In a channel, facts stored about anyone but the asker
are withheld, another channel can't be asked about, and nobody's private
messages are reachable. No key is ever in the record. The exchange is billed
but stays out of the conversation.

Everything runs for real but the provider and the IRC connection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from llm import config, provider
from llm.identity import Caller, Identity
from llm.persistence import LLMDatabase
from llm.service import LLMService
from llm.tracing import request_id
from llm.turn import REFUSAL_FALLBACK_MODEL
from llm.turn_trace import (
    PLACES_CAP,
    TURNS_PER_PLACE,
    TracedMessage,
    TurnTrace,
    TurnTraces,
    as_text,
)

from .conftest import (
    make_caller,
    make_completion_response,
    make_registry_side_effect,
    make_tool_call,
)

HAIKU = "anthropic/claude-haiku-5-5"
EXPLANATION = "Blame assistantSystemPrompt, not me."


class Bot:
    """A plugin with a scripted model. Requests to the model land in ``calls``."""

    def __init__(self, plugin: Any, irc: Any, msg: Any) -> None:
        self.plugin, self.irc, self.msg = plugin, irc, msg
        self.replies: list[Any] = []
        self.calls: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.lines: list[str] = []

    def chat(self, **kwargs: Any) -> provider.Reply:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, provider.Reply) else make_completion_response(reply)

    def speak_as(self, nick: str, *, account: str | None = None, channel: str | None) -> None:
        make_caller(self.irc, self.msg, nick, account=account, channel=channel)

    def ask(self, text: str, *replies: Any) -> None:
        self.replies = list(replies)
        self.plugin.ask(self.irc, self.msg, [text])
        assert self.replies == []

    def inspect(self, text: str = "", reply: Any = EXPLANATION) -> str:
        """Run @inspect; return the message its model was sent, or ""."""
        self.calls.clear()
        self.replies = [reply]
        self.plugin.inspect(self.irc, self.msg, [text] if text else [])
        return self.calls[0]["messages"][-1]["content"] if self.calls else ""

    def usage(self) -> list[tuple]:
        return (
            self.plugin.db._connect()
            .execute("SELECT command, status, model, prompt_tokens, cost, nick FROM usage")
            .fetchall()
        )


@pytest.fixture
def bot(plugin_env, mocker, tmp_path, monkeypatch):
    plugin, irc, msg = plugin_env
    irc.network = "afternet"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-0123456789")
    plugin.registryValue.side_effect = make_registry_side_effect({"assistantModel": HAIKU})
    plugin.db = LLMDatabase(str(tmp_path / "inspect.db"))
    plugin.llm_service = LLMService(plugin)
    mocker.patch.object(plugin._memories, "learn")
    mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
    bot = Bot(plugin, irc, msg)
    mocker.patch("llm.service.provider.chat", side_effect=bot.chat)
    mocker.patch.object(
        plugin.delivery, "error", side_effect=lambda _irc, text, **_kw: bot.errors.append(text)
    )

    def long_reply(_irc: Any, _msg: Any, text: str, **_kw: Any) -> bool:
        bot.lines.append(text)
        return True

    mocker.patch.object(plugin.delivery, "long_reply", side_effect=long_reply)
    try:
        yield bot
    finally:
        plugin.llm_service.typing.stop()


class TestTheRecord:
    def test_it_holds_what_the_reply_was_made_from(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.plugin.db.save_instruction("rich", "answer like a pirate")
        bot.plugin.registryValue.side_effect = make_registry_side_effect(
            {"assistantModel": HAIKU, "assistantSystemPrompt": "Be grumpy about football."}
        )
        bot.ask("is the match on", "Arr, it be rained off.")

        record = bot.inspect("why the pirate voice?")

        assert "Be grumpy about football." in record
        assert "answer like a pirate" in record
        assert "Asked: is the match on" in record
        assert "final text: Arr, it be rained off." in record
        assert f"Model: {HAIKU}" in record
        assert "search_web: " in record
        assert "\ncontextTimeoutMinutes = " in record
        assert "\naskRateLimitCount = 15\n" in record
        assert record.endswith("The owner asks: why the pirate voice?")
        assert bot.lines[-1] == EXPLANATION

    def test_it_shows_a_tool_call_and_its_result(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask(
            "keep in mind I like tea",
            make_completion_response(
                "", tool_calls=[make_tool_call("save_memory", {"fact": "likes tea"})]
            ),
            "Noted.",
        )
        record = bot.inspect()
        assert '[calls save_memory with {"fact": "likes tea"}]' in record
        assert "[result of save_memory] {" in record

    def test_it_says_a_draft_was_rejected_and_shows_it(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("finish the story", "Finish the story.", "The end.")

        record = bot.inspect()

        assert "[bot code] A draft was rejected" in record
        assert "model echoed the prompt verbatim" in record
        assert "[assistant] Finish the story." in record
        assert "final text: The end." in record

    def test_it_says_when_the_wording_forced_a_search(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("search for the score", "Nil-nil.")
        assert "made the first step call the search_web tool" in bot.inspect()

    def test_a_refusal_shows_both_attempts(self, bot: Bot, monkeypatch) -> None:
        monkeypatch.setenv("XAI_API_KEY", "not-a-real-key-not-a-real-key")
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("tell me a joke", make_completion_response("", finish_reason="refusal"), "Knock.")

        record = bot.inspect()

        assert f"Model: {HAIKU}" in record
        assert f"Model: {REFUSAL_FALLBACK_MODEL}" in record
        assert "The reply is from that second attempt." in record
        assert "final text: Knock." in record

    def test_newest_comes_first_and_a_shared_prompt_is_printed_once(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("first question", "First answer.")
        bot.ask("second question", "Second answer.")

        record = bot.inspect()

        assert record.index("final text: Second answer.") < record.index(
            "final text: First answer."
        )
        assert record.count("OUTPUT FORMAT") == 1
        assert "[system] [word for word as printed under reply 1]" in record

    def test_a_key_in_a_message_never_reaches_the_record(self, bot: Bot, monkeypatch) -> None:
        fake = "not-a-real-key-" * 2
        bot.speak_as("rich", account="rich", channel="#test")
        monkeypatch.setenv("SOME_SERVICE_TOKEN", fake)
        bot.ask(f"is {fake} valid", "No idea.")
        record = bot.inspect(reply=f"It was {fake}.")
        assert fake not in record
        assert "is [REDACTED] valid" in record
        assert bot.lines[-1] == "It was [REDACTED]."

    def test_nothing_on_record_is_said_and_the_setup_still_shown(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        record = bot.inspect("what is your prompt?")
        assert "None on record here." in record
        assert "You are testbot, an IRC assistant." in record

    def test_a_watch_with_nothing_to_report_leaves_no_record(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("hello", "Hi.")
        bot.replies = ["[silent]"]
        bot.plugin.unattended.run(
            irc=bot.irc,
            msg=bot.msg,
            prompt="watch it",
            caller=Caller(Identity("rich", "rich"), "#test"),
            bot_nick="testbot",
            entry_route="scheduled_llm_task",
        )
        record = bot.inspect()
        assert "final text: Hi." in record
        assert "watch it" not in record

    def test_a_channels_own_setting_is_the_one_shown(self, bot: Bot) -> None:
        """Read from Limnoria's real registry, where most settings differ by
        channel and a global one refuses to be asked for by channel."""
        setting = config.LLM.contextTimeoutMinutes
        setting.get("#test").setValue(77)
        try:
            bot.speak_as("rich", account="rich", channel="#test")
            assert "contextTimeoutMinutes = 77" in bot.inspect()
            bot.speak_as("rich", account="rich", channel="#other")
            assert "contextTimeoutMinutes = 5" in bot.inspect()
        finally:
            setting.unregister("#test")

    def test_a_personality_the_reply_never_got_is_ruled_out(self, bot: Bot) -> None:
        """A real question in a story channel swaps the channel's personality
        out. @inspect once blamed that personality for such a reply."""
        settings = {
            "assistantModel": HAIKU,
            "assistantSystemPrompt": "Say as little as possible.",
            "verseEnabled": True,
        }
        bot.plugin.registryValue.side_effect = make_registry_side_effect(settings)
        bot.speak_as("rich", account="rich", channel="#test")

        bot.ask("what is the capital of France?", "Paris.")
        assert "assistantSystemPrompt was NOT sent for this reply" in bot.inspect()

        bot.ask("tell me a joke", "No.")
        latest = bot.inspect().partition("== REPLY 2")[0]
        assert "assistantSystemPrompt, as set now, was sent for this reply" in latest

    def test_a_personality_changed_since_is_ruled_out(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("hello", "Hi.")
        bot.plugin.registryValue.side_effect = make_registry_side_effect(
            {"assistantModel": HAIKU, "assistantSystemPrompt": "Be a pirate."}
        )
        assert "as set now, was NOT sent for this reply" in bot.inspect()

    def test_text_the_bot_dropped_is_not_called_the_reply(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("react to that", "[reacted 👍 to bob's message]")
        record = bot.inspect()
        assert "final text: [reacted 👍" in record
        assert "What went to IRC: nothing" in record

    def test_text_that_was_sent_is(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("hello", "Hi.")
        assert "What went to IRC: Hi." in bot.inspect()


class TestPrivacy:
    @pytest.fixture
    def bob_asked(self, bot: Bot) -> Bot:
        """Bob, whose facts and instruction are stored, got a reply in #test."""
        bot.speak_as("bob", account="bob", channel="#test")
        bot.plugin.db.save_memory("bob", "allergic to walnuts", "#test")
        bot.plugin.db.save_instruction("bob", "call me captain")
        bot.ask("what do you know", "Plenty.")
        bot.speak_as("rich", account="rich", channel="#test")
        return bot

    def test_someone_elses_facts_are_withheld_in_a_channel(self, bob_asked: Bot) -> None:
        record = bob_asked.inspect("why did you tell bob that?")
        assert "final text: Plenty." in record
        assert "walnuts" not in record
        assert "captain" not in record
        assert record.count("withheld in a channel") >= 2

    @pytest.fixture
    def bob_scheduled(self, bot: Bot) -> Bot:
        """Bob's scheduled task tidied Bob's facts, thinking aloud."""
        bot.plugin.db.save_memory("bob", "allergic to walnuts", "#test")
        bot.replies = [
            make_completion_response("", tool_calls=[make_tool_call("list_memories")]),
            make_completion_response(
                "Those walnuts again.",
                tool_calls=[make_tool_call("save_memory", {"fact": "hates walnuts"})],
            ),
            "Tidied.",
        ]
        bot.speak_as("bob", account="bob", channel="#test")
        token = request_id.set("fire")
        bot.plugin.unattended.run(
            irc=bot.irc,
            msg=bot.msg,
            prompt="tidy up",
            caller=Caller(Identity("bob", "bob"), "#test"),
            bot_nick="testbot",
            entry_route="scheduled_llm_task",
        )
        request_id.reset(token)
        return bot

    def test_nor_do_tool_calls_results_or_drafts_give_them_away(self, bob_scheduled: Bot) -> None:
        bob_scheduled.speak_as("rich", account="rich", channel="#test")
        record = bob_scheduled.inspect()
        assert "[result of list_memories] [this person's own data" in record
        assert "[calls save_memory with [withheld" in record
        assert "final text: Tidied." in record
        assert "walnuts" not in record

    def test_the_person_themselves_sees_all_of_it(self, bob_scheduled: Bot) -> None:
        record = bob_scheduled.inspect()
        assert '"allergic to walnuts"' in record
        assert "Those walnuts again." in record
        assert "hates walnuts" in record

    def test_an_avatars_persona_is_withheld(self, bot: Bot, turn) -> None:
        prompt = "You are Archie.\nPersona: secretly a spy\nThe scene is a pub."
        bot.plugin.llm_service.traces.keep(
            "afternet",
            "#test",
            replace(turn(key="bob"), given=(TracedMessage("system", prompt),)),
        )
        bot.speak_as("rich", account="rich", channel="#test")
        record = bot.inspect()
        assert "spy" not in record
        assert "The scene is a pub." in record

    def test_by_pm_the_owner_sees_them(self, bob_asked: Bot) -> None:
        bob_asked.speak_as("rich", account="rich", channel=None)
        record = bob_asked.inspect("#test why did you tell bob that?")
        assert "allergic to walnuts" in record
        assert "call me captain" in record
        assert record.endswith("The owner asks: why did you tell bob that?")

    def test_another_channel_is_refused_in_a_channel(self, bob_asked: Bot) -> None:
        bob_asked.speak_as("rich", account="rich", channel="#other")
        assert bob_asked.inspect("#test why?") == ""
        assert len(bob_asked.errors) == 1
        assert bob_asked.lines == ["Plenty."]

    def test_a_pm_is_not_in_a_channels_record(self, bot: Bot) -> None:
        bot.speak_as("bob", account="bob", channel=None)
        bot.ask("my secret is plum", "Safe with me.")
        bot.speak_as("rich", account="rich", channel="#test")
        assert "plum" not in bot.inspect()

    def test_taking_a_nick_does_not_open_its_private_conversation(self, bot: Bot) -> None:
        bot.speak_as("bob", account="bob", channel=None)
        bot.ask("my secret is plum", "Safe with me.")
        bot.speak_as("bob", account="rich", channel=None)
        assert "plum" not in bot.inspect()

    def test_only_an_owner_may_ask(self, bot: Bot, mocker) -> None:
        mocker.patch("llm.plugin.ircdb.checkCapability", side_effect=lambda _p, cap: cap != "owner")
        bot.speak_as("bob", account="bob", channel="#test")
        assert bot.inspect() == ""
        bot.irc.errorNoCapability.assert_called_once()

    def test_forget_drops_the_channels_record(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("hello", "Hi.")
        bot.plugin.forget(bot.irc, bot.msg, [])
        assert "None on record here." in bot.inspect()

    def test_forget_from_elsewhere_drops_only_your_own(self, bob_asked: Bot) -> None:
        bob_asked.ask("hello", "Hi.")
        bob_asked.speak_as("rich", account="rich", channel=None)
        bob_asked.plugin.forget(bob_asked.irc, bob_asked.msg, ["#test"])
        record = bob_asked.inspect("#test")
        assert "final text: Hi." not in record
        assert "final text: Plenty." in record


class TestTheAnswer:
    def test_it_is_billed_but_not_remembered(self, bot: Bot) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("hello", "Hi.")
        history = bot.plugin.context.get_messages("rich", "#test")

        bot.inspect(reply=make_completion_response(EXPLANATION, prompt_tokens=900, cost=0.02))

        assert bot.usage()[-1] == ("inspect", "success", HAIKU, 900, 0.02, "rich")
        assert bot.plugin.context.get_messages("rich", "#test") == history
        # Nor does the next @inspect take it for a reply to explain.
        assert EXPLANATION not in bot.inspect()

    @pytest.mark.parametrize(
        ("reply", "status"),
        [
            (provider.RequestTimeoutError("slow"), "timeout"),
            ("", "error"),
            (make_completion_response("", finish_reason="refusal"), "error"),
        ],
    )
    def test_a_failure_is_reported_and_booked(self, bot: Bot, reply: Any, status: str) -> None:
        bot.speak_as("rich", account="rich", channel="#test")
        bot.inspect(reply=reply)
        assert bot.lines == []
        assert len(bot.errors) == 1
        assert bot.usage()[-1][:2] == ("inspect", status)

    def test_a_missing_key_is_reported_without_a_call(self, bot: Bot, monkeypatch) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        bot.speak_as("rich", account="rich", channel="#test")
        assert bot.inspect() == ""
        assert "ANTHROPIC_API_KEY" in bot.errors[0]

    def test_a_failed_record_never_costs_the_reply(self, bot: Bot, mocker) -> None:
        mocker.patch("llm.turn.as_text", side_effect=RuntimeError("boom"))
        bot.speak_as("rich", account="rich", channel="#test")
        bot.ask("hello", "Hi.")
        assert bot.lines == ["Hi."]


@pytest.fixture
def turn() -> Callable[..., TurnTrace]:
    def _turn(prompt: str = "hi", key: str = "rich") -> TurnTrace:
        return TurnTrace(
            at=0.0,
            asker=key,
            key=key,
            route="ask",
            profile="chat",
            model=HAIKU,
            prompt=prompt,
            given=(),
            steps=(),
            tools=(),
            notes=(),
            reply="",
            error="",
            cost=0.0,
        )

    return _turn


class TestTheStore:
    def test_a_place_keeps_its_last_few_turns_newest_first(self, turn) -> None:
        traces = TurnTraces()
        for n in range(TURNS_PER_PLACE + 1):
            traces.keep("net", "#a", turn(str(n)))
        kept = [t.prompt for t in traces.recent("net", "#A")]
        assert kept == [str(n) for n in range(TURNS_PER_PLACE, 0, -1)]
        assert traces.recent("other", "#a") == []

    def test_the_quietest_place_goes_first(self, turn) -> None:
        traces = TurnTraces()
        for n in range(PLACES_CAP):
            traces.keep("net", f"#{n}", turn())
        traces.keep("net", "#0", turn())
        traces.keep("net", "#new", turn())
        assert traces.recent("net", "#1") == []
        assert len(traces.recent("net", "#0")) == 2

    def test_a_pictures_bytes_are_not_kept(self) -> None:
        [message] = as_text(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                }
            ]
        )
        assert message.text == "what is this\n[an image]"
