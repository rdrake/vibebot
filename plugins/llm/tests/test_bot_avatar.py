"""The bot's own avatar: set_bot_avatar and @botavatar (IRCv3 draft/metadata-2).

Contract: the bot sets ``METADATA * SET avatar :<url>`` and clears with
``METADATA * SET avatar``; the server answers 761 RPL_KEYVALUE, 766
RPL_KEYNOTSET or ``FAIL METADATA <code> ... :<text>``. Only a bot owner may
change it, and only to an https URL.
"""

from __future__ import annotations

import json

import pytest
from llm import plugin as plugin_module
from supybot import ircmsgs

from .conftest import make_registry_side_effect

URL = "https://example.net/vibebot.png"


def numeric(command: str, *args: str) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(command=command, args=("testbot", *args), prefix="irc.example.net")


def fail(*args: str) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(command="FAIL", args=args, prefix="irc.example.net")


@pytest.fixture
def env(plugin_env, mocker):
    plugin, irc, msg = plugin_env
    irc.network = "afternet"
    irc.state.capabilities_ack = {"draft/metadata-2"}
    plugin.registryValue.side_effect = make_registry_side_effect({})
    mocker.patch.object(plugin, "_IRC_QUERY_TIMEOUT", 0.2)
    return plugin, irc, msg


@pytest.fixture
def owner(mocker):
    mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)


def sent(irc) -> list[tuple[str, ...]]:
    return [
        tuple(c.args[0].args)
        for c in irc.queueMsg.call_args_list
        if c.args[0].command == "METADATA"
    ]


def serve(plugin, irc, answer) -> None:
    """Answer each METADATA line the bot sends with ``answer(args)``."""

    def on_send(m) -> None:
        if m.command == "METADATA":
            reply = answer(m.args)
            if reply is not None:
                handler = getattr(plugin, f"do{reply.command.capitalize()}")
                handler(irc, reply)

    irc.queueMsg.side_effect = on_send


def behave_like_nefarious(args: tuple[str, ...]) -> ircmsgs.IrcMsg:
    """What m_metadata.c answers a SET or GET of the bot's own key."""
    _, sub, key, *value = args
    if sub == "SET" and value:
        return numeric("761", "testbot", key, "*", value[0])
    return numeric("766", "testbot", key, "key not set")


def call_tool(plugin, irc, msg, **arguments) -> dict:
    _, handlers = plugin._build_bot_avatar_tool(irc, msg)
    return json.loads(handlers["set_bot_avatar"](arguments).content)


class TestSetBotAvatarTool:
    def test_owner_sets_the_avatar_with_one_metadata_set(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert payload == {"status": "ok", "message": f"avatar set to {URL}"}
        assert sent(irc) == [("*", "SET", "avatar", URL)]

    def test_clear_sends_set_with_no_value(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)

        payload = call_tool(plugin, irc, msg, action="clear")

        assert payload == {"status": "ok", "message": "avatar cleared"}
        assert sent(irc) == [("*", "SET", "avatar")]

    def test_a_non_owner_is_refused_and_nothing_is_sent(self, env) -> None:
        """The plugin_env default grants llm.* but not owner."""
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert payload == {"error": "only a bot owner can change my avatar"}
        assert sent(irc) == []

    @pytest.mark.parametrize(
        "url",
        [
            "http://example.net/a.png",
            "javascript:alert(1)",
            "data:image/png;base64,AAAA",
            "https:///nohost.png",
            "https://example.net/a b.png",
            "https://example.net/\x01.png",
            "https://example.net/" + "a" * 400,
        ],
    )
    def test_anything_but_a_clean_https_url_is_never_sent(self, env, owner, url) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)

        payload = call_tool(plugin, irc, msg, action="set", url=url)

        assert "error" in payload
        assert sent(irc) == []

    def test_longest_allowed_url_is_sent(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)
        url = "https://e.net/" + "a" * (plugin_module._BOT_AVATAR_URL_MAX - len("https://e.net/"))

        assert call_tool(plugin, irc, msg, action="set", url=url)["status"] == "ok"
        assert sent(irc) == [("*", "SET", "avatar", url)]

    def test_set_without_url_and_unknown_action_are_errors(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)

        assert call_tool(plugin, irc, msg, action="set") == {"error": "action='set' needs a url"}
        assert call_tool(plugin, irc, msg, action="delete") == {
            "error": "action must be set or clear"
        }
        assert sent(irc) == []

    def test_server_fail_reaches_the_model(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(
            plugin,
            irc,
            lambda _args: fail("METADATA", "VALUE_INVALID", "value is too long"),
        )

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert payload == {"error": "the avatar was not changed: VALUE_INVALID: value is too long"}

    def test_without_the_cap_nothing_is_sent(self, env, owner) -> None:
        """Nefarious answers 421 to METADATA from a client without the cap."""
        plugin, irc, msg = env
        irc.state.capabilities_ack = set()

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert "draft/metadata-2" in payload["error"]
        assert sent(irc) == []

    def test_silence_is_an_error_not_a_success(self, env, owner) -> None:
        plugin, irc, msg = env

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert payload == {"error": "the avatar was not changed: the server did not answer"}

    def test_a_766_after_set_is_not_reported_as_set(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, lambda args: numeric("766", "testbot", "avatar", "key not set"))

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert payload == {"error": "the server did not store the avatar"}

    def test_a_761_after_clear_is_not_reported_as_cleared(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, lambda args: numeric("761", "testbot", "avatar", "*", URL))

        assert call_tool(plugin, irc, msg, action="clear") == {
            "error": "the server still reports an avatar"
        }

    def test_another_users_avatar_reply_does_not_answer_the_wait(self, env, owner) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, lambda args: numeric("761", "someone", "avatar", "*", URL))

        payload = call_tool(plugin, irc, msg, action="set", url=URL)

        assert payload == {"error": "the avatar was not changed: the server did not answer"}


class TestBotAvatarCommand:
    """@botavatar runs the same SET; with no argument it GETs."""

    def test_owner_sets_and_is_told(self, env, owner, mocker) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)
        reply = mocker.patch.object(plugin.delivery, "reply")

        plugin.botavatar(irc, msg, [URL])

        assert sent(irc) == [("*", "SET", "avatar", URL)]
        reply.assert_called_once_with(irc, f"Avatar set to {URL}.")

    def test_clear(self, env, owner, mocker) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)
        reply = mocker.patch.object(plugin.delivery, "reply")

        plugin.botavatar(irc, msg, ["clear"])

        assert sent(irc) == [("*", "SET", "avatar")]
        reply.assert_called_once_with(irc, "Avatar cleared.")

    def test_no_argument_reads_the_current_avatar(self, env, owner, mocker) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, lambda args: numeric("761", "testbot", "avatar", "*", URL))
        reply = mocker.patch.object(plugin.delivery, "reply")

        plugin.botavatar(irc, msg, [])

        assert sent(irc) == [("*", "GET", "avatar")]
        reply.assert_called_once_with(irc, f"My avatar is {URL}")

    def test_no_argument_with_none_set(self, env, owner, mocker) -> None:
        plugin, irc, msg = env
        serve(plugin, irc, behave_like_nefarious)
        reply = mocker.patch.object(plugin.delivery, "reply")

        plugin.botavatar(irc, msg, [])

        reply.assert_called_once_with(irc, "I have no avatar set.")

    def test_bad_url_is_an_error(self, env, owner, mocker) -> None:
        plugin, irc, msg = env
        error = mocker.patch.object(plugin.delivery, "error")

        plugin.botavatar(irc, msg, ["http://example.net/a.png"])

        assert sent(irc) == []
        error.assert_called_once_with(irc, "The avatar must be an https:// url.")

    def test_a_non_owner_cannot_run_it(self, env) -> None:
        plugin, irc, msg = env

        plugin.botavatar(irc, msg, [URL])

        assert sent(irc) == []
        irc.errorNoCapability.assert_called_once()
