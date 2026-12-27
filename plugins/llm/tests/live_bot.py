"""The whole bot, with only its edges faked.

Everything between the socket and the model runs for real: Limnoria's ``Irc``,
its command dispatch, registry, scheduler and channel state, and the plugin
with its threads and its SQLite database. A test types IRC lines at the bot
and reads the lines it sends back. What is faked is the server on the other
end, the model provider, and the clock.

Reach for the ``bot`` fixture first. A test written against it names nothing
inside the plugin, so moving code around can't break it, and a fake can't
disagree with Limnoria about what a connection looks like::

    def test_answers_when_addressed(bot):
        bot.model.will_say("Paris.")
        assert bot.hears("alice", "vibebot: capital of France?") == ["Paris."]
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import supybot.conf as conf
import supybot.httpserver as httpserver
import supybot.irclib as irclib
import supybot.ircmsgs as ircmsgs
import supybot.plugin as supybot_plugin
import supybot.schedule as schedule
import supybot.world as world
from llm import plugin as llm_plugin
from llm import provider

from . import clock

NICK = "vibebot"
CHANNEL = "#chan"
NETWORK = "testnet"
BUSY_SECONDS = 10.0
SupyThread = world.SupyThread  # conftest swaps in an inline one for the mock-based tests
ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class FakeModel:
    """The model provider. Replies in the order given and records what it was sent."""

    def __init__(self) -> None:
        self._replies: deque[provider.Reply | Exception] = deque()
        self.requests: list[dict[str, Any]] = []
        self.surprises: list[Any] = []  # requests nothing was scripted for

    @property
    def asked(self) -> str | None:
        """What the last request put to the model, or None if there was none."""
        return self.requests[-1]["messages"][-1]["content"] if self.requests else None

    def will_say(self, *texts: str) -> None:
        self._replies.extend(provider.Reply(text=text) for text in texts)

    def will_call(self, tool: str, **arguments: Any) -> None:
        call = provider.ToolCall(id="call_0", name=tool, arguments=json.dumps(arguments))
        self._replies.append(provider.Reply(tool_calls=(call,), finish_reason="tool_calls"))

    def will_fail(self, error: Exception) -> None:
        self._replies.append(error)

    def chat(self, model: str, messages: list[dict[str, Any]], **options: Any) -> provider.Reply:
        if options.get("json_reply"):  # memory extraction, after a reply
            return provider.Reply(text='{"add": [], "reinforce": []}')
        self.requests.append({"model": model, "messages": list(messages), **options})
        if not self._replies:
            self.surprises.append(messages[-1])
            raise provider.ProviderError("nothing scripted")
        reply = self._replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def search(self, model: str, prompt: str, **options: Any) -> provider.Reply:
        return provider.Reply(text="Nothing found.")

    def draw(self, model: str, prompt: str, **options: Any) -> provider.Picture:
        return provider.Picture(data=ONE_PIXEL_PNG, cost=0.02)


class Crashes(logging.Handler):
    """Collects the exceptions Limnoria logs and carries on from."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.exc_info and str(record.msg).startswith("Uncaught exception"):
            self.seen.append(f"{record.getMessage()} {record.exc_info[1]!r}")


class LiveBot:
    """The bot and the small IRC server it talks to.

    The server hears only what a real one would: nothing sent before the
    bot has registered, and no message to a channel the bot is not in.
    """

    def __init__(self) -> None:
        self.model = FakeModel()
        self.others = {CHANNEL: ["alice", "bob"]}  # who else is in each channel
        self._heard: list[ircmsgs.IrcMsg] = []
        self._joined: set[str] = set()
        self._online = False

    # -- the bot's process and its connection ---------------------------------

    def start(self) -> None:
        """Start the process: load the plugins, as Limnoria does before connecting."""
        self.irc = irclib.Irc(NETWORK)
        for name in ("Misc", "Owner", "Config"):
            supybot_plugin.loadPluginClass(self.irc, supybot_plugin.loadPluginModule(name))
        self.plugin = llm_plugin.LLM(self.irc)
        self.irc.addCallback(self.plugin)

    def stop(self) -> None:
        self.disconnect()
        self.irc._reallyDie()

    def connect(self, *channels: str) -> None:
        """Register with the server and join ``channels``."""
        self._online = True
        self.receive(f":irc.test 001 {NICK} :Welcome")
        self.receive(f":irc.test 005 {NICK} CHANTYPES=# PREFIX=(ov)@+ CASEMAPPING=rfc1459 :are")
        self.receive(f":irc.test 376 {NICK} :End of MOTD")
        for channel in channels:
            self.join(channel)

    def disconnect(self) -> None:
        """Lose the connection. Limnoria empties its queues and channel state."""
        self._online = False
        self._joined.clear()
        self.irc.reset()

    def join(self, channel: str) -> None:
        self._joined.add(channel)
        extended = "extended-join" in self.irc.state.capabilities_ack
        self.receive(f":{NICK}!bot@bot.example JOIN {channel}{' * :bot' if extended else ''}")
        self._send_names(channel)

    def receive(self, line: str) -> None:
        """Hand the bot one raw line from the server."""
        self.irc.feedMsg(ircmsgs.IrcMsg(line))

    # -- the test's side ------------------------------------------------------

    def hears(
        self,
        nick: str,
        text: str,
        *,
        to: str = CHANNEL,
        account: str | None = None,
        host: str = "home.example",
        tags: dict[str, str] | None = None,
    ) -> list[str]:
        """``nick`` says ``text``; what the bot says because of it."""
        self.sent()  # whatever came before is not an answer to this
        tags = {**({"account": account} if account else {}), **(tags or {})}
        prefix = f"@{';'.join(f'{k}={v}' for k, v in tags.items())} " if tags else ""
        self.receive(f"{prefix}:{nick}!{nick}@{host} PRIVMSG {to} :{text}")
        return self.says()

    def later(self, seconds: float) -> list[str]:
        """Let ``seconds`` pass; what the bot says because of it."""
        self.sent()
        clock.skip(seconds)
        schedule.schedule.run()
        return self.says()

    def says(self) -> list[str]:
        """The text of every message the bot has sent since the last look."""
        return [msg.args[1] for msg in self.sent() if msg.command in ("PRIVMSG", "NOTICE")]

    def sent(self) -> list[ircmsgs.IrcMsg]:
        """Every line the server heard since the last look, once the bot is idle."""
        self._run_until_idle()
        heard, self._heard = self._heard, []
        return heard

    # -- machinery ------------------------------------------------------------

    def _run_until_idle(self) -> None:
        deadline = time.monotonic() + BUSY_SECONDS
        while time.monotonic() < deadline:
            busy = self._is_busy()
            self._serve()
            if not busy:
                return
            time.sleep(0.002)
        raise AssertionError(f"the bot is still busy after {BUSY_SECONDS} seconds")

    def _is_busy(self) -> bool:
        executor = self.plugin._llm_executor
        return bool(
            executor.running()
            or executor.queued()
            or any(isinstance(t, SupyThread) for t in threading.enumerate())
        )

    def _serve(self) -> None:
        """Be the server for every line the bot has ready to send."""
        while self._online and (msg := self.irc.takeMsg()):
            target = msg.args[0] if msg.args else ""
            if msg.command == "PING":
                self.receive(f":irc.test PONG irc.test :{target}")
            elif msg.command == "NAMES":
                self._send_names(target)
            elif target.startswith("#") and target not in self._joined:
                continue
            self._heard.append(msg)

    def _send_names(self, channel: str) -> None:
        """NAMES as nefarious2 sends it under ``userhost-in-names``."""
        nicks = " ".join(f"{n}!{n}@home.example" for n in self.others.get(channel, []))
        self.receive(f":irc.test 353 {NICK} = {channel} :@{NICK}!bot@bot.example {nicks}")
        self.receive(f":irc.test 366 {NICK} {channel} :End of /NAMES list.")


@contextmanager
def setting(name: str, value: Any, channel: str | None = None) -> Generator[None]:
    """Set ``supybot.<name>``, globally or for one channel, and put it back."""
    group = conf.supybot
    for part in name.split("."):
        group = group.get(part)
    if channel is not None:
        parent, group = group, group.get(channel)
    original = group()
    group.setValue(value)
    try:
        yield
    finally:
        if channel is None:
            group.setValue(original)
        else:
            parent.unregister(channel)


@contextmanager
def running_bot(data: Path) -> Generator[LiveBot]:
    """A started, unconnected bot that keeps its files in ``data``.

    Afterwards, fails the test over anything it should have expected: a
    request to the model with no scripted reply, or an exception that
    Limnoria caught and logged.
    """
    crashes = Crashes()
    logging.getLogger("supybot").addHandler(crashes)
    conf.registerNetwork(NETWORK)
    bot = LiveBot()
    with (
        setting("directories.data", str(data)),
        # Set too: once read, it is an absolute path into the previous test's.
        setting("directories.data.web", str(data / "web")),
        setting("nick", NICK),
        setting("protocols.irc.throttleTime", 0.0),
        setting("reply.whenAddressedBy.chars", "@"),
        setting("reply.whenNotCommand", False),
        setting("plugins.LLM.statusPageUrls", ""),
        patch.object(provider, "chat", bot.model.chat),
        patch.object(world, "SupyThread", SupyThread),
        patch.object(httpserver, "startServer"),
        patch.object(provider, "search", bot.model.search),
        patch.object(provider, "draw", bot.model.draw),
    ):
        bot.start()
        try:
            yield bot
            assert not bot.model.surprises, "requests that nothing was scripted for"
            assert not crashes.seen
        finally:
            bot.stop()
            schedule.schedule.reset()
            clock.reset()
            logging.getLogger("supybot").removeHandler(crashes)
