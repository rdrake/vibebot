"""The whole bot on a real IRC server, with only the model and the clock faked.

The plugin runs in Limnoria with its real registry, scheduler, threads and
SQLite database, and talks over a socket to an IRC server (see ``ergo``).
Alice, Bob and whoever else a test names are clients on the same server.

Reach for the ``bot`` fixture first. A test written against it names nothing
inside the plugin, so moving code around can't break it::

    def test_answers_when_addressed(bot):
        bot.model.will_say("Paris.")
        assert bot.hears("alice", "vibebot: capital of France?") == ["Paris."]
"""

from __future__ import annotations

import base64
import json
import logging
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import supybot.conf as conf
import supybot.drivers as drivers
import supybot.httpserver as httpserver
import supybot.irclib as irclib
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.plugin as supybot_plugin
import supybot.schedule as schedule
import supybot.world as world
from llm import plugin as llm_plugin
from llm import provider

from .. import clock
from . import ergo, nefarious
from .person import Line, Person

NICK = "vibebot"
CHANNEL = "#chan"
NETWORK = "testnet"
SECOND_NETWORK = "othernet"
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
        self.failed = False  # by a scripted failure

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
        self.failed = True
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


class Errors(logging.Handler):
    """Collects what is logged as an error, such as an exception Limnoria survives."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.seen: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.seen.append(f"{record.getMessage()} {record.exc_info or ''}")


class LiveBot:
    """The bot on one network, and the people it shares a server with."""

    def __init__(self, port: int, network: str = NETWORK) -> None:
        self.model = FakeModel()
        self._port = port
        self._network = network
        self._people: dict[str, Person] = {}
        self._sent: list[ircmsgs.IrcMsg] = []  # by the bot, onto its socket
        self._syncs = 0

    # -- the bot's process and its connection ---------------------------------

    def start(self, *channels: str) -> None:
        """Start the process: load the plugins, connect, and join ``channels``."""
        self.irc = irclib.Irc(self._network)
        for name in ("Misc", "Owner", "Config"):
            supybot_plugin.loadPluginClass(self.irc, supybot_plugin.loadPluginModule(name))
        self.plugin = llm_plugin.LLM(self.irc)
        self.irc.addCallback(self.plugin)
        self._connect(*channels)

    def start_beside(self, first: LiveBot, *channels: str) -> None:
        """Connect the running bot ``first`` to this network too."""
        self.model, self.plugin = first.model, first.plugin
        self.irc = irclib.Irc(self._network)  # Limnoria shares the plugins between them
        self._connect(*channels)

    def _connect(self, *channels: str) -> None:
        conf.supybot.networks.get(self._network).channels.setValue(set(channels))
        self._record_what_it_sends()
        self.driver = drivers.newDriver(self.irc)
        self.wait_until_online()

    def stop(self) -> None:
        self.irc._reallyDie()
        self.driver.die()
        self.driver._reallyDie()
        self.driver.connected = False

    def join(self, channel: str) -> None:
        self.irc.queueMsg(ircmsgs.join(channel))
        self._settle()

    def cut_off(self) -> None:
        """Break the connection, and let every attempt to reconnect fail."""
        self._reach(port=1)
        self.driver.conn.shutdown(socket.SHUT_RDWR)
        self._pump_until(lambda: not self.driver.connected)

    def reconnect(self, *channels: str) -> None:
        """Let an attempt to reconnect succeed, and join ``channels``."""
        conf.supybot.networks.get(self._network).channels.setValue(set(channels))
        self._reach(self._port)
        self.driver.reconnect()
        self.wait_until_online()

    def _reach(self, port: int) -> None:
        servers = conf.supybot.networks.get(self._network).servers
        servers.set(f"127.0.0.1:{port}")

    def wait_until_online(self) -> None:
        self._pump_until(lambda: self.irc.afterConnect)
        self._settle()

    def receive(self, line: str) -> None:
        """Hand the bot one raw line, for what no client can make Ergo send."""
        self.irc.feedMsg(ircmsgs.IrcMsg(line))

    # -- the other people -----------------------------------------------------

    def person(self, nick: str, account: str | None = None) -> Person:
        """``nick``, logged in to ``account``, on the server and in #chan."""
        known = self._people.get(nick)
        if known and known.account == account:
            return known
        if known:
            known.quit()
        if account and account != nick:
            self.person(account, account)  # an account is registered under its own nick
        self._people[nick] = Person(self._port, nick, account)
        self.enters(nick, CHANNEL)
        return self._people[nick]

    def leaves(self, nick: str, channel: str | None = None) -> None:
        """``nick`` leaves ``channel``, or the server."""
        if channel:
            self._people[nick].send(f"PART {channel}")
        else:
            self._people.pop(nick).quit()
        self._settle()

    def changes_nick(self, nick: str, new: str) -> None:
        person = self._people[new] = self._people.pop(nick)
        person.send(f"NICK {new}")
        person.nick = new
        self._settle()

    def host_of(self, nick: str) -> str:
        """The host the bot sees ``nick`` on."""
        self.person(nick)
        return ircutils.hostFromHostmask(self.irc.state.nickToHostmask(nick))

    def enters(self, nick: str, channel: str) -> None:
        person = self._people.get(nick) or self.person(nick)
        person.send(f"JOIN {channel}")
        self._settle()

    def hears(
        self,
        nick: str,
        text: str,
        *,
        to: str = CHANNEL,
        account: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> list[str]:
        """``nick`` says ``text``; what the bot says because of it."""
        person = self.person(nick, account)
        self.says()  # whatever came before is not an answer to this
        person.say(to, text, tags or {})
        return self.says()

    def later(self, seconds: float) -> list[str]:
        """Let ``seconds`` pass; what the bot says because of it."""
        return [line.text for line in self.lines_later(seconds)]

    def lines_later(self, seconds: float) -> list[Line]:
        """The same with who it went to."""
        self.says()
        clock.skip(seconds)
        schedule.schedule.run()
        return self.lines()

    def says(self) -> list[str]:
        """What people have read from the bot since the last look, once it is idle."""
        return [line.text for line in self.lines()]

    def lines(self) -> list[Line]:
        """The same with who it went to and its msgid."""
        self._settle()
        heard = {}  # by msgid, because everyone in a channel hears the same line
        for person in self._people.values():
            heard |= {line.msgid: line for line in person.heard if line.nick == NICK}
            person.heard.clear()
        return list(heard.values())

    def heard_by(self, nick: str) -> list[Line]:
        """Everything ``nick`` has read since the last look, from anyone."""
        self._settle()
        person = self.person(nick)
        heard, person.heard = person.heard, []
        return heard

    def sent(self) -> list[ircmsgs.IrcMsg]:
        """Every line the bot has put on its socket since the last look."""
        self._settle()
        sent, self._sent = self._sent, []
        return [msg for msg in sent if msg.command not in ("PING", "PONG")]

    # -- machinery ------------------------------------------------------------

    def _record_what_it_sends(self) -> None:
        take = self.irc.takeMsg

        def take_and_record() -> ircmsgs.IrcMsg | None:
            msg = take()
            if msg is not None:
                self._sent.append(msg)
            return msg

        self.irc.takeMsg = take_and_record

    def _settle(self) -> None:
        """Run until the bot has nothing left to do and everyone has heard it."""
        while True:
            for person in self._people.values():
                person.sync()  # the server has passed on what they said
            before = len(self._sent)
            self._sync_bot()  # the bot has read it
            self._pump_until(lambda: not self._is_busy())
            self._sync_bot()  # the server has what the bot sent
            if len(self._sent) == before + 2 * self.driver.connected:
                break
        for person in self._people.values():
            person.sync()

    def _sync_bot(self) -> None:
        if not self.driver.connected:
            return
        self._syncs += 1
        token = f"sync-{self._syncs}"
        self.irc.sendMsg(ircmsgs.ping(token))
        self._pump_until(lambda: self._last_pong == token or not self.driver.connected)

    def _pump_until(self, done: Callable[[], bool]) -> None:
        """Run Limnoria's main loop, short of its scheduler."""
        deadline = time.monotonic() + BUSY_SECONDS
        while not done():
            assert time.monotonic() < deadline, f"still busy after {BUSY_SECONDS} seconds"
            self.driver.run()

    @property
    def _last_pong(self) -> str | None:
        history = reversed(self.irc.state.history)
        return next((m.args[-1] for m in history if m.command == "PONG"), None)

    def _is_busy(self) -> bool:
        executor = self.plugin._llm_executor
        return bool(
            executor.running()
            or executor.queued()
            or any(isinstance(t, SupyThread) for t in threading.enumerate())
        )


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
    """A server, and a bot on it in #chan that keeps its files in ``data``.

    Afterwards, fails the test over anything it should have expected: a
    request to the model with no scripted reply, or a logged error.
    """
    errors = Errors()
    logging.getLogger("supybot").addHandler(errors)
    conf.registerNetwork(NETWORK)
    (server_files := data / "ircd").mkdir()
    server = nefarious if nefarious.chosen() else ergo
    parse = drivers.parseMsg

    def parse_on_our_clock(line: str) -> ircmsgs.IrcMsg | None:
        """The server's clock does not skip ahead with ours, so correct its times."""
        msg = parse(line)
        if msg is not None:
            msg.time += clock.skipped()
        return msg

    with (
        server.running(server_files) as port,
        setting("directories.data", str(data)),
        # Set too: once read, it is an absolute path into the previous test's.
        setting("directories.data.web", str(data / "web")),
        setting(f"networks.{NETWORK}.servers", [f"127.0.0.1:{port}"]),
        setting(f"networks.{NETWORK}.ssl", False),
        # Not with setting(), which calls back into every driver there ever was.
        patch.object(conf.supybot.drivers.poll, "value", 0.002),
        setting("nick", NICK),
        setting("protocols.irc.experimentalExtensions", True),
        setting("protocols.irc.throttleTime", 0.0),
        setting("reply.whenAddressedBy.chars", "@"),
        setting("reply.whenNotCommand", False),
        setting("plugins.LLM.statusPageUrls", ""),
        patch.object(drivers, "parseMsg", parse_on_our_clock),
        patch.object(httpserver, "startServer"),
        patch.object(world, "SupyThread", SupyThread),
        patch.object(world, "testing", False),
    ):
        bot = LiveBot(port)
        with (
            patch.object(provider, "chat", bot.model.chat),
            patch.object(provider, "search", bot.model.search),
            patch.object(provider, "draw", bot.model.draw),
        ):
            try:
                bot.start(CHANNEL)
                bot.person("alice")
                bot.person("bob")
                bot.sent()
                yield bot
                assert not bot.model.surprises, "requests that nothing was scripted for"
                assert bot.model.failed or not errors.seen
            finally:
                bot.stop()
                schedule.schedule.reset()
                clock.reset()
                logging.getLogger("supybot").removeHandler(errors)


@contextmanager
def second_network(bot: LiveBot, data: Path) -> Generator[LiveBot]:
    """``bot`` on another network as well, in a #chan with another alice and bob.

    What it yields hears and says things there; ``bot`` still does so on the
    first network.
    """
    conf.registerNetwork(SECOND_NETWORK)
    (server_files := data / "second-ircd").mkdir()
    server = nefarious if nefarious.chosen() else ergo
    with (
        server.running(server_files) as port,
        setting(f"networks.{SECOND_NETWORK}.servers", [f"127.0.0.1:{port}"]),
        setting(f"networks.{SECOND_NETWORK}.ssl", False),
    ):
        there = LiveBot(port, SECOND_NETWORK)
        try:
            there.start_beside(bot, CHANNEL)
            there.person("alice")
            there.person("bob")
            there.sent()
            yield there
        finally:
            there.stop()
