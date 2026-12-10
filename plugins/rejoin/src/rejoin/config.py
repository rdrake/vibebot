"""Configuration for the Rejoin plugin."""

from __future__ import annotations

import supybot.conf as conf
import supybot.registry as registry
from supybot.i18n import PluginInternationalization

_ = PluginInternationalization("Rejoin")


def configure(advanced: bool) -> None:  # noqa: ARG001
    conf.registerPlugin("Rejoin", True)


Rejoin = conf.registerPlugin("Rejoin")

conf.registerChannelValue(
    Rejoin,
    "enabled",
    registry.Boolean(
        True,
        _(
            """Whether the bot works its way back into this channel after a
            kick, a ban or a part it did not ask for. Only channels in the
            bot's configured join list are ever rejoined."""
        ),
    ),
)

conf.registerChannelValue(
    Rejoin,
    "askChanServ",
    registry.Boolean(
        True,
        _(
            """Whether to ask ChanServ for help when a rejoin is refused:
            UNBANME when the bot is banned, and INVITEME for any refusal (an
            invite gets past bans, keys, limits and invite-only). Both need
            the bot's account to have access in the channel."""
        ),
    ),
)

conf.registerNetworkValue(
    Rejoin,
    "chanServ",
    registry.String(
        "ChanServ",
        _("""The nick of the network's ChanServ, which UNBANME and INVITEME go to."""),
    ),
)
