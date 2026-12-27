"""What a reply tag points at, and what ``@help LLM`` lists.

Which lines the bot answers is in ``test_addressing``.
"""

from __future__ import annotations

import pytest
from llm.line_ids import reply_parent


class TestReplyParent:
    """reply_parent reads both reply-tag spellings."""

    @pytest.mark.parametrize(
        ("tags", "expected"),
        [
            ({"+draft/reply": "a"}, "a"),
            ({"+reply": "b"}, "b"),
            ({"+draft/reply": "a", "+reply": "b"}, "a"),
            ({"+draft/reply": "", "+reply": "b"}, "b"),
            ({"msgid": "m"}, ""),
            ({}, ""),
            (None, ""),
        ],
    )
    def test_reply_parent(self, tags: dict[str, str] | None, expected: str) -> None:
        assert reply_parent(tags) == expected


class TestPluginHelp:
    def test_it_names_the_commands_and_nothing_else(self, plugin_env) -> None:
        """Including those from the mixins, and no method that isn't a command."""
        help_text = plugin_env[0].getPluginHelp()
        listed = help_text.partition("Commands: ")[2].partition(". Full")[0].split(", ")
        assert listed == sorted(
            [
                "ask",
                "avatar",
                "botavatar",
                "canon",
                "channels",
                "draw",
                "forget",
                "inspect",
                "instruct",
                "look",
                "meme",
                "memories",
                "model",
                "names",
                "remind",
                "rp",
                "tz",
                "usage",
                "verse",
                "versecompact",
                "versedit",
                "versedump",
                "verseopt",
                "versepurge",
                "who",
            ]
        )
