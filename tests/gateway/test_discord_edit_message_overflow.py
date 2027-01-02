"""Discord oversized ``edit_message``: continuations threaded off a PartialMessage target.

The rest of the #27881 split-and-deliver contract (in-place short edits, mid-stream truncation,
saturated-preview dedup, final split coverage, reactive 50035) is covered zero-mock by
``tests/agent/compaction/test_compaction_r3_gateway_properties/test_status_and_discord_overflow.py``.
This test stays: the ids-built ``discord.MessageReference`` only exists when a ``discord`` module is
importable, and the test environment does not install discord.py, so without this conftest-backed module
nothing exercises the PartialMessage branch.
"""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig


def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return
    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod
    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

from plugins.platforms.discord.adapter import DiscordAdapter


MAX = DiscordAdapter.MAX_MESSAGE_LENGTH  # 2000


def _make_adapter():
    return DiscordAdapter(PlatformConfig(enabled=True, token="***"))


def _wire_channel(adapter, *, original_msg, send_side_effect=None):
    """Wire a fake client whose channel returns ``original_msg`` on fetch and
    records every ``channel.send`` call."""
    sends = []

    async def fake_send(*, content, reference=None):
        sends.append({"content": content, "reference": reference})
        if send_side_effect is not None:
            res = send_side_effect(len(sends), content, reference)
            if res is not None:
                return res
        return SimpleNamespace(id=9000 + len(sends))

    channel = SimpleNamespace(
        id=555,
        get_partial_message=MagicMock(return_value=original_msg),
        send=AsyncMock(side_effect=fake_send),
    )
    adapter._client = SimpleNamespace(
        get_channel=lambda _cid: channel,
        fetch_channel=AsyncMock(return_value=channel),
    )
    return channel, sends


class TestPartialMessageContinuationReferences:
    """When the edit target is a PartialMessage (no to_reference — the
    no-fetch edit path), overflow continuations must still thread: the
    adapter builds the reference from ids instead of silently dropping it."""

    @pytest.mark.asyncio
    async def test_continuations_threaded_with_ids_built_reference(self):
        adapter = _make_adapter()
        partial = SimpleNamespace(id=42, edit=AsyncMock())  # no to_reference
        _channel, sends = _wire_channel(adapter, original_msg=partial)

        long_text = "chunk alpha " * 600  # > MAX_MESSAGE_LENGTH
        result = await adapter.edit_message("555", "42", long_text, finalize=True)

        assert result.success is True
        assert len(sends) >= 1, "overflow should send continuations"
        for call in sends:
            assert call["reference"] is not None, (
                "continuation lost its reply reference — the ids-built "
                "fallback for PartialMessage regressed")


class TestTableOverflow:
    """A table past the message limit reaches the user whole, through the first edit and its continuations."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("detail", ["ok", "long detail " * 10], ids=["code-block", "bullets"])
    async def test_every_value_survives_continuation_delivery(self, detail):
        adapter = _make_adapter()
        partial = SimpleNamespace(id=42, edit=AsyncMock())
        _channel, sends = _wire_channel(adapter, original_msg=partial)
        rows = [(f"name-{i:03d}", f"value-{i:03d}") for i in range(120)]
        table = "| Name | Value | Detail |\n|---|---|---|\n" + "\n".join(
            f"| {name} | {value} | {detail} |" for name, value in rows)

        result = await adapter.edit_message("555", "42", table, finalize=True)

        assert result.success is True
        delivered = [partial.edit.await_args.kwargs["content"], *(call["content"] for call in sends)]
        assert len(delivered) > 1
        assert all(len(chunk) <= MAX and chunk.count("```") % 2 == 0 for chunk in delivered)
        assert all(cell in "\n".join(delivered) for row in rows for cell in row)
        assert ("```" in delivered[0]) == (detail == "ok")
