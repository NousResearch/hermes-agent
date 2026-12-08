"""A lazily installed discord.py reaches the split-out adapter modules.

The ``adapter_*`` mixin modules bind ``discord = None`` when imported before discord.py is installed;
``check_discord_requirements`` must re-bind them too, or ``/new`` in a DM fails slash authorization
with ``'NoneType' object has no attribute 'DMChannel'``.
"""
from __future__ import annotations

from types import SimpleNamespace

import discord
import pytest

import plugins.platforms.discord.adapter as adapter_mod
import plugins.platforms.discord.adapter_slash_auth as slash_auth_mod
import plugins.platforms.discord.adapter_thread_titles as thread_titles_mod
from plugins.platforms.discord.adapter_slash_auth import DiscordSlashAuthMixin


def test_lazy_install_rebinds_sibling_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    # the state a gateway is in when discord.py was missing at import time
    monkeypatch.setattr(adapter_mod, "DISCORD_AVAILABLE", False)
    monkeypatch.setattr(adapter_mod, "discord", None)
    monkeypatch.setattr(slash_auth_mod, "discord", None)
    monkeypatch.setattr(thread_titles_mod, "discord", None)
    monkeypatch.setattr(adapter_mod, "_define_discord_view_classes", lambda: None)
    import pm
    monkeypatch.setattr(pm, "ensure_import", lambda name: None)

    assert adapter_mod.check_discord_requirements() is True

    assert adapter_mod.discord is discord
    assert slash_auth_mod.discord is discord
    assert thread_titles_mod.discord is discord


def test_dm_slash_authorization_after_lazy_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter_mod, "DISCORD_AVAILABLE", False)
    monkeypatch.setattr(slash_auth_mod, "discord", None)
    monkeypatch.setattr(adapter_mod, "_define_discord_view_classes", lambda: None)
    import pm
    monkeypatch.setattr(pm, "ensure_import", lambda name: None)
    adapter_mod.check_discord_requirements()

    class _Auth(DiscordSlashAuthMixin):
        def _refresh_live_gates(self) -> None:
            pass

        def _is_allowed_user(self, *a, **k) -> bool:
            return True

        def __getattr__(self, name):  # remaining gates: permissive stubs
            return lambda *a, **k: set() if "channel" in name else None

    dm = object.__new__(discord.DMChannel)
    interaction = SimpleNamespace(channel=dm, channel_id=1, user=SimpleNamespace(id=7, roles=[]), guild=None)
    # must not raise AttributeError: 'NoneType' object has no attribute 'DMChannel'
    _Auth()._evaluate_slash_authorization(interaction)
