"""No-token A2A says when it cannot tell local accounts apart.

Only Linux exposes the owner of a loopback connection, so only there can the no-token listener
refuse another account. Elsewhere the operator is told at startup.
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from plugins.platforms.a2a import security
from tests.plugins.test_a2a_plugin import _make_live_adapter

_ADAPTER_LOGGER = "plugins.platforms.a2a.adapter"


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_note_names_the_token_settings_where_the_owner_cannot_be_checked(platform):
    note = security.unchecked_local_callers_note(platform)
    assert "every account on this machine" in note
    assert "A2A_PEER_TOKENS" in note and "A2A_BEARER_TOKEN" in note


def test_no_note_where_the_owner_is_checked():
    assert security.unchecked_local_callers_note("linux") is None


def _startup_warnings(monkeypatch, caplog) -> list[str]:
    monkeypatch.delenv("A2A_TRUSTED_PEERS", raising=False)
    monkeypatch.delenv("A2A_ALLOW_ALL_USERS", raising=False)
    monkeypatch.setenv("A2A_HOST", "127.0.0.1")
    adapter, _base = _make_live_adapter(monkeypatch)

    async def start_and_stop():
        with caplog.at_level(logging.WARNING, logger=_ADAPTER_LOGGER):
            assert await adapter.connect() is True
        await adapter.disconnect()

    asyncio.run(start_and_stop())
    return [r.getMessage() for r in caplog.records if r.name == _ADAPTER_LOGGER and r.levelno == logging.WARNING]


def _no_token(monkeypatch):
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)


@pytest.mark.platforms("macos", "windows")
def test_no_token_startup_warns_that_every_local_account_is_accepted(monkeypatch, caplog):
    _no_token(monkeypatch)
    assert any("every account on this machine" in message for message in _startup_warnings(monkeypatch, caplog))


@pytest.mark.platforms("linux")
def test_no_token_startup_is_quiet_where_other_accounts_are_refused(monkeypatch, caplog):
    _no_token(monkeypatch)
    assert _startup_warnings(monkeypatch, caplog) == []


def test_token_startup_does_not_warn_about_local_accounts(monkeypatch, caplog):
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("A2A_PEER_TOKENS", "alice:tok-TEST")
    assert not any("every account on this machine" in message for message in _startup_warnings(monkeypatch, caplog))
