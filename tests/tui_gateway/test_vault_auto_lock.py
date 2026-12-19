"""A password manager unlocked from the app locks when Desktop says it does: after 30 idle minutes, whoever
looks at the Passwords & Logins page meanwhile, and once the app is gone although the gateway lives on."""

from __future__ import annotations

import asyncio
import sys
import time

import pytest

import hermes_time
import tui_gateway.server as srv
from agent.vault_backends import unlock
from tests.waiting import async_wait_until
from tui_gateway import app_vault_lock
from tui_gateway import ws as ws_mod

_FAKE_BW = """#!{python}
import sys
print("DUMMY-SESSION" if sys.argv[1] == "unlock" else "[]")
"""


@pytest.fixture
def unlocked_from_settings(tmp_path, monkeypatch):
    """Bitwarden unlocked through the Settings RPC, on a clock the test moves."""
    home = tmp_path / ".hermes"
    home.mkdir()
    bw = tmp_path / "bw"
    bw.write_text(_FAKE_BW.format(python=sys.executable), encoding="utf-8")
    bw.chmod(0o755)
    (home / "config.yaml").write_text(f"vault:\n  bitwarden:\n    binary_path: {bw}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    now = [time.monotonic() + 5000]
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: now[0])
    unlock.lock_all_profiles()
    answer = srv._methods["vault.unlock"](1, {"name": "bitwarden", "password": "dummy"})
    assert "error" not in answer, answer
    yield now
    unlock.lock_all_profiles()


def _shown_unlocked() -> bool:
    rows = srv._methods["vault.sources"](2, {})["result"]["sources"]
    return next(row["unlocked"] for row in rows if row["name"] == "bitwarden")


@pytest.mark.platforms("posix")  # the fake bw is a shebang script
def test_listing_saved_logins_does_not_postpone_the_idle_lock(unlocked_from_settings):
    for _ in range(2):
        unlocked_from_settings[0] += 20 * 60
        assert "error" not in srv._methods["vault.list"](3, {})
    assert not _shown_unlocked()


@pytest.mark.platforms("posix")
def test_using_a_login_still_postpones_the_idle_lock(unlocked_from_settings):
    for _ in range(2):
        unlocked_from_settings[0] += 20 * 60
        assert unlock.get_session_token("bitwarden")
    assert _shown_unlocked()


class _Client:
    """A WebSocket client that stays connected until ``leave``."""

    def __init__(self):
        self._left = asyncio.Event()

    async def accept(self, **_kw):
        pass

    async def send_text(self, _line):
        pass

    async def close(self, **_kw):
        pass

    async def receive_text(self):
        await self._left.wait()
        raise ws_mod._WebSocketDisconnect()

    @classmethod
    async def connect(cls):
        before = len(srv._live_transports)
        client = cls()
        client._task = asyncio.create_task(ws_mod.handle_ws(client))
        await async_wait_until(lambda: len(srv._live_transports) > before, what="the client is connected")
        return client

    async def leave(self):
        self._left.set()
        await self._task


@pytest.fixture
def end_grace(monkeypatch):
    """Grace timers that fire when the test says so."""
    armed = []

    class ManualTimer:
        daemon = False

        def __init__(self, _delay, fire):
            self.fire = fire

        def start(self):
            armed.append(self)

        def cancel(self):
            pass  # firing a cancelled timer anyway is the race the generation check covers

    monkeypatch.setattr(app_vault_lock, "Timer", ManualTimer)

    def end(count=None):
        for _ in range(len(armed) if count is None else count):
            armed.pop(0).fire()

    return end


@pytest.mark.platforms("posix")
def test_unlock_from_settings_ends_when_the_last_client_is_gone(unlocked_from_settings, end_grace):
    async def run():
        desktop, phone = await _Client.connect(), await _Client.connect()
        await desktop.leave()
        end_grace()
        assert _shown_unlocked(), "another client is still connected"
        await phone.leave()
        assert _shown_unlocked(), "a reload gets its grace"
        end_grace()
        assert not _shown_unlocked()

    asyncio.run(run())


@pytest.mark.platforms("posix")
def test_unlock_from_settings_survives_a_reconnect(unlocked_from_settings, end_grace):
    async def run():
        await (await _Client.connect()).leave()
        again = await _Client.connect()
        end_grace()
        assert _shown_unlocked()
        await again.leave()

    asyncio.run(run())


@pytest.mark.platforms("posix")
def test_only_the_last_disconnect_starts_the_grace(unlocked_from_settings, end_grace):
    """Leave, come back, leave again: the first disconnect's grace ending must not lock early."""
    async def run():
        await (await _Client.connect()).leave()
        await (await _Client.connect()).leave()
        end_grace(1)
        assert _shown_unlocked(), "the second disconnect's grace is still running"
        end_grace()
        assert not _shown_unlocked()

    asyncio.run(run())


@pytest.mark.platforms("posix")
def test_clients_leaving_keep_an_unlock_a_chat_owns(unlocked_from_settings, end_grace):
    """A chat's unlock ends with the chat (its turn may still be running), not with the sockets."""
    unlock.set_current_session_id("chat-1")
    try:
        assert unlock.store_session_token("bitwarden", "DUMMY-CHAT")
    finally:
        unlock.set_current_session_id(None)

    async def run():
        await (await _Client.connect()).leave()
        end_grace()
        assert _shown_unlocked()

    asyncio.run(run())
