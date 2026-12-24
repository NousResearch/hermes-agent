"""TelegramAdapter polling heartbeat must not swallow credential errors (#168811).

After a token revoke/rotation, PTB stops polling ("Invalid token. Aborting retry
loop") and ``updater.running`` goes False. The heartbeat's ``get_me()`` probe then
raises ``InvalidToken`` on every beat; the loop's ``except Exception`` branch only
scheduled recovery for network errors, so the credential error was swallowed: the
adapter stayed deaf and mute with no fatal state and no rebuild — 44 h of silent
outage in production (INC-20261212-A, 2026-12-10/12).

Contract:
- A credential rejection in the probe is terminal for this adapter instance: file
  a retryable-fatal ``telegram_auth_error`` and hand off to the supervisor (the
  rebuild re-reads the credential from disk; if the new token is already there,
  the bot comes back).
- Network errors in the probe keep going to the reconnect ladder (control).
- A rebuild whose credential is still invalid stays terminal (retryable=False) —
  unchanged connect-path behavior, so a dead token can never become an eternal
  reconnect loop.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import InvalidToken, NetworkError

import plugins.platforms.telegram.adapter as tg_adapter
from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _make_heartbeat_adapter(*, updater_running: bool) -> TelegramAdapter:
    """Polling-mode adapter whose bot probe raises a caller-chosen error."""
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    adapter._webhook_mode = False
    app = MagicMock()
    app.updater = MagicMock()
    app.updater.running = updater_running
    bot = MagicMock()
    bot.get_me = AsyncMock()
    bot.get_webhook_info = AsyncMock(return_value=MagicMock(pending_update_count=0))
    app.bot = bot
    adapter._app = app
    adapter._bot = bot
    return adapter


@pytest.mark.asyncio
async def test_heartbeat_probe_invalid_token_files_retryable_fatal_and_returns():
    """#168811: a get_me() InvalidToken probe must END the loop with a
    retryable-fatal telegram_auth_error + supervisor handoff, never a silent
    swallow. The probe is the FIRST call of every beat, so swallowing it also
    skips every liveness check below and the adapter stays deaf forever."""
    adapter = _make_heartbeat_adapter(updater_running=False)
    bot = adapter._app.bot
    bot.get_me.side_effect = InvalidToken("Unauthorized")

    sleeps = 0

    async def fast_sleep(_seconds):
        # Bounds the (defect) non-terminating loop deterministically: the loop
        # catches CancelledError at the sleep and returns.
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 3:
            raise asyncio.CancelledError()

    recovery = MagicMock()
    fatal = MagicMock()
    handoff = AsyncMock()
    adapter._schedule_polling_recovery = recovery
    adapter._set_fatal_error = fatal
    adapter._handoff_polling_fatal_error = handoff

    with patch("asyncio.sleep", side_effect=fast_sleep):
        await asyncio.wait_for(adapter._polling_heartbeat_loop(), timeout=5)

    fatal.assert_called_once()
    args, kwargs = fatal.call_args
    assert args[0] == "telegram_auth_error"
    assert kwargs.get("retryable") is True
    handoff.assert_awaited_once()
    recovery.assert_not_called()
    # The loop must stop on the FIRST rejected probe instead of spinning deaf.
    assert bot.get_me.await_count == 1, (
        f"heartbeat kept probing after a dead token was rejected "
        f"({bot.get_me.await_count} probes) — credential error swallowed (#168811)"
    )


@pytest.mark.asyncio
async def test_heartbeat_probe_network_error_still_schedules_recovery():
    """Control: a network failure in the probe must keep going to the reconnect
    ladder — the auth-error handling must not misroute it."""
    adapter = _make_heartbeat_adapter(updater_running=True)
    adapter._app.bot.get_me.side_effect = NetworkError("connection reset")

    sleeps = 0

    async def fast_sleep(_seconds):
        nonlocal sleeps
        sleeps += 1
        if sleeps >= 2:
            raise asyncio.CancelledError()

    recovery = MagicMock()
    fatal = MagicMock()
    handoff = AsyncMock()
    adapter._schedule_polling_recovery = recovery
    adapter._set_fatal_error = fatal
    adapter._handoff_polling_fatal_error = handoff

    with patch("asyncio.sleep", side_effect=fast_sleep):
        await asyncio.wait_for(adapter._polling_heartbeat_loop(), timeout=5)

    assert recovery.call_count >= 1
    assert recovery.call_args.kwargs.get("reason") == "heartbeat probe"
    fatal.assert_not_called()
    handoff.assert_not_awaited()


@pytest.mark.asyncio
async def test_rebuild_with_still_invalid_token_stays_terminal(monkeypatch):
    """After the retryable handoff, a rebuild that STILL finds a dead credential
    must end terminal (retryable=False) exactly as today: the retryable handoff
    must not turn a revoked token into an eternal reconnect loop."""
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="revoked-token"))

    app = MagicMock()
    app.updater = MagicMock()
    app.updater.running = False
    app.initialize = AsyncMock(side_effect=InvalidToken("Unauthorized"))

    class _Builder:
        def token(self, _token):
            return self

        def application_class(self, _cls, _kwargs=None):
            return self

        def request(self, _request):
            return self

        def get_updates_request(self, _request):
            return self

        def concurrent_updates(self, _processor):
            return self

        def build(self):
            return app

    monkeypatch.setattr(tg_adapter, "Application", MagicMock(builder=lambda: _Builder()))
    monkeypatch.setattr(adapter, "_acquire_platform_lock", lambda *a, **k: True)
    monkeypatch.setattr(adapter, "_release_platform_lock", MagicMock())
    monkeypatch.setattr(adapter, "_build_ptb_requests", AsyncMock(return_value=(MagicMock(), MagicMock())))
    monkeypatch.setattr(adapter, "_wire_plugin_handlers", MagicMock())
    monkeypatch.setattr(adapter, "_register_handlers", MagicMock())

    result = await adapter.connect()

    assert result is False
    assert adapter.has_fatal_error is True
    assert adapter.fatal_error_code == "telegram_auth_error"
    assert adapter.fatal_error_retryable is False
