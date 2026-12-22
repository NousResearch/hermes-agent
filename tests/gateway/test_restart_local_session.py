"""/restart typed in a local session (Ink/Desktop/ACP on the shared gateway).

The gateway runs its own messaging handler for the LOCAL source: it drains, hands the ack back as
the returned reply (a LOCAL adapter send is a no-op) and restarts THIS gateway in-band. No
.restart_notify.json / .restart_last_processed.json markers — a local session has no chat route
to notify and cannot produce a Telegram redelivery."""

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.session_commands import command_verdict
from tests.gateway.restart_test_helpers import make_restart_runner


def _local_restart_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    runner, _adapter = make_restart_runner()
    restarts = []

    def record_restart(**kwargs):
        restarts.append(kwargs)
        return True

    runner.request_restart = record_restart
    source = SessionSource(platform=Platform.LOCAL, chat_id="local-chat", chat_type="dm",
                           user_id="u-local")
    event = MessageEvent(text="/restart", message_type=MessageType.TEXT, source=source,
                         message_id="m-local")
    return runner, source, event, restarts


def test_restart_is_a_control_for_a_local_session():
    assert command_verdict("restart") == "control"


@pytest.mark.asyncio
async def test_local_restart_returns_the_ack_and_restarts_in_band(tmp_path, monkeypatch):
    runner, _source, event, restarts = _local_restart_runner(tmp_path, monkeypatch)
    ack = await runner._handle_restart_command(event)
    assert str(ack), "the viewer reads the returned ack: a LOCAL send is a no-op"
    assert "restart" in str(ack).lower() or "Restarting" in str(ack)
    assert restarts == [{"detached": True, "via_service": False}], \
        "unsupervised: restart-when-idle relaunches detached, no service exit 75"


@pytest.mark.asyncio
async def test_local_restart_writes_no_markers(tmp_path, monkeypatch):
    runner, _source, event, _restarts = _local_restart_runner(tmp_path, monkeypatch)
    await runner._handle_restart_command(event)
    assert not (tmp_path / ".restart_notify.json").exists(), \
        "a LOCAL requester reads the returned ack; a notify marker would log a dead boot-pass send"
    assert not (tmp_path / ".restart_last_processed.json").exists(), \
        "the dedup marker guards Telegram redeliveries, which LOCAL cannot produce"


@pytest.mark.asyncio
async def test_local_restart_uses_the_service_exit_when_supervised(tmp_path, monkeypatch):
    runner, _source, event, restarts = _local_restart_runner(tmp_path, monkeypatch)
    import gateway.restart as restart_mod
    monkeypatch.setattr(restart_mod, "is_gateway_supervisor_process", lambda *a, **k: True)
    await runner._handle_restart_command(event)
    assert restarts == [{"detached": False, "via_service": True}], \
        "supervised (systemd/container): exit 75 for the supervisor, no detached helper"
