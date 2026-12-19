"""A chat message whose turn was lost in a crash settles, its chat is told, and the chat keeps going (#164405, #166028).

The turn's side effects are unknown, so it is never re-run; but pausing the chat behind it only
made the bot look dead until someone ran /discard. Real runner, authority and SQLite through the
production boot path (``recover_profile_native_sessions``); the Telegram transport is stubbed.
"""
import pytest


@pytest.mark.asyncio
async def test_a_crash_lost_chat_turn_settles_at_boot_tells_the_chat_and_its_queue_runs(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback, register_transport_home
    from hermes_constants import get_hermes_home
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.TELEGRAM)
    sent = []

    async def send(chat_id, content, **kwargs):
        sent.append(content)
        return SendResult(success=True, message_id=str(len(sent)))
    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    dead = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='dead')
    dead._schedule = lambda ref: None
    try:
        admitted = []
        for text in ('book the flight', 'and a hotel'):
            event = MessageEvent(text=text, source=source, message_id=text)
            with native_callback(runner, event, get_hermes_home()):
                admitted.append(await dead.admit_native(event))
        sid = admitted[0].ref.session_id
        lost = dead.persistence.admissions.claim(epoch=dead.epoch, session_id=sid)  # running when the process died
        booted = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='booted')
        scheduled = []
        booted._schedule = scheduled.append
        outcome = await recover_profile_native_sessions(runner, booted)
        row = booted.persistence.admissions.get(admission_id=lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')
        assert any('restarted before it finished your last message' in text and 'not be run again' in text
                   for text in sent), sent
        follower = booted.persistence.admissions.get(admission_id=admitted[1].admission_id)
        assert follower.status == 'queued' and outcome[sid] == 'ready' and {r.session_id for r in scheduled} == {sid}
    finally:
        runner.session_store.close_all_db_handles()
