"""Independent review probes; all transports and model clocks are isolated."""

import pytest
from gateway.messaging_cache_indicator import Indicator, metadata_key, restore, stop
from tests.gateway.test_messaging_cache_indicator import Runner, event, pin_adapter
from tests.gateway import test_messaging_cache_indicator as indicator_tests
from tests.plugins.test_messaging_cache_telegram import adapter, NativeRunner, drain

cache = indicator_tests.cache


@pytest.mark.asyncio
async def test_real_telegram_transient_edit_remains_pinned(monkeypatch):
    from gateway import messaging_cache_indicator as module
    now = [1800000000.0]
    deadline = [now[0] + 300]
    monkeypatch.setattr(module.time, 'time', lambda: now[0])
    monkeypatch.setattr(module, 'safe_warm_until', lambda agent: deadline[0])
    runner = Runner()
    runner.adapter = adapter()
    try:
        await runner._handle_usage_command(event('pinned'))
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        from telegram.error import NetworkError
        runner.adapter._bot.edit_message_text.side_effect = NetworkError('connection error')
        now[0] += 31
        deadline[0] += 300
        await watcher.tick()
        assert watcher.state['mode'] == 'pinned', watcher.state
        assert watcher.failures == 1
    finally:
        await stop(runner)
        await drain(runner.adapter)


@pytest.mark.asyncio
async def test_restart_restores_all_receiving_bot_slots(tmp_path):
    from gateway.session_identity import RoutingIdentity
    runner = NativeRunner(tmp_path / 'sessions')
    runner.config.multiplex_profiles = True
    runner._primary_profile_name = 'alpha'
    runner._resolve_profile_home_for_source = lambda source: tmp_path / 'alpha'
    runner._names_receiving_bot = lambda source, identity: identity is not None
    a, b = event().source, event().source
    a._identity = RoutingIdentity('alpha', 'alpha', tmp_path / 'alpha', tmp_path / 'alpha')
    b._identity = RoutingIdentity('beta', 'alpha', tmp_path / 'beta', tmp_path / 'alpha')
    entry = runner.session_store.get_or_create_session(a)
    # The metadata contract explicitly supports multiple receiving bots for one key.
    assert runner._session_key_for_source(a) == runner._session_key_for_source(b)
    for source in (a, b):
        assert runner.session_store.set_session_metadata(entry.session_key, metadata_key(source), {'mode': 'notify', 'last': ['unknown']})
    # Reopen the store to prove restoration does not depend on a live source identity.
    resumed = NativeRunner(tmp_path / 'sessions')
    resumed.config.multiplex_profiles = True
    resumed._primary_profile_name = 'alpha'
    resumed._resolve_profile_home_for_source = lambda source: tmp_path / 'alpha'
    resumed._names_receiving_bot = lambda source, identity: identity is not None
    try:
        await restore(resumed)
        assert len(resumed._messaging_cache_indicators) == 2
        from gateway.session_identity import identity_of
        assert {identity_of(item.source).transport_profile
                for item in resumed._messaging_cache_indicators.values()} == {'alpha', 'beta'}
        assert all(identity_of(item.source).adapter() is None
                   for item in resumed._messaging_cache_indicators.values())
    finally:
        await stop(resumed)


@pytest.mark.asyncio
async def test_restart_does_not_spam_unknown_status(monkeypatch):
    from gateway import messaging_cache_indicator as module
    monkeypatch.setattr(module.time, 'time', lambda: 1800000100.0)
    runner = Runner()
    runner.agent = None  # Ordinary restart: no resident agent until next message.
    watcher = Indicator(runner, event().source, 'key', {'mode': 'notify', 'last': ['live'], 'last_attempt_at': 1800000000.0})
    await watcher.tick()
    runner.adapter.send.assert_not_awaited()

@pytest.mark.asyncio
async def test_native_retry_delay_is_not_capped(cache):
    from gateway.platforms.base import SendResult
    runner = Runner()
    pin_adapter(runner)
    await runner._handle_usage_command(event('pinned'))
    watcher = next(iter(runner._messaging_cache_indicators.values()))
    try:
        cache.update(now=cache['now'] + 31, deadline=cache['now'] + 1000)
        runner.adapter.edit_message.return_value = SendResult(False, retryable=True, retry_after=3600)
        await watcher.tick()
        assert watcher.next_edit >= cache['now'] + 3600
        cache['now'] += 3599
        await watcher.tick()
        runner.adapter.edit_message.assert_awaited_once()
    finally:
        await stop(runner)


@pytest.mark.asyncio
async def test_definite_edit_rejection_notifies_cold_once_with_reason(cache):
    from gateway.platforms.base import SendResult
    runner = Runner()
    pin_adapter(runner)
    cache['deadline'] = cache['now'] + 300
    await runner._handle_usage_command(event('pinned'))
    watcher = next(iter(runner._messaging_cache_indicators.values()))
    try:
        cache['now'] = cache['deadline'] + 1
        runner.adapter.edit_message.return_value = SendResult(False, error_kind='not_found')
        await watcher.tick()
        assert runner.adapter.send.await_count == 2
        assert 'cold' in runner.adapter.send.call_args.args[1]
        assert 'using transition notifications' in runner.adapter.send.call_args.args[1]
        assert runner.adapter.send.call_args.kwargs['metadata']['_interim_send'] is True
        await watcher.tick()
        assert runner.adapter.send.await_count == 2
        cache.update(now=cache['now'] + 31, deadline=cache['now'] + 300)
        await watcher.tick()
        assert 'using transition notifications' not in runner.adapter.send.call_args.args[1]
    finally:
        await stop(runner)


@pytest.mark.asyncio
async def test_pin_fallback_explains_once_without_extra_notification(cache):
    from gateway.platforms.base import SendResult
    runner = Runner()
    pin_adapter(runner)
    runner.adapter.pin_message.return_value = SendResult(False, error_kind='forbidden')
    try:
        await runner._handle_usage_command(event('pinned'))
        assert 'using transition notifications' in runner.adapter.edit_message.call_args.args[2]
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        await watcher.tick()
        runner.adapter.edit_message.assert_awaited_once()
        runner.adapter.send.assert_awaited_once()
    finally:
        await stop(runner)


@pytest.mark.asyncio
async def test_unsupported_pin_reason_and_thread_side_message(cache):
    runner = Runner()
    ev = event('pinned')
    ev.source.thread_id = 'topic'
    try:
        await runner._handle_usage_command(ev)
        assert 'unsupported' in runner.adapter.send.call_args.args[1]
        assert runner.adapter.send.call_args.kwargs['metadata'] == {'thread_id': 'topic', '_interim_send': True}
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        cache.update(now=cache['now'] + 31, deadline=cache['now'] + 300)
        await watcher.tick()
        assert 'unsupported' not in runner.adapter.send.call_args.args[1]
    finally:
        await stop(runner)


@pytest.mark.asyncio
async def test_configure_persistence_failure_is_safe():
    from gateway.messaging_cache_indicator import configure
    runner = Runner()
    def fail(*args, **kwargs):
        raise OSError('disk unavailable')
    runner.session_store.set_session_metadata = fail
    assert 'unavailable' in await configure(runner, event(), ['cache', 'notify'])
    runner.adapter.send.assert_not_awaited()
    assert not runner._messaging_cache_indicators


@pytest.mark.asyncio
async def test_restart_pinned_keeps_dated_estimate_until_agent_available(cache):
    runner = Runner()
    pin_adapter(runner)
    runner.agent = None
    saved = {'mode': 'pinned', 'message_id': '42', 'last': ['live', cache['now'] - 100]}
    watcher = Indicator(runner, event().source, 'key', saved)
    await watcher.tick()
    assert 'unknown' in runner.adapter.edit_message.call_args.args[2]
    from gateway.messaging_cache_indicator import clock
    assert clock(saved['last'][1]) in runner.adapter.edit_message.call_args.args[2]
    assert watcher.state['last'] == ['unknown', saved['last'][1]]
    await watcher.tick()
    runner.adapter.edit_message.assert_awaited_once()
    runner.adapter.send.assert_not_awaited()
    runner.agent = object()
    cache['deadline'] = 0
    cache['now'] += 31
    await watcher.tick()
    assert 'cold' in runner.adapter.edit_message.call_args.args[2]


@pytest.mark.asyncio
async def test_restore_rejects_mismatched_slots_and_named_transport_in_standalone(tmp_path):
    runner = NativeRunner(tmp_path / 'sessions')
    entry = runner.session_store.get_or_create_session(event().source)
    for slot in ['prompt_cache_indicator:["beta","telegram","123",""]',
                 'prompt_cache_indicator:[null,"telegram","OTHER",""]',
                 'prompt_cache_indicator:[null,"telegram","123","wrong-session-topic"]',
                 'prompt_cache_indicator:broken']:
        runner.session_store.set_session_metadata(entry.session_key, slot, {'mode': 'notify'})
    await restore(runner)
    assert not runner._messaging_cache_indicators
    await stop(runner)
