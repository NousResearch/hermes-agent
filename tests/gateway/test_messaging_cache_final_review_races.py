"""Final independent review: awaited-persistence renewal and durable cooldown."""
import asyncio
import threading

import pytest

from gateway.messaging_cache_indicator import restore, stop
from gateway.platforms.base import SendResult
from tests.gateway.test_messaging_cache_indicator import Runner, event, pin_adapter
from tests.gateway import test_messaging_cache_indicator as indicator_tests
from tests.plugins.test_messaging_cache_telegram import NativeRunner

cache = indicator_tests.cache


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['notify', 'pinned'])
async def test_renewal_during_metadata_claim_does_not_publish_stale_cold(cache, mode):
    runner = Runner()
    if mode == 'pinned':
        pin_adapter(runner)
    cache['deadline'] = cache['now'] + 300
    await runner._handle_usage_command(event(mode))
    watcher = next(iter(runner._messaging_cache_indicators.values()))
    previous = dict(watcher.state)
    cache['now'] = cache['deadline'] + 1
    entered, release = threading.Event(), threading.Event()
    original = runner.session_store.set_session_metadata

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return original(*args, **kwargs)

    runner.session_store.set_session_metadata = delayed
    task = asyncio.create_task(watcher.tick())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        cache['deadline'] = cache['now'] + 300
        release.set()
        await task
        assert runner.adapter.send.await_count == 1, runner.adapter.send.call_args
        if mode == 'pinned':
            runner.adapter.edit_message.assert_not_awaited()
        assert watcher.state['last'] == previous['last']
        assert runner.session_store.get_session_metadata(watcher.key, watcher.slot)['last'] == previous['last']
        # The abandoned cold observation must not consume the next real cold transition.
        cache['now'] = cache['deadline'] + 1
        await watcher.tick()
        if mode == 'pinned':
            assert runner.adapter.edit_message.await_count == 1
        else:
            assert runner.adapter.send.await_count == 2
    finally:
        release.set()
        await task
        await stop(runner)


@pytest.mark.asyncio
async def test_restart_honors_persisted_retry_after(cache, tmp_path):
    runner = NativeRunner(tmp_path / 'sessions')
    ev = event('pinned')
    runner.session_store.get_or_create_session(ev.source)
    pin_adapter(runner)
    cache['deadline'] = cache['now'] + 300
    await runner._handle_usage_command(ev)
    watcher = next(iter(runner._messaging_cache_indicators.values()))
    cache.update(now=cache['now'] + 31, deadline=cache['now'] + 1000)
    runner.adapter.edit_message.return_value = SendResult(False, retryable=True, retry_after=3600)
    await watcher.tick()
    forbidden_before = watcher.next_edit
    await stop(runner)
    resumed = NativeRunner(tmp_path / 'sessions')
    pin_adapter(resumed)
    cache['now'] += 31
    try:
        await restore(resumed)
        watcher = next(iter(resumed._messaging_cache_indicators.values()))
        assert cache['now'] < forbidden_before
        await watcher.tick()
        resumed.adapter.edit_message.assert_not_awaited()
    finally:
        await stop(resumed)


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['cold_renewal', 'live_extension', 'expiry'])
async def test_initial_pin_claim_change_is_released_without_consuming_pin(cache, change, tmp_path):
    runner = NativeRunner(tmp_path / 'sessions')
    runner.session_store.get_or_create_session(event('pinned').source)
    pin_adapter(runner)
    cache['deadline'] = cache['now'] + (-1 if change == 'cold_renewal' else 300)
    entered, release = threading.Event(), threading.Event()
    original = runner.session_store.set_session_metadata

    def delayed(key, slot, state, **kwargs):
        if state.get('claimed'):
            entered.set()
            assert release.wait(3)
        return original(key, slot, state, **kwargs)

    runner.session_store.set_session_metadata = delayed
    task = asyncio.create_task(runner._handle_usage_command(event('pinned')))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        if change == 'expiry':
            cache['now'] = cache['deadline'] + 1
        else:
            cache['deadline'] = cache['now'] + 600
        release.set()
        await task
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        runner.adapter.send.assert_not_awaited()
        persisted = runner.session_store.get_session_metadata(watcher.key, watcher.slot)
        assert not persisted.get('claimed')
        assert not persisted.get('last')
        await watcher.tick()
        runner.adapter.send.assert_awaited_once()
        runner.adapter.pin_message.assert_awaited_once()
        assert watcher.state['mode'] == 'pinned'
        status = 'cold' if change == 'expiry' else 'live'
        assert watcher.state['last'] == [status, cache['deadline']]
    finally:
        release.set()
        await task
        await stop(runner)


@pytest.mark.asyncio
async def test_retry_budget_survives_each_restart(cache, tmp_path):
    path = tmp_path / 'sessions'
    runner = NativeRunner(path)
    ev = event('pinned')
    runner.session_store.get_or_create_session(ev.source)
    pin_adapter(runner)
    cache['deadline'] = cache['now'] + 10000
    await runner._handle_usage_command(ev)
    cache['deadline'] += 10000
    for expected_failures in (1, 2):
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        cache['now'] = watcher.next_edit + 1
        runner.adapter.edit_message.return_value = SendResult(False, retryable=True, retry_after=3600)
        await watcher.tick()
        retry_at = watcher.next_edit
        await stop(runner)
        runner = NativeRunner(path)
        pin_adapter(runner)
        await restore(runner)
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        assert watcher.failures == expected_failures
        assert watcher.next_edit == retry_at
    try:
        cache['now'] = watcher.next_edit + 1
        runner.adapter.edit_message.return_value = SendResult(False, retryable=True)
        await watcher.tick()
        assert watcher.state['mode'] == 'notify'
        runner.adapter.send.assert_not_awaited()
    finally:
        await stop(runner)


@pytest.mark.asyncio
async def test_successful_edit_resets_durable_retry_budget(cache, tmp_path):
    path = tmp_path / 'sessions'
    runner = NativeRunner(path)
    ev = event('pinned')
    runner.session_store.get_or_create_session(ev.source)
    pin_adapter(runner)
    cache['deadline'] = cache['now'] + 10000
    await runner._handle_usage_command(ev)
    watcher = next(iter(runner._messaging_cache_indicators.values()))
    cache.update(now=cache['now'] + 31, deadline=cache['deadline'] + 10000)
    runner.adapter.edit_message.return_value = SendResult(False, retryable=True, retry_after=3600)
    await watcher.tick()
    cache['now'] = watcher.next_edit + 1
    runner.adapter.edit_message.return_value = SendResult(True, '42')
    await watcher.tick()
    expected_next = watcher.next_edit
    await stop(runner)
    runner = NativeRunner(path)
    pin_adapter(runner)
    try:
        await restore(runner)
        watcher = next(iter(runner._messaging_cache_indicators.values()))
        assert watcher.failures == 0
        assert watcher.next_edit == expected_next == cache['now'] + 30
        cache.update(now=expected_next + 1, deadline=cache['deadline'] + 10000)
        runner.adapter.edit_message.return_value = SendResult(False, retryable=True)
        await watcher.tick()
        assert watcher.failures == 1
        assert watcher.state['mode'] == 'pinned'
    finally:
        await stop(runner)


@pytest.mark.asyncio
async def test_pin_fallback_does_not_edit_stale_cold_after_persistence(cache):
    runner = Runner()
    pin_adapter(runner)
    runner.adapter.pin_message.return_value = SendResult(False, error_kind='forbidden')
    cache['deadline'] = cache['now'] - 1
    entered, release = threading.Event(), threading.Event()
    original = runner.session_store.set_session_metadata

    def delayed(key, slot, state, **kwargs):
        if state.get('fallback_reason') == 'pin unavailable':
            entered.set()
            assert release.wait(3)
        return original(key, slot, state, **kwargs)

    runner.session_store.set_session_metadata = delayed
    task = asyncio.create_task(runner._handle_usage_command(event('pinned')))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        cache['deadline'] = cache['now'] + 300
        release.set()
        await task
        runner.adapter.send.assert_awaited_once()
        runner.adapter.edit_message.assert_not_awaited()
    finally:
        release.set()
        await task
        await stop(runner)
