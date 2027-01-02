"""Regression for #167205: a restart between the last turn and the idle scan."""
import asyncio
import logging
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from agent.compaction.turn.preflight_flow import idle_reference_timestamp
from gateway.config import GatewayConfig
from gateway.run_watchers_idle import idle_admitted
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from gateway.session_policy import policy_for_source
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_background_idle_compaction import BIG_HISTORY, SMALL_HISTORY, _idle_agent, _scan


async def _boot(home, instance, *, config=None):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = config or GatewayConfig()
    runner.adapters = {}
    runner.session_store = SessionStore(home / 'sessions', runner.config)
    runner._session_db = runner.session_store.persistence
    runner._agent_cache = OrderedDict()
    runner._agent_cache_lock = threading.Lock()
    return await initialize_session_authority(runner, profile_id=str(home), instance_id=instance)


def _reference_agent(authority, sid):
    # Verify the stored policy and the transcript without a session.resume or a new turn.
    runner = authority.runner
    source = authority.sessions[sid].source
    config = policy_for_source(runner, source).config(authority, secrets=False)
    seconds = runner._idle_compact_after_for_source(source, config)
    assert seconds == 120
    rows = runner.session_store.load_transcript(sid)
    assert len(rows) == len(BIG_HISTORY)
    last = idle_reference_timestamp(rows, None)
    assert last is not None
    agent = _idle_agent(sid, idle_after=seconds)
    agent._last_activity_ts = last
    assert idle_admitted(agent, rows)
    return agent


def _create(authority, path, request_id='restart-test', *, source='gui', history=BIG_HISTORY, model='m'):
    actor = AuthorityConnection(authority, object(), {'user_id': 'owner'}).actor
    ref = create_local_session(authority, actor, {
        'request_id': request_id, 'source': source, 'cwd': str(path), 'model': model, 'toolsets': [],
    })
    seed_messages(authority.persistence, ref.session_id, *history)
    return ref.session_id


@pytest.fixture(autouse=True)
def local_profile(tmp_path, monkeypatch):
    from gateway import run

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = {
        'platform_toolsets': {'cli': []},
        'compression': {'enabled': True, 'idle_compact_after_seconds': 120},
    }
    monkeypatch.setattr(run, '_load_gateway_config', lambda *args: config)
    return config['compression']


@pytest.fixture(autouse=True)
def probe(monkeypatch):
    # Exercise the real manual pipeline without a provider, real agent or model call.
    from agent.compaction.modes import manual
    from gateway.run import GatewayRunner

    log = SimpleNamespace(built=[], closed=[], calls=[], modes={}, during_build=None,
                          compress_now=manual.compress_now)

    def runtime(*, source, session_key):
        mode = log.modes.get(source.chat_id, 'chat_completions')
        return 'm', {'api_key': object() if mode else None, 'api_mode': mode}

    async def build(target, model, kwargs):
        log.built.append(target)
        agent = _idle_agent(target, idle_after=0)
        if log.during_build:
            log.during_build(agent)
        return agent

    async def cleanup(agent, **kwargs):
        log.closed.append(agent.session_id)

    def record(agent, messages, request, **kwargs):
        log.calls.append((agent.session_id, kwargs['trigger']))
        return SimpleNamespace(status='nothing_to_do')

    monkeypatch.setattr(GatewayRunner, '_resolve_session_agent_runtime', staticmethod(runtime))
    monkeypatch.setattr(GatewayRunner, '_resolve_session_reasoning_config', staticmethod(lambda **kw: None))
    monkeypatch.setattr(GatewayRunner, '_build_manual_compression_agent', staticmethod(build))
    monkeypatch.setattr(GatewayRunner, '_cleanup_agent_resources_off_loop', staticmethod(cleanup))
    monkeypatch.setattr(manual, 'compress_now', record)
    return log


@pytest.fixture
def calls(probe):
    return probe.calls


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['warm-control', 'cold-restart', 'already-attempted'])
async def test_open_local_chat_due_before_the_next_message(tmp_path, calls, case):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
        if case == 'already-attempted':
            route = first.sessions[sid].route
            first.runner._agent_cache[route] = (_reference_agent(first, sid), 'sig')
            await _scan(first.runner)
            assert calls == [(sid, 'idle')]
    finally:
        first.persistence.close()

    for instance in ('after', 'again'):
        restored = await _boot(tmp_path, instance)
        try:
            runner = restored.runner
            agent = _reference_agent(restored, sid)
            if case == 'warm-control' and instance == 'after':
                runner._agent_cache[restored.sessions[sid].route] = (agent, 'sig')
            await _scan(runner)
            await _scan(runner)
            assert calls == [(sid, 'idle')]
        finally:
            restored.persistence.close()


@pytest.mark.asyncio
async def test_recovery_is_paced_and_has_a_total_budget(tmp_path, calls):
    first = await _boot(tmp_path, 'before')
    try:
        ids = {_create(first, tmp_path, f'chat-{i}') for i in range(5)}
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        for _ in range(7):
            previous = len(calls)
            await _scan(restored.runner)
            assert len(calls) - previous <= 1
        assert len(calls) == len(set(calls)) == 3
        assert {sid for sid, _ in calls} <= ids
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_no_sweep_of_unrelated_or_unready_chats(tmp_path, calls):
    first = await _boot(tmp_path, 'before')
    try:
        _create(first, tmp_path, 'one-off', source='oneshot')
        _create(first, tmp_path, 'stale', history=[dict(m, timestamp=time.time() - 3 * 86400) for m in BIG_HISTORY])
        _create(first, tmp_path, 'recent', history=[dict(m, timestamp=time.time()) for m in BIG_HISTORY])
        off = _create(first, tmp_path, 'disabled')
        allowed = _create(first, tmp_path, 'eligible')
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        runner = restored.runner
        runner.config = GatewayConfig.from_dict({'platforms': {'local': {'enabled': True, 'channel_overrides': {
            off: {'idle_compact_after_seconds': 0},
        }}}})
        _create(restored, tmp_path, 'created-after-boot')
        for _ in range(8):
            await _scan(runner)
        assert calls == [(allowed, 'idle')]
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['eligible', 'queued-during-build', 'below-floor', 'native-checkpoint',
                                  'codex_app_server', 'missing-key', 'changed-target', 'disabled-during-build',
                                  'buffered-before-executor', 'disabled-before-executor', 'closed-before-executor',
                                  'queued-before-executor', 'unreadable-marker'])
async def test_cold_dispatch_rechecks_real_admission_before_summarizing(tmp_path, probe, case, caplog, local_profile, monkeypatch):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        store = restored.persistence
        if case in ('codex_app_server', 'missing-key'):
            probe.modes[sid] = 'codex_app_server' if case == 'codex_app_server' else None

        def intervene(agent):
            if case == 'queued-during-build':
                store.admissions.admit(epoch=restored.epoch, principal_id='owner', session_id=sid,
                                       request_id='interrupt', payload={'text': 'new turn'})
            if case == 'below-floor':
                agent.context_compressor.threshold_tokens = 10_000_000
            if case == 'native-checkpoint':
                agent.context_compressor.awaiting_real_usage_after_compression = True
            if case == 'changed-target':
                store.sessions.delete(sid, media_root=str(tmp_path))
            if case == 'disabled-during-build':
                local_profile['enabled'] = False

        if case.endswith('-before-executor'):
            runner = restored.runner
            live = restored.sessions[sid]
            adapter = runner._adapter_for_source(live.source)
            execute = runner._run_in_executor_with_context

            async def intercept(func, *args):
                if case == 'disabled-before-executor':
                    local_profile['enabled'] = False
                elif case == 'closed-before-executor':
                    store.runtime.store_viewer_close(restored.epoch, session_id=sid, record='closing')
                elif case == 'queued-before-executor':
                    store.admissions.admit(epoch=restored.epoch, principal_id='owner', session_id=sid,
                                           request_id='interrupt', payload={'text': 'new turn'})
                else:
                    adapter._pending_messages = {live.route: object()}
                return await execute(func, *args)

            runner._run_in_executor_with_context = intercept
        probe.during_build = intervene
        with caplog.at_level(logging.DEBUG, logger='gateway.run_watchers'), monkeypatch.context() as patch:
            if case == 'unreadable-marker':
                from persistence.core.errors import AuthorityRefusal

                def unreadable(key):
                    raise AuthorityRefusal('storage_unavailable')

                patch.setattr(type(store.state_meta), 'get', staticmethod(unreadable))
            await _scan(restored.runner)
        assert probe.built == probe.closed == ([] if case in ('codex_app_server', 'missing-key', 'unreadable-marker') else [sid])
        assert probe.calls == ([(sid, 'idle')] if case == 'eligible' else [])
        assert 'Cache-expiry compaction failed' not in caplog.text
        if case != 'eligible':
            assert not [r for r in caplog.records if 'Background idle compaction' in r.message and r.levelno >= logging.INFO]
            _assert_unmarked(store, sid)
        if case == 'queued-during-build':
            assert store.admissions.ledger_busy(sid, sid)
        if case == 'buffered-before-executor':
            assert live.route in adapter._pending_messages
        assert not restored.sessions[sid].claim_gate.locked()
    finally:
        restored.persistence.close()


def _assert_unmarked(store, sid):
    assert store.state_meta.get('gateway.idle.v1.' + sid) is None


def _history(age, rows=BIG_HISTORY):
    stamp = time.time() - age
    return [dict(m, timestamp=stamp) for m in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['small', 'codex', 'missing', 'native', 'protected'])
async def test_rejected_candidates_cannot_starve_a_later_chat(tmp_path, probe, kind):
    first = await _boot(tmp_path, 'before')
    try:
        rows = SMALL_HISTORY if kind == 'small' else BIG_HISTORY
        skipped = [_create(first, tmp_path, f'first-{i}', history=_history(300 + i, rows)) for i in range(3)]
        large = _create(first, tmp_path, 'large', history=_history(500))
        if kind in ('codex', 'missing'):
            probe.modes.update(dict.fromkeys(skipped, 'codex_app_server' if kind == 'codex' else None))
        if kind == 'protected':
            def protect(agent):
                agent.context_compressor.has_content_to_compress = lambda rows: agent.session_id not in skipped
            probe.during_build = protect
        if kind == 'native':
            def latch(agent):
                agent.context_compressor.awaiting_real_usage_after_compression = agent.session_id in skipped
            probe.during_build = latch
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        for _ in range(6):
            await _scan(restored.runner)
        assert probe.calls == [(large, 'idle')]
        assert restored.idle_recovery.attempts == 1
        assert probe.closed == probe.built
        if kind in ('codex', 'missing'):
            assert probe.built == [large]
        for sid in skipped:
            _assert_unmarked(restored.persistence, sid)
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_channel_off_before_sample_and_most_recent_first(tmp_path, calls):
    first = await _boot(tmp_path, 'before')
    try:
        ids = sorted(_create(first, tmp_path, f'chat-{i}', history=()) for i in range(35))
        for i, sid in enumerate(ids):
            seed_messages(first.persistence, sid, *_history(900 - i))
    finally:
        first.persistence.close()
    config = GatewayConfig.from_dict({'platforms': {'local': {'enabled': True, 'channel_overrides': {
        sid: {'idle_compact_after_seconds': 0} for sid in ids[:32]
    }}}})
    restored = await _boot(tmp_path, 'after', config=config)
    try:
        for _ in range(3):
            await _scan(restored.runner)
        assert calls == [(sid, 'idle') for sid in reversed(ids[32:])]
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('enabled', [False, True])
async def test_recovery_reads_current_not_launch_compression_policy(tmp_path, local_profile, enabled, probe):
    local_profile['idle_compact_after_seconds'] = 0 if enabled else 120
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
    finally:
        first.persistence.close()
    local_profile.update(enabled=enabled, idle_compact_after_seconds=120)
    restored = await _boot(tmp_path, 'after')
    try:
        await _scan(restored.runner)
        assert probe.calls == ([(sid, 'idle')] if enabled else [])
        if not enabled:
            assert not probe.built
            _assert_unmarked(restored.persistence, sid)
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_not_due_does_not_reopen_the_route_every_tick(tmp_path, monkeypatch, calls):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path, history=_history(30))
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        runner = restored.runner
        reads = []
        lookup = runner._cache_expiry_route

        def count(route):
            reads.append(route)
            return lookup(route)

        monkeypatch.setattr(runner, '_cache_expiry_route', count)
        for _ in range(4):
            await _scan(runner)
        assert not calls and len(reads) <= 1
        now = time.time()
        monkeypatch.setattr(time, 'time', lambda: now + 121)
        await _scan(runner)
        assert calls == [(sid, 'idle')]
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('trigger', ['cache_expiry', None, 'idle'])
async def test_in_place_summary_is_not_a_new_user_turn(tmp_path, monkeypatch, probe, trigger):
    from agent.compaction.modes import manual
    from persistence.conversation.messages import NewMessage

    first = await _boot(tmp_path, 'before')
    try:
        rows = _history(900)
        rows[-1]['timestamp'] += 10  # Final assistant row, later than the last real user.
        sid = _create(first, tmp_path, history=rows)
        runner = first.runner
        route = first.sessions[sid].route
        entry = runner.session_store.lookup_by_session_key(route)
        summary = NewMessage(role='user', content='summary ' * 2500, compressed_summary=True,
                             timestamp=rows[-1]['timestamp'])
        original = manual.compress_now

        def compact(agent, messages, request, **kwargs):
            assert kwargs['trigger'] == trigger
            replacement = [NewMessage(**row) for row in rows[:4]] + [summary, NewMessage(**rows[-1])]
            first.persistence.messages.compact(sid, replacement)
            agent._last_compaction_in_place = True
            return SimpleNamespace(status='compressed', committed=True,
                                   summary={'headline': 'ok', 'token_line': 'offline', 'note': None},
                                   after_messages=runner.session_store.load_transcript(sid))

        monkeypatch.setattr(manual, 'compress_now', compact)
        outcome = await runner._run_manual_compression_outcome(entry.origin, entry, rows, manual.CompressRequest(),
                                                              trigger=trigger, session_agent=_idle_agent(sid))
        assert outcome.status == 'compressed'
        persisted = runner.session_store.load_transcript(sid)
        assert any(row.get('_compressed_summary') and row['role'] == 'user' for row in persisted)
        monkeypatch.setattr(manual, 'compress_now', original)
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        await _scan(restored.runner)
        assert not probe.calls
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['reset', 'compression'])
async def test_owner_routes_to_the_current_transcript(tmp_path, calls, kind):
    from gateway.session_contract import SessionRef
    from gateway.session_mutations import mutate_session
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path, history=_history(1500))
        if kind == 'reset':
            actor = AuthorityConnection(first, object(), {'user_id': 'owner'}).actor
            row = session_row(first.persistence, sid)
            result = await mutate_session(first, actor, SessionRef(first.profile_id, sid), dict(
                session_id=sid, request_id='new', expected_revision=row['runtime_revision'],
                expected_generation=row['runtime_generation'], operation='reset', payload={}))
            target = result['target_session_id']
            for live in list(first.sessions.values()):
                if live.task is not None:
                    await live.task
        else:
            target = sid + '-child'
            first.persistence.lineage.publish_compression_child(sid, CompressionChild(target, 'gui'), [
                NewMessage(role='user', content='summary', timestamp=time.time() - 1200, compressed_summary=True),
                NewMessage(role='assistant', content='context', timestamp=time.time() - 1200),
            ], require_compression_lease=False)
            assert first.runner.session_store.advance_compression_session(first.sessions[sid].route, sid, target)
        assert target != sid
        seed_messages(first.persistence, target, *_history(500))
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        assert restored.persistence.bindings.receipt(sid).current_target == target
        await _scan(restored.runner)
        assert calls == [(target, 'idle')]
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_refusal_latch_is_fenced_and_retires_with_its_target(tmp_path, calls):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        store = restored.persistence
        await _scan(restored.runner)
        assert calls == [(sid, 'idle')]
        assert store.state_meta.get('gateway.idle.v1.' + sid)
        assert sid in store.sessions.delete(sid, media_root=str(tmp_path))
        _assert_unmarked(store, sid)
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['stale-epoch', 'corrupt-marker'])
async def test_stale_owner_or_unreadable_latch_fails_closed(tmp_path, caplog, fault, calls):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
        if fault == 'corrupt-marker':
            first.persistence.state_meta.set('gateway.idle.v1.' + sid, 'broken')
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        if fault == 'stale-epoch':
            restored.persistence.runtime.begin_epoch(instance_id='replacement')
        await _scan(restored.runner)
        assert not calls
        assert 'Cache-expiry compaction failed' not in caplog.text
        if fault == 'stale-epoch':
            _assert_unmarked(restored.persistence, sid)
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('disabled', [True, False])
async def test_multiplex_recovery_does_not_spend_another_profiles_budget(tmp_path, monkeypatch, calls, disabled):
    from gateway.run_runtime import initialize_gateway_runtime, _retire_profile_authority, serve_profile_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import owner_scope
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

    root, homes = _reserve_homes(tmp_path, monkeypatch, names=('beta',))
    process_ownership.reserve([home for _, home in homes])
    runner = _runner(root, homes)
    try:
        await initialize_gateway_runtime(runner)
        first = runner.session_authorities.launch
        with owner_scope(first):
            for i in range(32 if disabled else 4):
                _create(first, root, f'default-{i}', source='oneshot' if disabled else 'gui')
        beta = homes[1][1]
        secondary = runner.session_authorities.for_home(beta)
        with owner_scope(secondary):
            sid = _create(secondary, beta, 'secondary')
        runner.session_store.close_all_db_handles()
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        if disabled:
            assert await _retire_profile_authority(runner.session_authorities.for_home(beta))
            runner.session_authorities.remove(beta)
            await serve_profile_runtime(runner, 'beta', beta)
        for _ in range(2):
            await _scan(runner)
        assert (sid, 'idle') in calls
        for _ in range(4):
            await _scan(runner)
        assert len(calls) == (1 if disabled else 4)
        _assert_unmarked(runner.session_authorities.launch.persistence, sid)
    finally:
        for authority in list(runner.session_authorities):
            await _retire_profile_authority(authority)
        runner.session_store.close_all_db_handles()
        for _, home in homes:
            process_ownership.release(home)


@pytest.mark.asyncio
async def test_hot_jobs_take_precedence_and_another_human_turn_rearms(tmp_path, calls):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path, history=_history(1200))
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        runner = restored.runner
        slots = runner._cache_expiry_slots = asyncio.Semaphore(1)
        async with slots:
            await runner._compact_idle_sessions_before_cache_expiry()
            blocked_jobs = set(runner._cache_expiry_jobs)
        await asyncio.gather(*getattr(runner, '_background_tasks', ()))
        assert not blocked_jobs and not calls
        await _scan(runner)
        assert calls == [(sid, 'idle')]
        seed_messages(restored.persistence, sid, *_history(600, SMALL_HISTORY))
    finally:
        restored.persistence.close()
    again = await _boot(tmp_path, 'again')
    try:
        await _scan(again.runner)
        assert calls == [(sid, 'idle'), (sid, 'idle')]
    finally:
        again.persistence.close()


@pytest.mark.asyncio
async def test_restored_carry_over_does_not_buy_a_second_summary(tmp_path, probe):
    # No dispatch marker: this archive was made by an older gateway, outside the idle path.
    from persistence.conversation.messages import NewMessage

    first = await _boot(tmp_path, 'before')
    try:
        rows = _history(600)
        sid = _create(first, tmp_path, history=rows)
        replacement = [NewMessage(role='user', content='older summary', compressed_summary=True,
                                  timestamp=time.time() - 800),
                       *[NewMessage(**row) for row in rows[-9:]]]
        first.persistence.messages.compact(sid, replacement, carried_tail_count=9)
        _assert_unmarked(first.persistence, sid)
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        await _scan(restored.runner)
        assert not probe.calls
        _assert_unmarked(restored.persistence, sid)
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_recovered_summary_survives_another_restart(tmp_path, probe, monkeypatch, caplog):
    from agent.compaction.modes import manual
    from persistence.conversation.messages import NewMessage

    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
    finally:
        first.persistence.close()

    restored = await _boot(tmp_path, 'after')
    try:
        # Keep compress_now, the gateway commit path and SQLite real. Supply a deterministic
        # in-place rewrite at the point where the agent would call the summary model.
        def configure(agent):
            def summarize(messages, system_message, **kwargs):
                assert kwargs['trigger'] == 'idle' and not kwargs['force']
                assert restored.sessions[sid].claim_gate.locked()
                stamp = messages[-1]['timestamp']
                summary = NewMessage(role='user', content='offline summary', timestamp=stamp, compressed_summary=True)
                restored.persistence.messages.compact(sid, [summary])
                agent._last_compaction_in_place = True
                return [{'role': 'user', 'content': summary.content, '_compressed_summary': True}], ''

            agent._compress_context = summarize

        probe.during_build = configure
        monkeypatch.setattr(manual, 'compress_now', probe.compress_now)
        await _scan(restored.runner)
        assert probe.built == probe.closed == [sid]
        assert restored.sessions[sid].compression_count == 1
        assert not restored.sessions[sid].claim_gate.locked()
        assert 'Cache-expiry compaction failed' not in caplog.text
    finally:
        restored.persistence.close()

    again = await _boot(tmp_path, 'again')
    try:
        rows = again.runner.session_store.load_transcript(sid)
        assert len(rows) == 1 and rows[0]['_compressed_summary'] and rows[0]['content'] == 'offline summary'
        await _scan(again.runner)
        assert probe.built == [sid]
    finally:
        again.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('warm', [True, False])
@pytest.mark.parametrize('change', ['prune', 'undo'])
async def test_unrelated_archived_rows_do_not_block_idle(tmp_path, calls, warm, change):
    from dataclasses import replace
    from persistence.conversation.messages import HeldMessage, NewMessage, PrunedRowChange

    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path, history=_history(7500))
        messages = first.persistence.messages
        stamp = time.time() - 7200
        call = {'id': 'call-1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}
        messages.append(sid, NewMessage(role='user', content='run it', timestamp=stamp))
        messages.append(sid, NewMessage(role='assistant', content='', tool_calls=(call,), timestamp=stamp + 1))
        tool = NewMessage(role='tool', content='output', tool_call_id='call-1', tool_name='terminal', timestamp=stamp + 2)
        row_id = messages.append(sid, tool)
        messages.append(sid, NewMessage(role='assistant', content='done', timestamp=stamp + 3))
        if change == 'prune':
            held = HeldMessage(role='tool', content=tool.content, tool_call_id='call-1', row_id=row_id, persisted=True)
            rewrite = PrunedRowChange(held, replace(tool, content='[pruned]'), tool)
            assert messages.rewrite_pruned_rows(sid, [rewrite]).rewritten == 1
        else:
            messages.append(sid, NewMessage(role='user', content='undo me', timestamp=stamp + 4))
            messages.append(sid, NewMessage(role='assistant', content='ok', timestamp=stamp + 5))
            messages.rewind_user_turn(sid, -1)
        if warm:
            first.runner._agent_cache[first.sessions[sid].route] = (_idle_agent(sid, idle_for=7200), 'sig')
            await _scan(first.runner)
            assert calls == [(sid, 'idle')]
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        await _scan(restored.runner)
        assert calls == [(sid, 'idle')]
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('during_wait', [False, True])
async def test_longer_idle_delay_preserves_candidate(tmp_path, calls, local_profile, monkeypatch, during_wait):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path, history=_history(600))
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        runner = restored.runner
        if during_wait:
            execute = runner._run_in_executor_with_context

            async def delayed(fn, *args):
                local_profile['idle_compact_after_seconds'] = 1200
                return await execute(fn, *args)

            monkeypatch.setattr(runner, '_run_in_executor_with_context', delayed)
        else:
            local_profile['idle_compact_after_seconds'] = 1200
        await _scan(runner)
        assert not calls
        _assert_unmarked(restored.persistence, sid)
        assert len(restored.idle_recovery.queue) == 1
        later = time.time() + 900
        monkeypatch.setattr(time, 'time', lambda: later)
        await _scan(runner)
        await _scan(runner)
        assert calls == [(sid, 'idle')]
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_invisible_chats_do_not_displace_visible_chats_at_restart(tmp_path, probe, monkeypatch):
    from gateway import run_watchers_idle

    # Fill both the sample and the dispatch budget with newer, ineligible chats.
    monkeypatch.setattr(run_watchers_idle, '_SAMPLE', 3)
    first = await _boot(tmp_path, 'before')
    try:
        skipped = [_create(first, tmp_path, f'skip-{i}', history=_history(300 + i * 30)) for i in range(3)]
        visible = _create(first, tmp_path, 'visible', history=_history(600))
        sessions = first.persistence.sessions
        sessions.set_archived(skipped[0], True)
        sessions.set_hidden(skipped[1], True)
        sessions.set_archived(skipped[2], True)
    finally:
        first.persistence.close()

    restored = await _boot(tmp_path, 'after')
    try:
        for _ in range(5):
            await _scan(restored.runner)
        assert probe.calls == [(visible, 'idle')]
        assert probe.built == [visible]
        assert restored.idle_recovery.attempts == 1
        for sid in skipped:
            _assert_unmarked(restored.persistence, sid)
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('flag', ['archived', 'hidden'])
@pytest.mark.parametrize('when', ['queued', 'building', 'before-claim'])
async def test_visibility_change_cancels_recovery(tmp_path, probe, flag, when, caplog):
    first = await _boot(tmp_path, 'before')
    try:
        sid = _create(first, tmp_path)
    finally:
        first.persistence.close()
    restored = await _boot(tmp_path, 'after')
    try:
        store = restored.persistence
        change = store.sessions.set_archived if flag == 'archived' else store.sessions.set_hidden

        def window(rows):
            # The executor checked admission, but the attempt has not yet been recorded.
            change(sid, True)
            return True

        def intervene(agent):
            if when == 'building':
                change(sid, True)
            else:
                agent.context_compressor.has_content_to_compress = window

        if when == 'queued':
            change(sid, True)
        else:
            probe.during_build = intervene
        await _scan(restored.runner)
        assert getattr(store.sessions.get(sid), flag)
        assert probe.built == probe.closed == ([] if when == 'queued' else [sid])
        assert not probe.calls
        assert restored.idle_recovery.attempts == 0
        _assert_unmarked(store, sid)
        assert 'Cache-expiry compaction failed' not in caplog.text
    finally:
        restored.persistence.close()


@pytest.mark.asyncio
async def test_large_default_context_pin_does_not_reject_small_session_model(tmp_path, probe, monkeypatch):
    from agent.agent_init import _scope_context_length_to_default_runtime
    from agent.compaction.context_compressor import ContextCompressor
    from gateway import run
    from gateway.run import GatewayRunner

    config = {
        'model': {'default': 'large-default-model', 'context_length': 1_000_000},
        'platform_toolsets': {'cli': []},
        'compression': {'enabled': True, 'idle_compact_after_seconds': 120},
    }
    monkeypatch.setattr(run, '_load_gateway_config', lambda *args: config)

    first = await _boot(tmp_path, 'before')
    try:
        default_sid = _create(first, tmp_path, 'default-chat', history=_history(300), model='large-default-model')
        small_sid = _create(first, tmp_path, 'small-chat', history=_history(600), model='small-session-model')
    finally:
        first.persistence.close()

    restored = await _boot(tmp_path, 'after')
    try:
        built_models = []

        def resolve_policy_runtime(*, source, session_key):
            policy = policy_for_source(restored.runner, source)
            assert policy is not None
            return policy.model, {'api_key': object(), 'api_mode': 'chat_completions'}

        async def build_for_model(target, model, kwargs):
            probe.built.append(target)
            built_models.append((target, model))
            scoped_pin = _scope_context_length_to_default_runtime(
                SimpleNamespace(model=model, provider='openai', base_url=None),
                config, config['model'], [], config['model']['context_length'], None,
            )
            window = scoped_pin if scoped_pin is not None else 8_192
            agent = _idle_agent(target, idle_after=0)
            agent.context_compressor = ContextCompressor(model=model, config_context_length=window, quiet_mode=True)
            return agent

        monkeypatch.setattr(GatewayRunner, '_resolve_session_agent_runtime', staticmethod(resolve_policy_runtime))
        monkeypatch.setattr(GatewayRunner, '_build_manual_compression_agent', staticmethod(build_for_model))

        for _ in range(3):
            await _scan(restored.runner)

        assert built_models == [(default_sid, 'large-default-model'), (small_sid, 'small-session-model')]
        assert probe.closed == [default_sid, small_sid]
        assert probe.calls == [(small_sid, 'idle')]
        assert restored.idle_recovery.attempts == 1
        _assert_unmarked(restored.persistence, default_sid)
        assert restored.persistence.state_meta.get('gateway.idle.v1.' + small_sid)
    finally:
        restored.persistence.close()
