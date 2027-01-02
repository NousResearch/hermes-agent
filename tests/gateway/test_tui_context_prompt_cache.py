"""An agentless ``session.context_breakdown`` (gateway restarted, agent evicted) still reports the
prompt-cache window from the session's saved clock, without a model call."""
import pytest

from tests.fixtures.storage_seed import seed_usage
from tests.gateway.test_tui_session_reads import owner as reads_owner

tui_owner = reads_owner  # the TUI-reads owner fixture, under a name the gateway conftest's `owner` does not shadow


@pytest.mark.asyncio
async def test_agentless_context_breakdown_reads_the_saved_cache_clock(tui_owner):
    owner = tui_owner
    from types import SimpleNamespace

    from agent.prompt_cache_clock import CacheEvent, event_to_json
    from gateway.session_tui_reads import _stored_id
    sid = (await owner.call('session.create', request_id='p', source='cli', cwd=str(owner.workdir)))['session_id']
    stored = _stored_id(owner.authority, SimpleNamespace(session_id=sid))
    db = owner.authority.persistence
    route = ('custom', 'http://127.0.0.1:9/v1', 'fake-model')  # the route the session row persists
    event = CacheEvent(route=route, destination=route, route_class='openrouter_claude', requested_ttl='1h',
                       sent_at=1_000.0, read_tokens=4480, write_tokens=0, tier='1h', confidence='declared',
                       reason='openrouter_honours_ttl', coverage={'1h': 4_600.0}, guaranteed_until=4_600.0,
                       estimated_until=4_600.0, session_id=stored, generation=db.usage.prompt_cache_generation(stored),
                       reported_retention='24h', last_read_tokens=4480)
    seed_usage(db, stored, cache_write_tokens=4800, api_call_count=1, prompt_cache_clock=event_to_json(event))
    result = await owner.call('session.context_breakdown', session_id=sid)
    cache = result['prompt_cache']
    assert (cache['tier'], cache['confidence'], cache['guaranteed_until']) == ('1h', 'declared', 4_600.0)

    from gateway.session_contract import SessionRef
    from gateway.session_usage import snapshot_usage
    ref = SessionRef(owner.authority.profile_id, sid)
    snapshot = snapshot_usage(owner.authority, ref, agent=None)
    assert snapshot['cache_retention_reported'] == '24h'
    assert snapshot['cache_last_read_tokens'] == 4480
    stats = await owner.call('session.stats', session_id=sid)
    assert stats['prompt_cache_retention_reported'] == '24h'
    assert stats['prompt_cache_last_read_tokens'] == 4480



@pytest.mark.asyncio
async def test_agentless_context_reports_unknown_after_a_model_switch(tui_owner, monkeypatch):
    """session.mutate switches the model with no agent resident: the saved clock was recorded on the old
    model's cache, so the agentless breakdown must report unknown (and not serve its cached payload)."""
    from types import SimpleNamespace

    from agent.prompt_cache_clock import CacheEvent, event_to_json
    from gateway.session_tui_reads import _stored_id
    from hermes_cli import model_switch
    owner = tui_owner
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model='switched', target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    owner.authority.runner._resolve_session_agent_runtime = lambda **k: ('fake-model', {})
    owner.authority.runner._evict_cached_agent = lambda route: None
    sid = (await owner.call('session.create', request_id='p', source='cli', cwd=str(owner.workdir)))['session_id']
    stored = _stored_id(owner.authority, SimpleNamespace(session_id=sid))
    db = owner.authority.persistence
    route = ('custom', 'http://127.0.0.1:9/v1', 'fake-model')
    event = CacheEvent(route=route, destination=route, route_class='anthropic_gateway', requested_ttl='5m',
                       sent_at=1_000.0, read_tokens=0, write_tokens=4800, tier='5m', confidence='declared',
                       reason='gateway_requested_5m', coverage={'5m': 1_300.0}, guaranteed_until=1_300.0,
                       estimated_until=1_300.0, session_id=stored, generation=db.usage.prompt_cache_generation(stored))
    seed_usage(db, stored, cache_write_tokens=4800, api_call_count=1, prompt_cache_clock=event_to_json(event))
    before = (await owner.call('session.context_breakdown', session_id=sid))['prompt_cache']
    assert before['confidence'] == 'declared'
    snap = db.sessions.get(stored)
    await owner.call('session.mutate', session_id=sid, request_id='switch', expected_revision=snap.runtime_revision,
                     expected_generation=snap.runtime_generation, operation='model', payload={'model': 'switched'})
    after = (await owner.call('session.context_breakdown', session_id=sid))['prompt_cache']
    assert (after['confidence'], after['reason']) == ('unknown', 'route_changed')


async def _held_miss(owner, sid, *, home=None, reads=(9000, 0)):
    """A worker's ledger for the session's current tip, held by the owner as a managed turn returns it."""
    from types import SimpleNamespace

    from agent.prompt_cache_lifecycle import miss
    from gateway.session_contract import SessionRef
    from gateway.session_tui_reads import _context_id
    tip = _context_id(owner.authority, SessionRef(owner.authority.profile_id, sid))
    # The worker runs in this test process: its own ledger must not land under the owner's key for the tip.
    worker = SimpleNamespace(session_id=f'{tip}-worker-{len(reads)}-{home}', model='fake-model')
    for read in reads:
        miss.observe_request(worker, {'model': worker.model})
        miss.observe_response(worker, SimpleNamespace(cache_reported=True, cache_read_tokens=read, prompt_tokens=10000))
    assert miss.hold_state(home or owner.authority.profile_id, (tip,), miss.export_state(worker))
    return tip


async def _agentless_views(owner, sid):
    from agent.prompt_cache_lifecycle import miss
    held = (await owner.call('session.stats', session_id=sid)).get('prompt_cache_miss')
    output = (await owner.call('slash.exec', session_id=sid, command='context'))['output']
    breakdown = await owner.call('session.context_breakdown', session_id=sid)
    line = miss.render_miss_line(held)
    return held, (line in output if line else 'prompt-cache miss' in output.lower()), breakdown.get('prompt_cache_miss'), breakdown


@pytest.mark.asyncio
async def test_agentless_context_shows_the_miss_the_owner_holds_for_the_current_tip(tui_owner, monkeypatch):
    """No agent resident: /context and the breakdown show the ledger the owner holds for the session's current tip,
    as session.stats does (no model call), also when the categories come from the breakdown cache. A rotated tip, a
    ledger held under another profile and no held ledger show nothing; a newer held ledger is never served stale."""
    from gateway import session_tui_reads
    owner = tui_owner
    sid = (await owner.call('session.create', request_id='m', source='tui', cwd=str(owner.workdir)))['session_id']
    held, slash, shown, _ = await _agentless_views(owner, sid)  # no held ledger; primes the category cache
    assert (held, slash, shown) == (None, False, None)

    await _held_miss(owner, sid, home='another-profile')
    held, slash, shown, _ = await _agentless_views(owner, sid)
    assert (held, slash, shown) == (None, False, None)

    tip = await _held_miss(owner, sid)
    held, slash, shown, first = await _agentless_views(owner, sid)
    assert (held['surprises'], slash, shown == held) == (1, True, True)

    await _held_miss(owner, sid, reads=(9000, 0, 9000, 0))  # the next managed turn publishes a newer ledger
    held, slash, shown, second = await _agentless_views(owner, sid)
    assert (held['surprises'], slash, shown == held) == (2, True, True)
    assert first['categories'] == second['categories']

    real_tip = session_tui_reads._context_id
    monkeypatch.setattr(session_tui_reads, '_context_id', lambda authority, ref: real_tip(authority, ref) + '-rotated')
    held, slash, shown, _ = await _agentless_views(owner, sid)  # compaction moved the context: the old tip's ledger is gone
    assert (held, slash, shown) == (None, False, None)
    assert tip
