"""``session.usage`` / ``session.stats``: the session-cumulative counters main's HermesCLI read off its
in-process agent (status bar, /usage, exit summary), published from the gateway (wave A2, CALLMAP W3)."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from gateway.config import Platform

FIELDS = {'input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens', 'prompt_tokens',
          'completion_tokens', 'total_tokens', 'reasoning_tokens', 'api_calls', 'last_prompt_tokens',
          'context_tokens', 'context_length', 'config_context_length', 'context_source', 'compression_count',
          'avg_latency_s', 'tokens_per_s', 'last_turn_tokens', 'rate_limit', 'active_subagents', 'model',
          'provider', 'fallback_model'}


def _agent():
    compressor = SimpleNamespace(last_prompt_tokens=900, context_length=128000, _config_context_length=128000,
                                 compression_count=1)
    return SimpleNamespace(
        model='fake-model', provider='custom', session_id='sid',
        session_input_tokens=100, session_output_tokens=40, session_cache_read_tokens=10,
        session_cache_write_tokens=5, session_prompt_tokens=115, session_completion_tokens=40,
        session_total_tokens=155, session_reasoning_tokens=3, session_api_calls=2,
        context_compressor=compressor, _api_latency_history=deque([1.0, 3.0]),
        _api_output_history=deque([10, 30]), get_rate_limit_state=lambda: None,
        _session_messages=[], _turn_base_usage_anchor=None)


def test_usage_stats_is_exactly_the_frozen_field_list():
    from gateway.session_usage import usage_stats
    stats = usage_stats(_agent())
    assert set(stats) == FIELDS
    assert stats['input_tokens'] == 100 and stats['api_calls'] == 2 and stats['total_tokens'] == 155
    assert stats['avg_latency_s'] == 2.0 and stats['tokens_per_s'] == 10.0
    assert stats['context_length'] == 128000 and stats['compression_count'] == 1
    assert stats['rate_limit'] is None and stats['fallback_model'] is None
    from tui_gateway.contracts.registry import EVENTS
    EVENTS['session.usage'].payload.model_validate(stats)


def _turn(platform, published, agent):
    from gateway.run_turn_runner import TurnRunner
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(source=SimpleNamespace(platform=platform, chat_id='chat'), _step_callback_sync=None,
                                _run_still_current=lambda: True, agent_holder=[agent],
                                _hooks_ref=SimpleNamespace(loaded_hooks=[]))
    turn._runner = SimpleNamespace()
    turn._approval_owner = (SimpleNamespace(sessions={'s': SimpleNamespace()}), 's', 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True
    return turn


@pytest.mark.parametrize('platform', [Platform.LOCAL, Platform.TELEGRAM])
def test_each_api_step_publishes_usage_only_for_local_viewers(platform):
    published = []
    turn = _turn(platform, published, _agent())
    turn._step_callback_sync(2, [])
    kinds = [kind for kind, _ in published]
    if platform == Platform.LOCAL:
        from gateway.session_usage import usage_stats
        from tui_gateway.contracts.registry import EVENTS
        frame = next(payload for kind, payload in published if kind == 'session.usage')
        # One frame, both views: the loose counters the classic CLI / TUI mirror reads, and the TUI
        # view the Desktop status bar reads (without it its meters sit at the empty placeholder).
        assert {key: value for key, value in frame.items() if key != 'usage'} == usage_stats(_agent())
        assert frame['api_calls'] == 2
        assert frame['usage']['calls'] == 2 and frame['usage']['avg_tps'] == 10.0
        EVENTS['session.usage'].payload.model_validate(frame)
    else:
        assert 'session.usage' not in kinds


@pytest.mark.asyncio
async def test_session_stats_returns_the_same_dict(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_surface_admission import _authority
    from tui_gateway.contracts.registry import CANONICAL_METHODS

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    agent = _agent()
    authority.runner._cached_agent_for = lambda route: agent
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        reply = await connection.dispatch({'id': 2, 'method': 'session.stats', 'params': {'session_id': 's'}})
        assert 'result' in reply, reply
        from gateway.session_usage import usage_stats
        assert reply['result'] == usage_stats(agent)
        CANONICAL_METHODS['session.stats'].result.model_validate(reply['result'])
    finally:
        await connection.close()


def test_completion_carries_main_tui_usage_from_the_turn_end_stats():
    """``message.complete.usage`` on a local-viewer turn is main's TUI ``Usage`` (``_get_usage``):
    context used/max/percent, ◷ latency, t/s, compressions — what the status bar paints."""
    from gateway.session_settlement_recovery import completion_payload
    from gateway.session_usage import usage_stats
    from tui_gateway.contracts.registry import EVENTS
    row = {'admission_id': 'a1', 'request_id': 'r1'}
    captured = {'result': {'final_response': 'hi'}, 'session_usage': usage_stats(_agent())}
    complete = completion_payload(row, {'outcome': 'completed'}, 'hi', captured)
    usage = complete['usage']
    assert usage['context_used'] == 900 and usage['context_max'] == 128000 and usage['context_percent'] == 1
    assert usage['avg_latency_s'] == 2.0 and usage['avg_tps'] == 10.0 and usage['compressions'] == 1
    assert (usage['input'], usage['output'], usage['total'], usage['calls']) == (100, 40, 155, 2)
    assert usage['cache_hit_pct'] == 9 and usage['model'] == 'fake-model'
    EVENTS['message.complete'].payload.model_validate({'text': 'hi', 'usage': usage})
    # No turn-end stats (messaging turns, recovered results): no usage key, as before.
    assert 'usage' not in completion_payload(row, {'outcome': 'completed'}, 'hi', {'result': {}})


def test_local_viewer_turn_end_records_stats_for_the_completion():
    from gateway.session_results import execution_result
    from gateway.session_usage import publish_usage
    published = []
    turn = _turn(Platform.LOCAL, published, _agent())
    captured = {}
    token = execution_result.set(captured)
    try:
        publish_usage(turn, _agent(), record=True)
    finally:
        execution_result.reset(token)
    frame = published[-1][1]
    # The captured stats stay the loose counters (``completion_payload`` maps them with
    # ``tui_usage`` for ``message.complete``); only the published frame carries both views.
    assert captured['session_usage'] == {key: value for key, value in frame.items() if key != 'usage'}
    assert 'usage' in frame


def test_usage_frame_carries_the_tui_view_the_desktop_status_bar_reads():
    """The Desktop status bar reads only ``payload.usage`` (``lib/statusbar.tsx``): a frame carrying
    the session-cumulative counters alone leaves its context / cache-hit / tokens-per-second meters
    at the empty placeholder for the whole turn, because the embedded backend's tick
    (``server._start_usage_ticker``) is the only producer of the nested view."""
    from gateway.session_usage import usage_frame, usage_stats
    from tui_gateway.contracts.registry import EVENTS
    frame = usage_frame(usage_stats(_agent()))
    EVENTS['session.usage'].payload.model_validate(frame)
    # The classic CLI / TUI mirror (``hermes_cli.gateway_agent.apply_session_usage``) reads these.
    assert frame['tokens_per_s'] == 10.0 and frame['context_length'] == 128000
    # The Desktop status bar reads these: context bar, cache-hit rate, throughput.
    usage = frame['usage']
    assert usage['context_used'] == 900 and usage['context_max'] == 128000 and usage['context_percent'] == 1
    assert usage['avg_tps'] == 10.0 and usage['cache_hit_pct'] == 9 and usage['compressions'] == 1


def _parity_agents():
    yield pytest.param(_agent(), id='steady')
    # A compressor that does not know its window yet: the ticker still reports its compactions.
    unsized = _agent()
    unsized.context_compressor.context_length = 0
    yield pytest.param(unsized, id='unsized-compressor')
    # Nothing measured yet: no context, cache, latency or throughput figures, never zeros.
    yield pytest.param(SimpleNamespace(model='fake-model', session_api_calls=0, context_compressor=None,
                                       get_rate_limit_state=lambda: None), id='fresh')


@pytest.mark.parametrize('agent', list(_parity_agents()))
def test_published_usage_view_matches_the_embedded_ticker(agent):
    """An older Desktop bundle reads only ``payload.usage`` off ``session.usage``, as the embedded
    backend's ticker sends it (``{'usage': server._get_usage(agent)}``). The gateway frame's nested
    view is that same object, computed from the same agent."""
    from gateway.session_usage import publish_usage
    from tui_gateway.server import _get_usage
    published = []
    publish_usage(_turn(Platform.LOCAL, published, agent), agent)
    kind, frame = published[-1]
    assert kind == 'session.usage'
    assert frame['usage'] == _get_usage(agent)


def test_a_window_plans_gauge_rides_the_canonical_usage_feed():
    """The Desktop status bar's plan allowance reads ``usage.plan_gauge``; a normal local session's
    ticks and turn-end usage come from the gateway (``usage_frame`` / ``tui_usage``), not ``_get_usage``."""
    from agent.credits_tracker import CreditsState
    from agent.usage_gauges import WindowGauge
    from gateway.session_usage import publish_usage, tui_usage, usage_stats
    from tui_gateway.contracts.registry import CANONICAL_METHODS, EVENTS
    from tui_gateway.server import _get_usage

    day = WindowGauge(id='day', scope='all', label='today', used_bp=4_200, resets_at_ms=4_000_000_000_000)
    agent = _agent()
    agent._credits_state = CreditsState(denominator_kind='usage_window', gauges=(day,))
    published = []
    publish_usage(_turn(Platform.LOCAL, published, agent), agent)
    frame = published[-1][1]
    expected = {'id': 'day', 'label': 'today', 'used_bp': 4_200, 'resets_at_ms': 4_000_000_000_000}
    assert frame['usage']['plan_gauge'] == expected == _get_usage(agent)['plan_gauge']
    assert tui_usage(usage_stats(agent))['plan_gauge'] == expected  # message.complete.usage
    EVENTS['session.usage'].payload.model_validate(frame)
    CANONICAL_METHODS['session.stats'].result.model_validate(usage_stats(agent))


def test_turn_end_publishes_the_agents_banner_info():
    """Main re-emitted ``session.info`` at every turn end; the first turn's carries the built agent's
    ``system_prompt`` (the banner's ``▸ System Prompt — N chars`` row, FINDINGS row 2) and tools."""
    from gateway.session_local_inventory import publish_settled_info
    published = []
    agent = _agent()
    agent._cached_system_prompt = 'You are Hermes.' * 10
    agent.tools = [{'function': {'name': 'terminal'}}]
    turn = _turn(Platform.LOCAL, published, agent)
    turn._approval_owner = (SimpleNamespace(profile_id='p'), 's', 1)
    from gateway import session_local
    original = session_local.local_session_info
    session_local.local_session_info = lambda authority, ref: {'model': 'fake-model', 'lazy': False}
    try:
        publish_settled_info(turn, agent)
    finally:
        session_local.local_session_info = original
    kind, info = published[-1]
    assert kind == 'session.info'
    assert info['system_prompt'] == agent._cached_system_prompt
    assert info['tools'] == {'terminal': ['terminal']} and info['context_length'] == 128000
    assert info['model'] == 'fake-model'


@pytest.mark.asyncio
async def test_local_viewer_admission_settles_with_tui_usage_on_message_complete(tmp_path, monkeypatch):
    """End-to-end through ``session_ingress``: ``publish_usage(record=True)`` writes ``captured['session_usage']`` during the turn, and the admission packing carries it into ``pending_results`` so ``completion_payload`` attaches ``usage`` to ``message.complete``."""
    from gateway.session_controls import AuthorityConnection
    from gateway.session_usage import publish_usage
    from tests.gateway.test_surface_admission import _authority

    published = []
    agent = _agent()

    async def answer(event):
        turn = _turn(Platform.LOCAL, published, agent)
        publish_usage(turn, agent, record=True)
        return 'done'

    authority = await _authority(tmp_path, monkeypatch, answer)
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        reply = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'sub-1', 'text': 'hello'}})
        assert reply['result']['status'] == 'queued', reply
        await authority.sessions['s'].task
    finally:
        await connection.close()

    complete = next(f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete')
    usage = complete.get('usage')
    assert isinstance(usage, dict), complete
    assert usage['cache_hit_pct'] == 9 and usage['avg_tps'] == 10.0
    assert usage['context_used'] == 900 and usage['context_max'] == 128000 and usage['context_percent'] == 1


def test_resume_snapshot_carries_the_resident_agents_own_readouts():
    """A viewer switching to a session paints that session's cache-hit / t/s from the resume snapshot: the
    live agent's once it has called the model, else the stored row's (no t/s: latency is not stored)."""
    from gateway.session_usage import snapshot_usage
    row = {'input_tokens': 150, 'output_tokens': 40, 'cache_read_tokens': 800, 'cache_write_tokens': 50,
           'api_call_count': 3, 'model': 'm'}
    record = SimpleNamespace(as_session_row=lambda: row)
    authority = SimpleNamespace(sessions={'s': SimpleNamespace(compression_count=0)}, persistence=SimpleNamespace(
        sessions=SimpleNamespace(get=lambda sid: record if sid == 's' else None)))
    ref = SimpleNamespace(session_id='s')
    usage = snapshot_usage(authority, ref, _agent())
    assert usage['cache_hit_pct'] == 9 and usage['avg_tps'] == 10.0 and usage['calls'] == 2
    for agent in (None, SimpleNamespace(model='m', session_api_calls=0)):  # restarted gateway / unused agent
        stored = snapshot_usage(authority, ref, agent)
        assert stored['cache_hit_pct'] == 80 and stored['calls'] == 3 and 'avg_tps' not in stored
    assert snapshot_usage(authority, SimpleNamespace(session_id='gone'), None) is None
    # After a background compaction evicted the agent, a reopen shows the compacted size and its count.
    authority.persistence.lineage = SimpleNamespace(tip=lambda sid: sid)
    authority.persistence.messages = SimpleNamespace(active_watermark=lambda sid: SimpleNamespace(last_active=9))
    authority.sessions['s'] = SimpleNamespace(compression_count=3, compacted_context={'mark': ('s', 9, 3), 'stats': {
        'last_prompt_tokens': 5000, 'context_tokens': 5000, 'context_source': 'local_estimate', 'context_length': 100000}})
    reopened = snapshot_usage(authority, ref, None)
    assert (reopened['context_used'], reopened['context_estimated'], reopened['compressions']) == (5000, True, 3)


def test_a_reopened_window_plan_session_reads_the_accounts_cached_gauge(monkeypatch):
    """A resumed/idle chat has no reply headers in this gateway process yet, so its snapshot would
    otherwise omit the status bar's allowance (taking the right-click Plan usage row with it). The
    account snapshot the pickers already cached answers instead, and a passed reset does not."""
    import time

    from hermes_cli import nous_account
    from gateway.session_usage import snapshot_usage
    row = {'input_tokens': 150, 'output_tokens': 40, 'api_call_count': 3, 'model': 'm'}
    record = SimpleNamespace(as_session_row=lambda: row)
    authority = SimpleNamespace(sessions={'s': SimpleNamespace(compression_count=0)}, persistence=SimpleNamespace(
        sessions=SimpleNamespace(get=lambda sid: record if sid == 's' else None)))
    ref = SimpleNamespace(session_id='s')
    reset = int(time.time() * 1000) + 3_600_000
    gauge = {'id': 'day', 'scope': 'all', 'label': 'today', 'used_bp': 4_200, 'resets_at_ms': reset}
    monkeypatch.setattr(nous_account, 'cached_nous_portal_account_info',
                        lambda **_kw: SimpleNamespace(usage_window=SimpleNamespace(gauges=[gauge])))

    usage = snapshot_usage(authority, ref, SimpleNamespace(model='m', session_api_calls=0))

    assert usage['plan_gauge'] == {'id': 'day', 'label': 'today', 'used_bp': 4_200, 'resets_at_ms': reset}
    assert usage['calls'] == 3  # the stored counters still answer

    monkeypatch.setattr(nous_account, 'cached_nous_portal_account_info',
                        lambda **_kw: SimpleNamespace(usage_window=SimpleNamespace(
                            gauges=[{**gauge, 'resets_at_ms': 1}])))
    assert 'plan_gauge' not in snapshot_usage(authority, ref, None)

    monkeypatch.setattr(nous_account, 'cached_nous_portal_account_info', lambda **_kw: None)
    assert 'plan_gauge' not in snapshot_usage(authority, ref, None)


@pytest.mark.asyncio
async def test_a_keep_alive_between_turns_moves_every_viewers_cache_deadline(tmp_path, monkeypatch):
    """A keep-alive renews the cache with no turn running, when nothing else publishes: the session's own
    stream carries a usage frame with the renewed end, or the viewers' indicator goes cold at the old one."""
    import agent.prompt_cache_clock as clock
    from agent.prompt_cache_lifecycle.warmer import get_prompt_cache_warmer
    from agent.usage_pricing import normalize_usage
    from gateway.session_usage import idle_usage_publisher
    from tests.gateway.test_surface_admission import _authority
    from tui_gateway.contracts.registry import EVENTS

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    agent = _agent()
    agent.__dict__.update(provider='anthropic', base_url='https://api.anthropic.com', model='claude-sonnet-4-6',
                          api_mode='anthropic_messages', session_id='s', _cache_ttl='5m', _use_prompt_caching=True,
                          _session_db=None)
    request = {'messages': [{'role': 'system', 'content': [
        {'type': 'text', 'text': 'sys', 'cache_control': {'type': 'ephemeral'}}]}]}
    monkeypatch.setattr(clock.time, 'time', lambda: 1_000.0)
    clock.record_attempt_sent(agent, request)
    clock.record_cache_response(agent, normalize_usage({'input_tokens': 5, 'output_tokens': 1,
                                                        'cache_read_input_tokens': 4096}, provider='anthropic',
                                                       api_mode='anthropic_messages'),
                                model=agent.model, provider=agent.provider, base_url=agent.base_url,
                                api_mode=agent.api_mode)
    agent.prompt_cache_callback = idle_usage_publisher((authority, 's', 1), agent)
    resident = {'agent': agent}
    monkeypatch.setattr(authority, 'agent', lambda ref: resident['agent'] if ref.session_id == 's' else None)

    get_prompt_cache_warmer(agent)._announce()  # what a keep-alive's folded reply does

    usage_frames = [f['params'] for f in frames if f['params']['type'] == 'session.usage']
    frame = usage_frames[0]
    assert frame['payload']['usage']['cache_warm_until'] == 1_300.0
    assert frame['payload']['prompt_cache_warm_until'] == 1_300.0
    EVENTS['session.usage'].payload.model_validate(frame['payload'])

    # /model or /new evicted it while its refresh was on the wire: the replaced agent's window is not the session's.
    resident['agent'] = _agent()
    get_prompt_cache_warmer(agent)._announce()
    assert [f['params'] for f in frames if f['params']['type'] == 'session.usage'] == usage_frames


def test_tui_usage_reports_a_known_window_before_anything_is_counted():
    """A model switch sizes the window before a prompt lands in it (``compressor.update_model`` zeroes
    the old occupancy): the status bar gets the window alone. The occupancy is unknown, not a measured
    ``0``, so it is omitted and the bar paints ``—`` -- a fabricated zero reads as an empty window."""
    from gateway.session_usage import tui_usage
    usage = tui_usage({'model': 'switched', 'last_prompt_tokens': 0, 'context_tokens': 0,
                       'context_length': 200_000, 'context_source': 'provider_usage',
                       'compression_count': 0})
    assert usage['context_max'] == 200_000
    for key in ('context_used', 'context_percent', 'context_estimated', 'context_source'):
        assert key not in usage, key
    assert usage['compressions'] == 0
    # No window: still nothing (no fabricated max), as before.
    assert 'context_max' not in tui_usage({'last_prompt_tokens': 900, 'context_length': 0})


def _switch_authority(published, row):
    record = SimpleNamespace(as_session_row=lambda: row) if row is not None else None
    return SimpleNamespace(
        sessions={'s': SimpleNamespace(event_stream=SimpleNamespace(
            publish=lambda sid, payload, *, event_type: published.append((sid, payload, event_type))))},
        persistence=SimpleNamespace(
            sessions=SimpleNamespace(get=lambda sid: record if sid == 's' else None)))


def _local():
    return SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL))


def test_a_committed_model_switch_republishes_the_status_bar_on_the_new_window():
    """The canonical gateway has no live agent to read after a switch (the pick evicted it): the
    committed window rides a ``session.usage`` frame, with the stored counters beside it because the
    classic CLI / ACP replace their whole view from the top level (a context-only frame blanks them)."""
    from gateway.session_usage import publish_switch_usage
    from tui_gateway.contracts.registry import EVENTS
    published = []
    authority = _switch_authority(published, {'input_tokens': 150, 'output_tokens': 40,
                                              'cache_read_tokens': 800, 'cache_write_tokens': 50,
                                              'api_call_count': 3, 'model': 'switched'})
    publish_switch_usage(authority, 's', _local(), 200_000)
    sid, frame, event_type = published[-1]
    assert (sid, event_type) == ('s', 'session.usage')
    EVENTS['session.usage'].payload.model_validate(frame)
    usage = frame['usage']
    assert usage['context_max'] == 200_000
    for key in ('context_used', 'context_percent', 'context_estimated'):
        assert key not in usage, key
    assert (usage['calls'], usage['model']) == (3, 'switched')
    assert (frame['api_calls'], frame['input_tokens'], frame['prompt_tokens']) == (3, 150, 1000)
    # The tick's own window: `usageFromTick` reads the top-level counters, not the nested block.
    assert (frame['context_length'], frame['last_prompt_tokens']) == (200_000, 0)
    assert frame['prompt_cache_warm_until'] == 0.0
    assert usage['cache_warm_until'] == 0.0


def test_a_switch_to_a_route_with_no_reported_window_clears_the_stale_readout():
    """Every viewer merges shallowly (``mergeUsageStable`` / ``mergeUsage``): a frame that states no
    window must clear the context block explicitly (an omitted field would keep the previous model's)."""
    from gateway.session_usage import publish_switch_usage
    from tui_gateway.contracts.registry import EVENTS
    published = []
    authority = _switch_authority(published, {'input_tokens': 150, 'api_call_count': 3, 'model': 'm'})
    publish_switch_usage(authority, 's', _local(), None)
    frame = published[-1][1]
    EVENTS['session.usage'].payload.model_validate(frame)
    usage = frame['usage']
    assert 'context_max' not in usage and 'context_source' not in usage
    assert frame['api_calls'] == 3  # the counters survive: the switch counted nothing away
    # `usageFromTick` clears on an explicit null window; an omitted field would keep the old one.
    assert frame['context_length'] is None and frame['last_prompt_tokens'] == 0


def test_a_platform_chat_switch_publishes_no_usage_frame():
    """A platform chat has no status bar: its figures ride the turn's own replies, so the switch
    publishes nothing to its stream (the local projection owns this frame)."""
    from gateway.session_usage import publish_switch_usage
    published = []
    authority = _switch_authority(published, {'api_call_count': 3, 'model': 'm'})
    publish_switch_usage(authority, 's', SimpleNamespace(source=SimpleNamespace(
        platform=Platform.TELEGRAM)), 200_000)
    assert published == []
