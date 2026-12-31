"""``session.context_breakdown`` (Desktop context popover) and TUI ``/context`` measure the compression
tip's model history, and the popover's categories survive a session with no resident agent."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.gateway import test_tui_session_reads as reads
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session

owner = reads.owner


@pytest.mark.asyncio
async def test_context_breakdown_without_a_resident_agent_estimates_the_stored_freeze(owner, monkeypatch):
    """A session not run since the gateway started (or reaped) still gets the agent path's categories,
    from its frozen system prompt and tools[] pin, over its stored transcript."""
    from agent import system_prompt
    from agent.compaction.ui.display import compute_session_context_breakdown
    from gateway.session_tui_reads import _stored_id

    sid = (await owner.call('session.create', request_id='idle', source='tui', cwd=str(owner.workdir)))['session_id']
    db = owner.authority.persistence
    stored = _stored_id(owner.authority, SimpleNamespace(session_id=sid))
    prompt = 'You are Hermes. ' * 50 + '\n<available_skills>\n  - plan: write plans\n</available_skills>'
    tools = [{'type': 'function', 'function': {'name': 'terminal', 'parameters': {'type': 'object'}}},
             {'type': 'function', 'function': {'name': 'mcp_docs_search', 'description': 'search ' * 20}}]
    db.sessions.update_system_prompt(stored, prompt)
    db.sessions.update_tool_pin(stored, {'version': 'v', 'tools': tools})
    seed_messages(db, stored, {'role': 'user', 'content': 'hello ' * 100}, {'role': 'assistant', 'content': 'hi'})
    assert owner.authority.agent(SimpleNamespace(session_id=sid)) is None

    monkeypatch.setattr(system_prompt, 'build_system_prompt_parts', lambda a: {'stable': prompt})
    history = [m.as_openai_message() for m in db.messages.read_resume_conversations(stored).model]
    expected = compute_session_context_breakdown(SimpleNamespace(tools=tools), history)
    actual = await owner.call('session.context_breakdown', session_id=sid)
    assert actual['categories'] == expected['categories'], actual
    assert {c['id'] for c in actual['categories']} == {'system_prompt', 'tool_definitions', 'skills', 'mcp',
                                                       'conversation'}
    assert actual['estimated_total'] == expected['estimated_total']


@pytest.mark.asyncio
async def test_agentless_breakdown_refreshes_when_the_stored_prompt_or_tools_change(owner):
    """A compute worker can freeze the prompt or tools pin without touching the transcript; the cached
    agentless breakdown must not outlive either write."""
    from gateway.session_tui_reads import _stored_id

    sid = (await owner.call('session.create', request_id='refreeze', source='tui', cwd=str(owner.workdir)))['session_id']
    db = owner.authority.persistence
    stored = _stored_id(owner.authority, SimpleNamespace(session_id=sid))
    seed_messages(db, stored, {'role': 'user', 'content': 'hello'})
    before = await owner.call('session.context_breakdown', session_id=sid)
    db.sessions.update_system_prompt(stored, 'You are Hermes. ' * 50)
    prompted = await owner.call('session.context_breakdown', session_id=sid)
    assert prompted['estimated_total'] > before['estimated_total'], prompted
    db.sessions.update_tool_pin(stored, {'version': 'v', 'tools': [
        {'type': 'function', 'function': {'name': 'terminal', 'parameters': {'type': 'object'}}}]})
    tooled = await owner.call('session.context_breakdown', session_id=sid)
    assert 'tool_definitions' in {c['id'] for c in tooled['categories']}, tooled


async def _agentless_session(owner, request_id, pin, **create):
    from gateway.session_tui_reads import _stored_id

    sid = (await owner.call('session.create', request_id=request_id, source='tui', cwd=str(owner.workdir),
                            **create))['session_id']
    stored = _stored_id(owner.authority, SimpleNamespace(session_id=sid))
    owner.authority.persistence.sessions.update_system_prompt(stored, 'You are Hermes. ' * 50)
    owner.authority.persistence.sessions.update_tool_pin(stored, pin)
    seed_messages(owner.authority.persistence, stored, {'role': 'user', 'content': 'hello'})
    return sid, stored


@pytest.mark.asyncio
async def test_agentless_breakdown_measures_a_legacy_name_only_pin(owner):
    """A legacy name-only pin measures each tool's registry schema, as the next agent restores it."""
    import tools.terminal_tool  # registers ``terminal``

    sid, _ = await _agentless_session(owner, 'legacy', ['terminal'])
    actual = await owner.call('session.context_breakdown', session_id=sid)
    assert 'tool_definitions' in {c['id'] for c in actual['categories']}, actual


def test_a_legacy_pin_resolves_before_any_agent_ran_tool_discovery():
    """The gateway reads an agentless breakdown before its warm-up imports the tools (or with it off);
    only a fresh interpreter has that cold registry."""
    code = ("from agent.tool_snapshot import pinned_tool_defs; "
            "print(sorted(d['function']['name'] for d in pinned_tool_defs(['terminal'])))")
    out = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[2],
                         capture_output=True, text=True, check=True, timeout=120).stdout
    assert out.strip().splitlines()[-1] == "['terminal']", out


@pytest.mark.asyncio
async def test_agentless_breakdown_survives_a_swept_tools_pin(owner):
    """A pin hash whose ``system_prompts`` row was swept resolves to the bare hash: no tools, no error."""
    sid, stored = await _agentless_session(owner, 'swept', {'version': 'v', 'tools': [
        {'type': 'function', 'function': {'name': 'terminal', 'parameters': {'type': 'object'}}}]})
    raw_holder(owner.authority.persistence)._execute_write(lambda conn: conn.execute(
        'DELETE FROM system_prompts WHERE hash = (SELECT tool_names FROM sessions WHERE id = ?)', (stored,)))
    actual = await owner.call('session.context_breakdown', session_id=sid)
    assert {c['id'] for c in actual['categories']} == {'system_prompt', 'conversation'}, actual


@pytest.mark.asyncio
async def test_context_breakdown_measures_only_the_compression_tips_model_history(owner, monkeypatch):
    """The runtime id still names the compressed parent; neither its superseded segment nor the tip's
    session bookkeeping is model context, in the popover or the TUI's /context table."""
    from agent import system_prompt
    from agent.compaction.ui.display import compute_session_context_breakdown, render_context_breakdown_lines
    from gateway.session_tui_reads import _stored_id

    sid = (await owner.call('session.create', request_id='lineage', source='tui', cwd=str(owner.workdir)))['session_id']
    db = owner.authority.persistence
    root = _stored_id(owner.authority, SimpleNamespace(session_id=sid))
    for i in range(4):
        seed_messages(db, root, {'role': 'user' if i % 2 == 0 else 'assistant', 'content': f'old segment {i} ' * 1000})
    db.sessions.end(root, 'compression')
    seed_session(db, 'tip', 'tui', parent_session_id=root)
    seed_messages(db, 'tip', {'role': 'session_meta', 'content': 'not model input ' * 1000},
                  {'role': 'user', 'content': 'summary of prior turns'}, {'role': 'assistant', 'content': 'current answer'})
    agent = SimpleNamespace(model='fake-model', provider='custom', tools=[])
    owner.authority.runner._cached_agent_for = lambda route: agent
    monkeypatch.setattr(system_prompt, 'build_system_prompt_parts', lambda a: {'stable': 'frozen identity'})

    model_history = [m.as_openai_message() for m in db.messages.read_resume_conversations('tip').model]
    assert [m['content'] for m in model_history] == ['summary of prior turns', 'current answer']
    expected = compute_session_context_breakdown(agent, model_history)
    actual = await owner.call('session.context_breakdown', session_id=sid)
    assert actual['categories'] == expected['categories'], actual
    assert actual['estimated_total'] == expected['estimated_total']
    assert '\n'.join(render_context_breakdown_lines(expected, grid=False)) in await reads._exec(owner, sid, 'context')



class _CountingEndpoint:
    """A loopback endpoint that counts every request: an idle meter read must reach none."""

    def __enter__(self):
        import http.server
        import threading
        hits = self.hits = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hits.append(self.path)
                self.send_response(404)
                self.end_headers()
            do_POST = do_GET

            def log_message(self, *args):
                pass
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}/v1'
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.asyncio
async def test_an_idle_meter_draws_against_a_locally_known_window_and_asks_no_provider(owner):
    """Stored usage has no window, so an idle session's status-bar meter showed a bare token total until a
    turn rebuilt the agent. The window comes from what is known locally (here the configured pin), follows a
    profile edit on the next read, and an unknown one keeps the token total: no read probes the endpoint."""
    with _CountingEndpoint() as endpoint:
        def profile(model, pin=''):
            (owner.home / 'config.yaml').write_text(
                f'model: {{default: {model}, provider: custom, base_url: "{endpoint.url}"{pin}}}\n')
        profile('fake-model', ', context_length: 200000')
        sid, _ = await _agentless_session(owner, 'idle', {'version': 'v', 'tools': []}, follow_profile_config=True)
        endpoint.hits.clear()  # creating a session may probe; only the meter reads are under test
        pinned = await owner.call('session.context_breakdown', session_id=sid)
        profile('fake-model', ', context_length: 64000')
        edited = await owner.call('session.context_breakdown', session_id=sid)
        profile('unlisted-model-x')
        unknown = await owner.call('session.context_breakdown', session_id=sid)

    assert pinned['context_max'] == 200000, pinned
    assert pinned['context_used'] == pinned['estimated_total'] > 0, pinned
    assert pinned['context_estimated'] is True and pinned['context_source'] == 'local_estimate', pinned
    assert edited['context_max'] == 64000, edited
    assert unknown['context_max'] == 0 and unknown['estimated_total'] > 0, unknown
    assert endpoint.hits == [], endpoint.hits


@pytest.mark.asyncio
async def test_idle_meter_follows_checkpoint_replay_and_the_owners_live_opt_out(owner, monkeypatch):
    """A compacted chat can fill the window on disk while the next request only replays a small tail."""
    from agent.compaction.context_accounting import capture_usage_anchor
    from gateway.session_tui_reads import _model_history

    route = {'model': 'gpt-5.6', 'provider': 'openai-codex', 'base_url': 'https://chatgpt.com/backend-api/codex'}
    config = {'model': {'default': route['model'], 'provider': route['provider'], 'context_length': 32000}}
    profile = owner.home / 'config.yaml'
    profile.write_text(json.dumps(config))
    sid, stored = await _agentless_session(owner, 'checkpoint', {'version': 'v', 'tools': []}, follow_profile_config=True)
    db = owner.authority.persistence
    db.sessions.patch_model_config(stored, {'gateway_runtime': {**route, 'api_mode': 'codex_responses'},
                                            '_context_route': route})
    seed_messages(db, stored,
                  {'role': 'assistant', 'content': 'old output ' * 24000},
                  {'role': 'user', 'content': 'keep this request ' * 200},
                  {'role': 'assistant', 'content': 'done', 'codex_reasoning_items': [
                      {'type': 'compaction', 'encrypted_content': 'opaque', '_issuer_kind': 'codex_backend',
                       '_issuer_model': route['model']}]},
                  {'role': 'user', 'content': 'next'})
    compact = await owner.call('session.context_breakdown', session_id=sid)
    assert compact['context_max'] == 32000
    assert 500 < compact['context_used'] == compact['estimated_total'] < 8000
    assert compact['context_estimated'] and compact['context_source'] == 'local_estimate'

    with monkeypatch.context() as env:
        env.setenv('OPENROUTER_BASE_URL', 'https://router.example/v1')
        unrelated = await owner.call('session.context_breakdown', session_id=sid)
        assert unrelated['estimated_total'] == compact['estimated_total']
        env.setenv('HERMES_CODEX_BASE_URL', 'https://other.example/v1')
        redirected = await owner.call('session.context_breakdown', session_id=sid)
        assert redirected['estimated_total'] > 32000

    profile.write_text(json.dumps({**config, 'compression': {'codex_responses_native': False}}))
    full = await owner.call('session.context_breakdown', session_id=sid)
    assert full['estimated_total'] > full['context_used'] == full['context_max']
    profile.write_text(json.dumps(config))
    assert (await owner.call('session.context_breakdown', session_id=sid))['estimated_total'] == compact['estimated_total']

    profile.write_text(json.dumps({'model': {**config['model'], 'base_url': 'https://other.example/v1'}}))
    moved = await owner.call('session.context_breakdown', session_id=sid)
    assert moved['estimated_total'] == full['estimated_total']
    profile.write_text(json.dumps(config))

    db.sessions.patch_model_config(stored, {'_usage_anchor': capture_usage_anchor(12000, 34, _model_history(db, stored))})
    measured = await owner.call('session.context_breakdown', session_id=sid)
    assert measured['context_used'] == 12034 and not measured['context_estimated']
    assert measured['categories'] == compact['categories']


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['api_mode', 'transport'])
async def test_idle_checkpoint_follows_named_transport_at_the_same_endpoint(owner, field):
    route = {'model': 'gpt-5.6', 'provider': 'work', 'base_url': 'https://api.openai.com/v1'}
    entry = {'base_url': route['base_url'], field: 'codex_responses'}
    config = {'model': {'default': route['model'], 'provider': 'work', 'context_length': 32000},
              'providers': {'work': entry}, 'compression': {'codex_responses_native': True}}
    profile = owner.home / 'config.yaml'
    profile.write_text(json.dumps(config))
    sid, stored = await _agentless_session(owner, 'named', {'version': 'v', 'tools': []}, follow_profile_config=True)
    db = owner.authority.persistence
    db.sessions.patch_model_config(stored, {'gateway_runtime': {**route, 'api_mode': 'codex_responses'},
                                            '_context_route': route})
    seed_messages(db, stored,
                  {'role': 'assistant', 'content': 'old output ' * 24000},
                  {'role': 'assistant', 'content': 'done', 'codex_reasoning_items': [
                      {'type': 'compaction', 'encrypted_content': 'opaque', '_issuer_kind': 'other:' + route['base_url'],
                       '_issuer_model': route['model']}]},
                  {'role': 'user', 'content': 'next'})
    compact = await owner.call('session.context_breakdown', session_id=sid)
    assert 0 < compact['estimated_total'] < 8000
    entry[field] = 'chat_completions'
    profile.write_text(json.dumps(config))
    full = await owner.call('session.context_breakdown', session_id=sid)
    assert full['estimated_total'] > 32000


@pytest.mark.asyncio
async def test_resident_meter_refreshes_the_owners_policy_without_mutating_the_agent(owner, monkeypatch):
    from agent import system_prompt
    from agent.compaction.context_compressor import ContextCompressor
    from gateway.session_usage import tui_usage, usage_stats

    sid, stored = await _agentless_session(owner, 'resident', {'version': 'v', 'tools': []})
    seed_messages(owner.authority.persistence, stored,
                  {'role': 'assistant', 'content': 'old output ' * 24000},
                  {'role': 'assistant', 'content': 'done', 'codex_reasoning_items': [
                      {'type': 'compaction', 'encrypted_content': 'opaque', '_issuer_kind': 'codex_backend',
                       '_issuer_model': 'gpt-5.6'}]},
                  {'role': 'user', 'content': 'next'})
    agent = SimpleNamespace(model='gpt-5.6', provider='openai-codex', api_mode='codex_responses', tools=[],
                            base_url='https://chatgpt.com/backend-api/codex', codex_responses_native_compaction=True,
                            # Always set on a real AIAgent (agent_init / CompactionHostDefaults).
                            runtime_capabilities=None, capabilities={}, _native_compaction_rejected=False,
                            codex_responses_compact_threshold=None)
    owner.authority.runner._cached_agent_for = lambda route: agent
    monkeypatch.setattr(system_prompt, 'build_system_prompt_parts', lambda a: {'stable': 'frozen identity'})
    comp = agent.context_compressor = ContextCompressor(model='fixture', config_context_length=32000, quiet_mode=True)
    comp.update_from_response({'prompt_tokens': 31000})
    assert (await owner.call('session.context_breakdown', session_id=sid))['context_used'] == 31000
    comp.note_native_compaction_checkpoint()
    compact = await owner.call('session.context_breakdown', session_id=sid)
    assert 0 < compact['context_used'] == compact['estimated_total'] < 8000
    assert 'context_used' not in tui_usage(usage_stats(agent))
    comp.update_from_response({'prompt_tokens': 31000})
    assert (await owner.call('session.context_breakdown', session_id=sid))['context_used'] == 31000
    (owner.home / 'config.yaml').write_text('compression:\n  codex_responses_native: false\n')
    full = await owner.call('session.context_breakdown', session_id=sid)
    assert full['estimated_total'] > 32000
    assert agent.codex_responses_native_compaction is True


@pytest.mark.asyncio
async def test_an_idle_meter_reads_the_window_of_the_endpoint_the_session_switched_to(owner):
    """A Desktop model pick persists only the provider name on the row; the window is the picked
    endpoint's (its configured per-model context_length), not the profile default's."""
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from tests.fixtures.storage_read import session_row
    runner = owner.authority.runner
    runner._peek_session_state = lambda key: None
    runner._evict_cached_agent = lambda *args, **kwargs: None
    runner._resolve_session_agent_runtime = (
        lambda **kwargs: GatewayTurnPrepareMixin._resolve_session_agent_runtime(runner, **kwargs))
    with _CountingEndpoint() as default, _CountingEndpoint() as alternate:
        (owner.home / 'config.yaml').write_text(json.dumps({
            'model': {'default': 'fake-model', 'provider': 'custom', 'base_url': default.url, 'context_length': 200000},
            'providers': {'alt': {'base_url': alternate.url, 'models': {'fake-model': {'context_length': 65536}}}}}))
        sid, _ = await _agentless_session(owner, 'switch', {'version': 'v', 'tools': []})
        snap = session_row(owner.authority.persistence, sid)
        await owner.call('session.mutate', session_id=sid, request_id='pick', operation='model',
                         payload={'model': 'fake-model', 'provider': 'alt'},
                         expected_revision=snap['runtime_revision'], expected_generation=snap['runtime_generation'])
        payload = await owner.call('session.context_breakdown', session_id=sid)
    assert payload['context_max'] == 65536, payload


def test_the_idle_window_is_the_resolver_offline_for_every_route(tmp_path, monkeypatch):
    """Over a corpus of routes and configs, a cold idle read (no turn since the gateway started, e.g. a
    reopened chat on a non-default model) is the resolver itself with the network off: it attempts no
    request, and where the network has nothing to add it gives exactly the answer a turn would get, or 0
    where that answer is the resolver's guess. After a turn resolved the route, it reads that answer."""
    import itertools
    import os
    import httpx
    import requests
    from agent.compaction.context_accounting import is_fallback_context_length
    from agent.model_metadata import _config_override_context_length, get_model_context_length, save_context_length
    from gateway.session_mutation_compress import _configured_context_length
    from gateway.session_tui_reads import _idle_lookup, _idle_route
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
    from hermes_constants import OPENROUTER_BASE_URL

    attempts = []

    def unreachable(*args, **kwargs):
        attempts.append(args[:2])
        raise requests.ConnectionError('no network in this corpus')
    monkeypatch.setattr(requests.Session, 'request', unreachable)
    monkeypatch.setattr(httpx.Client, 'send', unreachable)
    loop = 'http://127.0.0.1:9/v1'
    routes = {'': '', 'openrouter': OPENROUTER_BASE_URL, 'anthropic': 'https://api.anthropic.com',
              'deepseek': 'https://api.deepseek.com/v1', 'minimax': 'https://api.minimax.io/anthropic',
              'nous': 'https://inference-api.nousresearch.com/v1', 'novita': 'https://api.novita.ai/openai/v1',
              'custom': loop, 'loopalt': loop}
    models = ['claude-opus-4-6', 'deepseek-chat', 'MiniMax-M3', 'cached-model-y', 'or-only-model', 'unlisted-model-x']
    configs = [
        {},
        {'model_overrides': {'deepseek': {'deepseek-chat': {'context_window': 64000}}}},
        {'custom_providers': [{'name': 'loopalt', 'base_url': loop,
                               'models': {'unlisted-model-x': {'context_length': 8192}}}]},
    ]
    # Every local source holds something, so an answer from the wrong source differs somewhere.
    catalog = json.dumps({
        'deepseek': {'id': 'deepseek', 'models': {'deepseek-chat': {'id': 'deepseek-chat', 'limit': {'context': 128000}}}},
        'minimax': {'id': 'minimax', 'models': {'MiniMax-M3': {'id': 'MiniMax-M3', 'limit': {'context': 512000}}}}})
    known = 0
    for index, (extra, model, provider) in enumerate(itertools.product(configs, models, routes)):
        if provider == 'loopalt' and 'custom_providers' not in extra:
            continue  # a named endpoint exists only where config declares it
        home = tmp_path / f'home{index}'
        (home / 'cache').mkdir(parents=True)
        monkeypatch.setenv('HERMES_HOME', str(home))
        (home / 'config.yaml').write_text(json.dumps({'model': {
            'default': model, 'provider': provider, **({'base_url': loop} if provider == 'custom' else {})}, **extra}))
        (home / 'models_dev_cache.json').write_text(catalog)
        or_cache = home / 'cache' / 'openrouter_model_metadata.json'
        or_cache.write_text(json.dumps({'or-only-model': {'context_length': 444444}, 'deepseek-chat': {'context_length': 99999}}))
        os.utime(or_cache, (0, 0))  # stale: a turn would refetch it, an idle read must not
        for url, length in ((OPENROUTER_BASE_URL, 333333), ('https://api.deepseek.com/v1', 222222)):
            save_context_length('cached-model-y', url, length)
        config = load_config_readonly()
        base_url = routes[provider]  # the endpoint the runtime calls: the resolver's input
        assert _idle_route(config, model, None)[1].rstrip('/') == base_url.rstrip('/'), (provider, model)
        attempts.clear()
        cache_before = (home / 'context_length_cache.yaml').read_bytes()
        cold = _idle_lookup(config, model)
        assert attempts == [], (model, provider, attempts)
        assert (home / 'context_length_cache.yaml').read_bytes() == cache_before, (model, provider)
        custom = get_compatible_custom_providers(config)
        full = get_model_context_length(model, base_url=base_url, provider=provider, custom_providers=custom,
                                        config_context_length=_configured_context_length(
                                            config, model, provider, base_url, custom))
        expected = 0 if is_fallback_context_length(full, model=model, base_url=base_url) else full
        if base_url == loop and _config_override_context_length(model, base_url, provider, custom) is None:
            expected = 0  # the endpoint's own /models decides; offline the built-in name match is a guess
        case = (model, provider, extra, full, cold)
        assert cold == expected, case
        assert _idle_lookup(config, model) == expected, case
        known += bool(cold)
    assert known >= 20, known  # most of the corpus is known locally: the meter is a bar there


def test_an_idle_read_reaches_no_credential_or_cloud_api_and_keeps_a_measured_reading(tmp_path, monkeypatch):
    """A MoA preset resolves its aggregator's runtime (an OAuth refresh) and a Bedrock application profile
    is looked up over AWS's control plane: an idle read must do neither, and it reads the session's own
    config (a frozen worker's override), not the profile file. And where the session's last
    provider reading still prices its transcript, the meter draws that reading, never the estimate."""
    import json as _json
    from agent import bedrock_adapter
    from agent.compaction.context_accounting import anchored_reading, capture_usage_anchor
    from gateway.session_tui_reads import _idle_gauge, _idle_lookup
    from hermes_cli import runtime_provider

    calls = []
    monkeypatch.setattr(runtime_provider, 'resolve_runtime_provider', lambda **kw: calls.append(('runtime', kw)) or {})
    monkeypatch.setattr(bedrock_adapter, '_resolve_inference_profile_model_id', lambda arn, region: calls.append(('aws', arn)) or arn)
    monkeypatch.setattr(bedrock_adapter, 'probe_bedrock_context_length', lambda *a: calls.append(('probe', a)))
    arn = 'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123'
    (tmp_path / 'config.yaml').write_text(_json.dumps({'moa': {'presets': {'team': {'aggregator': {
        'provider': 'openai-codex', 'model': 'gpt-5.5'}}}}}))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    routes = [({'model': {'default': 'team', 'provider': 'moa'}}, 'team'),
              ({'model': {'default': arn, 'provider': 'bedrock',
                          'base_url': 'https://bedrock-runtime.us-east-1.amazonaws.com'}}, arn)]
    for config, model in routes:
        assert _idle_lookup(config, model) == 0, model  # unknown offline: the token total, not a guess
    assert calls == []

    # A frozen session's own override, not the profile file's, as its turn reads it.
    frozen = {'model': {'default': 'deepseek-chat', 'provider': 'deepseek'},
              'model_overrides': {'deepseek': {'deepseek-chat': {'context_window': 8192}}}}
    (tmp_path / 'config.yaml').write_text(_json.dumps({**frozen, 'model_overrides': {
        'deepseek': {'deepseek-chat': {'context_window': 64000}}}}))
    assert _idle_lookup(frozen, 'deepseek-chat') == 8192

    # The endpoint the last call ran on holds over config (env can outrank config at runtime).
    from types import SimpleNamespace
    from agent.model_metadata import save_context_length
    save_context_length('m-x', 'https://old.example/v1', 8192)
    save_context_length('m-x', 'https://new.example/v1', 32768)
    ran = SimpleNamespace(model_config={'_context_route': {
        'model': 'm-x', 'provider': 'custom', 'base_url': 'https://old.example/v1'}})
    route = {'model': {'default': 'm-x', 'provider': 'custom', 'base_url': 'https://old.example/v1'}}
    assert _idle_lookup(route, 'm-x', ran) == 8192
    assert _idle_lookup({'model': {**route['model'], 'base_url': 'https://new.example/v1'}}, 'm-x', ran) == 8192
    assert _idle_lookup({'model': {**route['model'], 'base_url': 'https://new.example/v1'}}, 'm-x') == 32768
    # A provider-confirmed Bedrock window persisted on disk still answers offline.
    from agent.model_metadata import save_provider_context_length
    save_provider_context_length(arn, 'https://bedrock-runtime.us-east-1.amazonaws.com', 300_000, provider='bedrock')
    assert _idle_lookup(routes[1][0], arn) == 300_000
    assert calls == []

    messages = [{'role': 'user', 'content': 'hello'}]
    anchor = capture_usage_anchor(40_000, 0, messages)
    used, source = anchored_reading(messages, anchor)
    payload = {'context_max': 0, 'estimated_total': 3_200, 'context_used': used, 'context_source': source}
    assert _idle_gauge(payload, 100_000)['context_used'] == 40_000
    stale = {**payload, 'context_used': 0, 'context_source': 'provider_usage'}  # no anchor prices it
    assert _idle_gauge({**stale, 'context_source': None}, 100_000)['context_used'] == 3_200


def test_an_idle_custom_endpoint_shows_its_last_resolved_window_not_the_built_in_one(tmp_path, monkeypatch):
    """A custom endpoint whose ``/models`` advertises 500k for a model id the built-in table lists at 1.05M:
    the turn gets 500k, so a reopened idle chat draws against that window (saved beside the session's last
    reading), never the built-in one, and with no saved window it shows the token count alone. Offline."""
    import httpx
    import requests
    from agent import model_metadata
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.context_accounting import persist_usage_anchor
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    from gateway.session_tui_reads import _idle_lookup

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    url, model = 'https://gateway.example/v1', 'gpt-6-sol'
    assert model_metadata.DEFAULT_CONTEXT_LENGTHS[model] == 1_050_000
    config = {'model': {'default': model, 'provider': 'custom', 'base_url': url}}
    catalog = {model: {'context_length': 500_000}}
    monkeypatch.setattr(model_metadata, 'fetch_endpoint_model_metadata', lambda *a, **k: catalog)
    compressor = ContextCompressor(model=model, base_url=url, provider='custom', quiet_mode=True)
    assert compressor.context_length == 500_000  # the window an active session's meter draws against

    attempts = []

    def unreachable(*args, **kwargs):
        attempts.append(args[:2])
        raise requests.ConnectionError('an idle read is offline')
    monkeypatch.setattr(requests.Session, 'request', unreachable)
    monkeypatch.setattr(httpx.Client, 'send', unreachable)
    monkeypatch.setattr(model_metadata, 'fetch_endpoint_model_metadata', lambda *a, **k: attempts.append(a) or catalog)
    # No window saved for the route: the built-in 1.05M is a guess for this endpoint.
    assert _idle_lookup(config, model) == 0

    # The session's last provider reading saves the window its agent ran with beside the route.
    patches = []
    agent = SimpleNamespace(session_id='s1', model=model, provider='custom', base_url=url,
                            context_compressor=compressor, _persist_disabled=False,
                            _session_db=SimpleNamespace(patch_session_model_config=lambda sid, p: patches.append(p)))
    anchor = {'prompt_tokens': 40_000, 'completion_tokens': 10, 'base_count': 2, 'base_last_role': 'assistant',
              'base_last_fp': 'fp', 'base_prefix_fp': 'pfp'}
    monkeypatch.setattr('agent.agent_init_session.agent_interface', lambda agent: None)
    persist_usage_anchor(agent, anchor)
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: patches[-1][CONTEXT_ROUTE_MODEL_CONFIG_KEY]})
    assert _idle_lookup(config, model, row) == 500_000
    # Another model on that row's route never borrows its window.
    assert _idle_lookup({'model': {**config['model'], 'default': 'gpt-6-luna'}}, 'gpt-6-luna', row) == 0
    assert attempts == []
    # The endpoint edited with the model and provider kept: the saved window was the old server's.
    moved = {'model': {**config['model'], 'base_url': 'https://other.example/v1'}}
    assert _idle_lookup(moved, model, row) == 0
    assert _idle_lookup({'model': {**config['model'], 'base_url': url + '/'}}, model, row) == 500_000
    monkeypatch.setenv('CUSTOM_BASE_URL', 'https://env.example/v1')  # outranks config: the endpoint is unknown
    assert _idle_lookup(config, model, row) == 0
    assert attempts == []


def test_a_custom_endpoint_listing_the_model_without_a_window_saves_no_built_in_guess(tmp_path, monkeypatch):
    """A custom endpoint whose ``/models`` lists the model but advertises no window: the turn still runs on the
    built-in table's 1.05M (a name match), but the session never saves that as the endpoint's window, so a
    reopened idle chat shows the token count alone."""
    from agent import model_metadata
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.context_accounting import persist_usage_anchor
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    from gateway.session_tui_reads import _idle_lookup

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    url, model = 'https://gateway.example/v1', 'gpt-6-sol'
    config = {'model': {'default': model, 'provider': 'custom', 'base_url': url}}
    monkeypatch.setattr(model_metadata, 'fetch_endpoint_model_metadata', lambda *a, **k: {model: {'id': model}})
    monkeypatch.setattr(model_metadata, '_query_ollama_api_show', lambda *a, **k: None, raising=False)
    compressor = ContextCompressor(model=model, base_url=url, provider='custom', quiet_mode=True)
    assert compressor.context_length == 1_050_000  # live behavior kept: the catalog's name match

    patches = []
    agent = SimpleNamespace(session_id='s1', model=model, provider='custom', base_url=url,
                            context_compressor=compressor, _persist_disabled=False,
                            _session_db=SimpleNamespace(patch_session_model_config=lambda sid, p: patches.append(p)))
    anchor = {'prompt_tokens': 40_000, 'completion_tokens': 10, 'base_count': 2, 'base_last_role': 'assistant',
              'base_last_fp': 'fp', 'base_prefix_fp': 'pfp'}
    monkeypatch.setattr('agent.agent_init_session.agent_interface', lambda agent: None)
    persist_usage_anchor(agent, anchor)
    route = patches[-1][CONTEXT_ROUTE_MODEL_CONFIG_KEY]
    assert route['base_url'] == url and 'context_length' not in route
    assert _idle_lookup(config, model, SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: route})) == 0


def test_a_switch_to_an_endpoint_that_only_matches_the_catalog_saves_no_window(tmp_path, monkeypatch):
    """A session that confirmed its window on one endpoint, then switched (``/model``, fallback) to one
    whose ``/models`` lists the model without a window: the switched turn runs on the built-in name
    match, which is never saved as the new endpoint's window. Switching back without a new lookup (a
    primary restore) saves the first endpoint's confirmed window again."""
    from agent import model_metadata
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.context_accounting import persist_usage_anchor
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model, confirmed, guessing = 'gpt-6-sol', 'https://gateway.example/v1', 'https://other.example/v1'
    listings = {confirmed: {model: {'context_length': 500_000}}, guessing: {model: {'id': model}}}
    monkeypatch.setattr(model_metadata, 'fetch_endpoint_model_metadata',
                        lambda base_url, *a, **k: listings[base_url.rstrip('/')])
    monkeypatch.setattr(model_metadata, '_query_ollama_api_show', lambda *a, **k: None, raising=False)
    compressor = ContextCompressor(model=model, base_url=confirmed, provider='custom', quiet_mode=True)
    assert compressor.context_length == 500_000

    patches = []
    agent = SimpleNamespace(session_id='s1', model=model, provider='custom', base_url=confirmed,
                            context_compressor=compressor, _persist_disabled=False,
                            _session_db=SimpleNamespace(patch_session_model_config=lambda sid, p: patches.append(p)))
    anchor = {'prompt_tokens': 40_000, 'completion_tokens': 10, 'base_count': 2, 'base_last_role': 'assistant',
              'base_last_fp': 'fp', 'base_prefix_fp': 'pfp'}
    monkeypatch.setattr('agent.agent_init_session.agent_interface', lambda agent: None)

    def saved_route():
        persist_usage_anchor(agent, anchor)
        return patches[-1][CONTEXT_ROUTE_MODEL_CONFIG_KEY]

    assert saved_route()['context_length'] == 500_000
    # The switch resolves the new endpoint's window as the model switch / fallback paths do.
    guess = model_metadata.get_model_context_length(model, base_url=guessing, provider='custom')
    assert guess == 1_050_000
    compressor.update_model(model, guess, base_url=guessing, provider='custom')
    agent.base_url = guessing
    route = saved_route()
    assert route['base_url'] == guessing and 'context_length' not in route
    # Restored to the first endpoint from its snapshot (no new lookup): its confirmed window is saved again.
    compressor.update_model(model, 500_000, base_url=confirmed, provider='custom')
    agent.base_url = confirmed
    assert saved_route()['context_length'] == 500_000


def test_an_idle_named_provider_compares_its_saved_window_with_the_entry_url(tmp_path, monkeypatch):
    """A named custom provider routes to ``providers.<name>.base_url`` (the turn's own resolver), even where
    a model pick also wrote ``model.base_url``: editing only the entry's URL drops the old server's window,
    and the entry's URL (not the stale ``model.base_url``) keeps it."""
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    from gateway.session_tui_reads import _configured_url, _saved_window

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model, old, new = 'gpt-6-sol', 'https://gateway.example/v1', 'https://moved.example/v1'
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        'model': model, 'provider': 'mygw', 'base_url': old, 'context_length': 500_000}})

    def config(entry_url):
        return {'model': {'default': model, 'provider': 'mygw', 'base_url': old},
                'providers': {'mygw': {'name': 'mygw', 'base_url': entry_url, 'api_key': 'none'}}}

    assert _configured_url(config(old), 'mygw') == old
    assert _saved_window(row, model, _configured_url(config(old), 'mygw')) == 500_000
    assert _configured_url(config(new), 'mygw') == new
    assert _saved_window(row, model, _configured_url(config(new), 'mygw')) == 0
    moved = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        **row.model_config[CONTEXT_ROUTE_MODEL_CONFIG_KEY], 'base_url': new}})
    assert _saved_window(moved, model, _configured_url(config(new), 'mygw')) == 500_000


def test_a_pinned_lookup_never_confirms_another_sessions_catalog_guess(tmp_path, monkeypatch):
    """Two sessions on one custom route whose ``/models`` lists the model without a window: one pins
    ``model.context_length``, the other runs on the built-in name match. The pinned lookup is that caller's own
    choice, so the unpinned session still saves no window, even when the pin equals its guess."""
    from agent import model_metadata
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.context_accounting import persist_usage_anchor
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    from gateway.session_tui_reads import _idle_lookup

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    url, model = 'https://gateway.example/v1', 'gpt-6-sol'
    config = {'model': {'default': model, 'provider': 'custom', 'base_url': url}}
    monkeypatch.setattr(model_metadata, 'fetch_endpoint_model_metadata', lambda *a, **k: {model: {'id': model}})
    monkeypatch.setattr(model_metadata, '_query_ollama_api_show', lambda *a, **k: None, raising=False)
    monkeypatch.setattr('agent.agent_init_session.agent_interface', lambda agent: None)
    unpinned = ContextCompressor(model=model, base_url=url, provider='custom', quiet_mode=True)
    assert unpinned.context_length == 1_050_000
    pinned = ContextCompressor(model=model, base_url=url + '/', provider='custom', quiet_mode=True,
                               config_context_length=1_050_000)
    assert pinned.context_length == 1_050_000

    patches = []
    agent = SimpleNamespace(session_id='s1', model=model, provider='custom', base_url=url,
                            context_compressor=unpinned, _persist_disabled=False,
                            _session_db=SimpleNamespace(patch_session_model_config=lambda sid, p: patches.append(p)))
    persist_usage_anchor(agent, {'prompt_tokens': 40_000, 'completion_tokens': 10, 'base_count': 2,
                                 'base_last_role': 'assistant', 'base_last_fp': 'fp', 'base_prefix_fp': 'pfp'})
    route = patches[-1][CONTEXT_ROUTE_MODEL_CONFIG_KEY]
    assert 'context_length' not in route
    assert _idle_lookup(config, model, SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: route})) == 0


def test_an_idle_named_provider_launched_on_its_own_url_keeps_that_endpoints_window(tmp_path, monkeypatch):
    """A named provider session created with an explicit ``base_url``: its turns call that launch URL (not the
    entry's) while ``model.base_url`` still names it, so the idle read keeps the window saved for it. Once the
    route moves off the launch URL, the entry's URL decides again."""
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    from gateway import session_policy, session_tui_reads
    from gateway.session_worker_construct import route_runtime

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model, launch, entry = 'gpt-6-sol', 'https://launch.example/v1', 'https://entry.example/v1'
    config = {'model': {'default': model, 'provider': 'mygw', 'base_url': launch},
              'providers': {'mygw': {'name': 'mygw', 'base_url': entry, 'api_key': 'none'}}}
    policy = SimpleNamespace(request_json=json.dumps({'base_url': launch}),
                             effective=lambda authority, secrets=True: (config, model))
    runtime, _ = route_runtime(policy, config, model, 'synthetic-key')
    assert runtime['base_url'].rstrip('/') == launch
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        'model': model, 'provider': 'custom', 'base_url': launch, 'context_length': 500_000}})

    assert session_tui_reads._idle_lookup(config, model, row, launch_url=launch) == 500_000
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: policy)
    monkeypatch.setattr(session_policy, 'profile_read_scope', lambda *a, **k: __import__('contextlib').nullcontext())
    authority = SimpleNamespace(runner=None)
    assert session_tui_reads._idle_context(authority, SimpleNamespace(source=None), row) == (500_000, None)
    # A later pick moved model.base_url off the launch URL: the creation request no longer applies.
    moved = {**config, 'model': {**config['model'], 'base_url': entry}}
    assert session_tui_reads._idle_lookup(moved, model, row, launch_url=launch) == 0
