"""``/compress --preview`` is read-only on the canonical mutation path, every surface.

Review of #106742 (F10): the ACP/CLI canonical path forwarded ``--preview`` as ``{'focus': '--preview'}``
and the authority summarized and prepared replacement history. The shared parser every native
surface uses must govern the payload, and a preview must not write a receipt, a summary or a revision.
"""
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from hermes_cli.gateway_client import GatewayClientError
from hermes_cli.gateway_mutations import slash_mutation
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _record_only_init(self, *args, **kwargs):
    """A compressor that skips route resolution but holds the per-session attempt record a real one starts
    with (the ``/compress`` report reads it)."""
    self._reset_session_compaction_state()


def test_slash_mutation_parses_compress_through_the_shared_parser():
    assert slash_mutation('/compress', '--preview') == ('compress', {'preview': True})
    assert slash_mutation('/compress', 'billing --dry-run') == ('compress', {'focus': 'billing', 'preview': True})
    assert slash_mutation('/compress', 'here 3') == ('compress', {'partial': True, 'keep_last': 3})
    assert slash_mutation('/compress', 'keep context') == ('compress', {'focus': 'keep context'})
    with pytest.raises(GatewayClientError, match='aggressive'):
        slash_mutation('/compress', '--aggressive')


@pytest.mark.asyncio
async def test_preview_mutation_reports_without_summarizing_or_writing(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from agent.compaction.context_compressor import ContextCompressor

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    summaries = []
    monkeypatch.setattr(ContextCompressor, '__init__', _record_only_init)
    monkeypatch.setattr(ContextCompressor, 'compress', lambda self, messages, **kw: summaries.append(kw) or messages)
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='preview', source='cli', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    for i in range(4):
        seed_messages(db, ref.session_id, {'role': 'user', 'content': f'question {i}'})
        seed_messages(db, ref.session_id, {'role': 'assistant', 'content': f'answer {i}'})
    before = session_row(db, ref.session_id)
    watermark = authority.sessions[ref.session_id].event_stream.watermark()
    try:
        for raw in ('--preview', 'here 2 --preview'):
            operation, payload = slash_mutation('/compress', raw)
            reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
                'session_id': ref.session_id, 'request_id': 'preview-' + raw, 'expected_revision': before['runtime_revision'],
                'expected_generation': before['runtime_generation'], 'operation': operation, 'payload': payload}})
            assert reply.get('result', {}).get('status') == 'preview', reply
            assert reply['result']['lines'][0].startswith('Preview'), reply
        assert summaries == [], 'a preview reached the summarizer'
        after = session_row(db, ref.session_id)
        assert (after['runtime_revision'], after['runtime_generation']) == (before['runtime_revision'], before['runtime_generation'])
        assert len(transcript_rows(db, ref.session_id)) == 8
        assert not db.state_meta.list_prefix('gateway.mutation.v1.'), 'a preview left a mutation receipt'
        assert authority.sessions[ref.session_id].event_stream.since(*watermark)['events'] == []
        refused = await owner.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'aggressive', 'expected_revision': before['runtime_revision'],
            'expected_generation': before['runtime_generation'], 'operation': operation,
            'payload': {'focus': '--aggressive'}}})
        assert refused['error']['message'] == 'unsupported_compress_options', refused
        assert summaries == []
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_canonical_compress_runs_the_live_agents_pre_compress_memory_hook(tmp_path, monkeypatch):
    """Canonical ``/compress`` gives the session's memory providers the same ``on_pre_compress``
    turn the in-process compressor does, and their insight reaches the summarizer."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from agent.compaction.context_compressor import ContextCompressor

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    hooked, summarized = [], []

    class Memory:
        def on_pre_compress(self, messages, **kwargs):
            hooked.append([m['content'] for m in messages])
            return 'PROVIDER_INSIGHT'

    def compress(self, messages, **kw):
        summarized.append(kw.get('memory_context'))
        return [{'role': 'user', 'content': 'summary', '_compressed_summary': True}]

    monkeypatch.setattr(ContextCompressor, '__init__', _record_only_init)
    monkeypatch.setattr(ContextCompressor, 'compress', compress)
    live_agent = SimpleNamespace(_memory_manager=Memory())
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: live_agent,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='hook', source='cli', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    for i in range(4):
        seed_messages(db, ref.session_id, {'role': 'user', 'content': f'question {i}'})
        seed_messages(db, ref.session_id, {'role': 'assistant', 'content': f'answer {i}'})
    before = session_row(db, ref.session_id)
    try:
        await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'compress', 'expected_revision': before['runtime_revision'],
            'expected_generation': before['runtime_generation'], 'operation': 'compress', 'payload': {}}})
        assert hooked and hooked[0][0] == 'question 0' and len(hooked[0]) == 8
        assert summarized and 'PROVIDER_INSIGHT' in summarized[0]
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_input_is_admitted_while_compress_summarizes_but_not_claimed_until_it_commits(tmp_path, monkeypatch):
    """The summarization runs outside the session mutation lock: a submit on the session being
    compressed is admitted at once (a 30 s client RPC timeout must not report it lost), while the
    FIFO claim still waits for the fenced compress commit."""
    import asyncio
    import threading
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_contract import Submission
    from agent.compaction.context_compressor import ContextCompressor

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    summarizing, release = threading.Event(), threading.Event()

    def compress(self, messages, **kw):
        summarizing.set()
        release.wait(10)
        return [{'role': 'user', 'content': 'summary', '_compressed_summary': True}]
    monkeypatch.setattr(ContextCompressor, '__init__', _record_only_init)
    monkeypatch.setattr(ContextCompressor, 'compress', compress)
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='busy', source='cli', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    for i in range(4):
        seed_messages(db, ref.session_id, {'role': 'user', 'content': f'question {i}'})
        seed_messages(db, ref.session_id, {'role': 'assistant', 'content': f'answer {i}'})
    before = session_row(db, ref.session_id)
    try:
        compressing = asyncio.create_task(owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'compress', 'expected_revision': before['runtime_revision'],
            'expected_generation': before['runtime_generation'], 'operation': 'compress', 'payload': {}}}))
        assert await asyncio.to_thread(summarizing.wait, 10)
        receipt = await asyncio.wait_for(authority.submit(owner.actor, Submission(
            'during', ref, {'text': 'typed while compressing'}, 'queue')), 2)
        assert receipt.status == 'queued'
        claim = asyncio.create_task(authority._claim_next(ref, authority.sessions[ref.session_id]))
        await asyncio.sleep(0.2)  # health: allow HX013 -- proves the claim does NOT complete while compress holds the gate
        assert not claim.done(), 'a turn was claimed under a compression still preparing its transcript'
        release.set()
        reply = await asyncio.wait_for(compressing, 10)
        assert reply.get('result', {}).get('operation') == 'compress', reply
        row, _ = await asyncio.wait_for(claim, 10)
        assert row['admission_id'] == receipt.admission_id
        assert row['generation'] == reply['result']['execution_generation'] + 1
    finally:
        release.set()
        await owner.close()


@pytest.mark.asyncio
async def test_a_compress_that_removes_nothing_reports_mains_no_changes_without_writing(tmp_path, monkeypatch):
    """A short session's ``/compress`` (the summarizer protects every message) is main's
    ``No changes from compression: N messages`` report, read-only like a preview: no receipt, no
    revision bump, no ``nothing_to_compress`` error on the wire (FINDINGS row 25)."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from agent.compaction.context_compressor import ContextCompressor

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    monkeypatch.setattr(ContextCompressor, '__init__', _record_only_init)
    monkeypatch.setattr(ContextCompressor, 'compress', lambda self, messages, **kw: messages)
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='short', source='tui', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    seed_messages(db, ref.session_id, {'role': 'user', 'content': 'hi'})
    seed_messages(db, ref.session_id, {'role': 'assistant', 'content': 'hello'})
    before = session_row(db, ref.session_id)
    try:
        reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'noop', 'expected_revision': before['runtime_revision'],
            'expected_generation': before['runtime_generation'], 'operation': 'compress', 'payload': {}}})
        result = reply.get('result') or {}
        assert result.get('status') == 'noop', reply
        assert result['summary']['headline'] == 'No changes from compression: 2 messages', result
        assert result['summary']['noop'] is True and result['summary']['token_line'].endswith('(unchanged)')
        after = session_row(db, ref.session_id)
        assert (after['runtime_revision'], after['runtime_generation']) == (before['runtime_revision'], before['runtime_generation'])
        assert not db.state_meta.list_prefix('gateway.mutation.v1.'), 'a no-op left a mutation receipt'
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_no_op_compress_without_a_resident_agent_estimates_the_stored_prompt_and_tools(tmp_path, monkeypatch):
    """T15: a cold session (no resident agent) prices main's "No changes" report like main's in-process
    /compress: messages plus the system prompt and tool schemas the session sends (its stored prompt
    and tools[] pin), not the messages alone."""
    import json
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from agent.compaction.context_compressor import ContextCompressor
    from agent.model_metadata import estimate_request_tokens_rough

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    monkeypatch.setattr(ContextCompressor, '__init__', _record_only_init)
    monkeypatch.setattr(ContextCompressor, 'compress', lambda self, messages, **kw: messages)
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner', persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='cold', source='tui', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    seed_messages(db, ref.session_id, {'role': 'user', 'content': 'hi'})
    seed_messages(db, ref.session_id, {'role': 'assistant', 'content': 'hello'})
    prompt = 'You are Hermes. ' * 400
    tools = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file. ' * 50,
                                               'parameters': {'type': 'object', 'properties': {}}}}]
    db.sessions.update_system_prompt(ref.session_id, prompt)
    db.sessions.update_tool_pin(ref.session_id, {'version': 'v', 'tools': tools})
    messages = conversation(db, ref.session_id)
    expected = estimate_request_tokens_rough(messages, system_prompt=prompt, tools=tools)
    before = session_row(db, ref.session_id)
    try:
        reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'noop', 'expected_revision': before['runtime_revision'],
            'expected_generation': before['runtime_generation'], 'operation': 'compress', 'payload': {}}})
        result = reply.get('result') or {}
        assert result.get('status') == 'noop', reply
        assert result['summary']['token_line'] == f'Approx request size: ~{expected:,} tokens (unchanged)', \
            json.dumps(result['summary'])
    finally:
        await owner.close()


def test_cold_estimate_resolves_a_legacy_name_list_pin_like_the_restored_agent():
    """T15 review: a legacy pin (a bare name list) is restored to each tool's current definition, so the
    cold estimate must price those definitions too, not the prompt alone (260 vs 1,714)."""
    import json
    from gateway.session_mutation_compress import _request_tokens
    from agent.tool_snapshot import restore_agent_tool_prefix
    from tools.registry import registry

    schema = {'name': 'review_pin_probe', 'description': 'Read a local document. ' * 250,
              'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}
    registry.register(name='review_pin_probe', toolset='review-pin-probe', schema=schema, handler=lambda a, **k: '{}')
    try:
        tools = [{'type': 'function', 'function': dict(schema)}]
        prompt = 'Assistant instructions. ' * 40
        resident = SimpleNamespace(tools=list(tools), _cached_system_prompt=prompt, session_id=None)
        restore_agent_tool_prefix(resident, ['review_pin_probe'])
        messages = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]
        warm = _request_tokens(resident, messages)
        cold = _request_tokens(None, messages, {'system_prompt': prompt, 'tool_names': json.dumps(['review_pin_probe'])})
        modern = _request_tokens(None, messages, {'system_prompt': prompt, 'tool_names': json.dumps({'tools': tools})})
        assert modern == warm
        assert cold == warm, f'legacy pin undercounts: cold={cold}, restored resident={warm}'
    finally:
        registry.deregister('review_pin_probe')
