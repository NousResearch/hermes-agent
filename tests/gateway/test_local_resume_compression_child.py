"""Shared fixture: a local conversation compressed twice through the real publish path (LC-12, #139306).

Session lists and the history picker can hand a client the physical id of a compression segment; the
creation receipt lives on the logical owner only. The resume and read behaviours are covered by
``tests/agent/compaction/test_compaction_r4_gateway_properties/test_local_receipt_and_resume_properties.py``;
this module only keeps the builders other gateway and tools tests import (real authority, real SQLite,
real compression publish).
"""
from types import SimpleNamespace

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_read import session_row


def _runner(tmp_path):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return runner


def _compress(db, parent, child, source):
    history = [{'role': 'user', 'content': 'retained'}, {'role': 'assistant', 'content': 'history'}]
    assert db.coordination.try_acquire_compression_lock(session_id=parent, holder='fixture')
    try:
        db.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source=source),
                                             [NewMessage.from_live(m) for m in history],
                                             compression_lock_holder='fixture')
    finally:
        db.coordination.release_compression_lock(session_id=parent, holder='fixture')


async def _compressed(tmp_path, monkeypatch):
    from gateway import run
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    authority = await initialize_session_authority(_runner(tmp_path), profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read'}), 'socket')
    ref = create_local_session(authority, actor, dict(request_id='lc12', source='gui', cwd=str(tmp_path),
                                                      model='frozen', toolsets=[]))
    live = authority.sessions[ref.session_id]
    store = authority.runner.session_store
    for parent, child in ((ref.session_id, 'child-1'), ('child-1', 'child-2')):
        # The gateway turn path: the turn re-stamps its row's routing peer (run_turn_persistence),
        # the compression split publishes the child, and the split sync re-stamps the child
        # (run_turn_runner), which stores the canonical row as ``source='local'``.
        store._record_gateway_session_peer(parent, live.route, live.source)
        _compress(authority.persistence, parent, child, session_row(authority.persistence, parent)['source'])
        store._record_gateway_session_peer(child, live.route, live.source)
    source = session_row(authority.persistence, 'child-2')['source']
    return SimpleNamespace(tmp_path=tmp_path, owner=ref.session_id, source=source, warm=authority)


async def _cold(compressed):
    from gateway.session_authority import initialize_session_authority
    return await initialize_session_authority(_runner(compressed.tmp_path), profile_id='fixture',
                                              instance_id='second')
