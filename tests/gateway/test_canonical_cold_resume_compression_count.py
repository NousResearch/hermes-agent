"""A canonical cold ``session.resume`` reports the committed-compaction count the stored row carries.

Desktop and the TUI resume through ``AuthorityConnection.resume`` -> ``snapshot_info`` -> ``snapshot_usage``. After
a restart no agent is bound and the live session's in-memory count is 0, so the stored row is the only witness of
the compactions the conversation already went through (``sessions.compression_count``, #146153). The reply's
``usage.compressions`` must carry it, beside the row's real token totals (a count sent alone would blank them on a
client that treats ``usage`` as the session's whole snapshot), and a count this process already holds live (a
compaction published before its row write landed) still wins when it is higher.

Zero mocks: the real owner (``SessionAuthority`` over a real SQLite store), the real ``session.create`` /
``session.resume`` RPCs and the real storage writers for the row. One owner serves every generated example (the
banner inventory it builds on the first resume is cached), each example on a fresh chat.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from gateway.session_contract import SessionRef
from tests.fixtures.storage_seed import seed_messages, seed_usage
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle  # autouse closer

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home

_SETTINGS = settings(max_examples=10, deadline=None,
                     suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_CHATS = itertools.count()


@contextlib.contextmanager
def _owner(home: Path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(json.dumps({'model': {'default': 'm'}}))
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(run, '_hermes_home', home)
    store = SessionStore(home / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _handle_message=None, _peek_session_state=lambda key: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    persistence = storage_handle(home)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner', persistence=persistence,
                                 epoch=persistence.runtime.begin_epoch(instance_id='owner'))
    runner.session_authority = authority
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    loop = asyncio.new_event_loop()
    try:
        yield loop, authority, owner
    finally:
        loop.run_until_complete(owner.close())
        loop.close()
        store.close_all_db_handles()  # the storage handle closes with the imported autouse fixture


async def _call(owner, method, **params):
    response = await owner.dispatch({'id': params.get('request_id', method), 'method': method, 'params': params})
    assert 'error' not in response, response
    return response['result']


async def _cold_resume(authority, owner, cwd: Path, *, stored: int, live: int, tokens: tuple[int, int]):
    """Create a chat, give its row ``stored`` compactions and ``tokens`` (input, output), drop its in-memory
    record and attachment (a restart), optionally hold ``live`` compactions on the remounted live session, then
    resume it. Returns the row's count as stored and the resume reply."""
    created = await _call(owner, 'session.create', request_id=f'chat-{next(_CHATS)}', source='tui', cwd=str(cwd),
                          toolsets=[], model='m')
    sid = created['session_id']
    seed_messages(authority.persistence, sid, {'role': 'user', 'content': 'hi'},
                  {'role': 'assistant', 'content': 'hello'})
    if any(tokens):
        seed_usage(authority.persistence, sid, input_tokens=tokens[0], output_tokens=tokens[1], model='m')
    authority.persistence.lineage.set_compression_count(sid, stored)
    row_count = authority.persistence.lineage.compression_count(sid)
    authority.sessions.pop(sid, None)  # a restart: no live record, no agent
    owner.subscriptions.pop(sid, None)
    if live:
        await _call(owner, 'session.resume', session_id=sid, omit_messages=True)
        authority.sessions[sid].compression_count = live
        owner.subscriptions.pop(sid, None)
    result = await _call(owner, 'session.resume', session_id=sid, omit_messages=True)
    assert authority.agent(SessionRef(authority.profile_id, sid)) is None
    return row_count, result


def _usage(result: dict) -> dict:
    info = result.get('info') or {}
    return info.get('usage') or result.get('usage') or {}


def test_cold_canonical_resume_reports_the_rows_count_beside_its_totals(tmp_path, monkeypatch):
    with _owner(tmp_path / 'home', monkeypatch) as (loop, authority, owner):
        @_SETTINGS
        @given(stored=st.integers(min_value=0, max_value=500),
               tokens=st.tuples(st.integers(min_value=0, max_value=10**6), st.integers(min_value=0, max_value=10**6)))
        def check(stored, tokens):
            row_count, result = loop.run_until_complete(
                _cold_resume(authority, owner, tmp_path, stored=stored, live=0, tokens=tokens))
            usage = _usage(result)
            assert row_count == stored
            assert usage.get('compressions') == stored, usage
            # The row's real totals ride with the count, never blanked by it.
            assert (usage.get('input'), usage.get('output'), usage.get('total')) == (tokens[0], tokens[1], sum(tokens))

        check()


def test_a_live_count_this_process_holds_takes_precedence_when_higher(tmp_path, monkeypatch):
    with _owner(tmp_path / 'home', monkeypatch) as (loop, authority, owner):
        @_SETTINGS
        @given(stored=st.integers(min_value=0, max_value=50), live=st.integers(min_value=1, max_value=50))
        def check(stored, live):
            _, result = loop.run_until_complete(
                _cold_resume(authority, owner, tmp_path, stored=stored, live=live, tokens=(3, 4)))
            assert _usage(result).get('compressions') == max(stored, live)

        check()
