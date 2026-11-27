"""Persisted input provenance reaches a live transport before reply output (#157610)."""
from contextlib import contextmanager

import pytest

from tests.agent import test_synthetic_turn_display_kind as synthetic
from tests.fixtures.storage_read import conversation


@pytest.fixture
def projected_agent_db():
    yield from synthetic.agent_db.__wrapped__()


_build = synthetic._build

try:
    from agent.turn_input import turn_input_sink
except ImportError:  # Old core: no input projection is delivered.
    @contextmanager
    def turn_input_sink(sink, *, owner):
        yield


@pytest.mark.parametrize('kind,metadata', [
    ('internal_notification', {}),
    ('internal_notification', {'completion_admission': 'recorded-note'}),
    ('process_complete', {}), ('async_delegation_complete', {}),
    ('auto_continue', {}), ('hidden', {}), (None, {}),
])
def test_projection_matches_the_actual_persisted_input(projected_agent_db, kind, metadata):
    agent, db, sid = projected_agent_db
    frames = []
    with turn_input_sink(frames.append, owner=agent):
        _build(agent, persist_user_display_kind=kind, persist_user_display_metadata=metadata)
    row, = [r for r in conversation(db, sid) if r['role'] == 'user']
    assert len(frames) == 1, 'the common prologue must publish input provenance before returning'
    assert frames[0]['input_id']
    assert frames[0]['input_row'] == {
        'role': row['role'], 'display_kind': row.get('display_kind'),
        'completion_admission': bool((row.get('display_metadata') or {}).get('completion_admission')),
    }
    assert 'content' not in frames[0]['input_row']


def test_background_review_cannot_publish_the_foreground_input(projected_agent_db):
    from agent.turn_facade import bind_detached_fork_origin
    agent, _, _ = projected_agent_db
    frames = []
    with turn_input_sink(frames.append, owner=agent), bind_detached_fork_origin('memory-review'):
        _build(agent)
    assert frames == []


def test_projection_scope_does_not_leak_to_the_next_turn(projected_agent_db):
    agent, _, _ = projected_agent_db
    first, second = [], []
    with turn_input_sink(first.append, owner=agent):
        _build(agent, persist_user_display_kind='internal_notification')
        with turn_input_sink(second.append, owner=agent):
            _build(agent, user_message='human')
        _build(agent, user_message='another human')
    _build(agent, user_message='outside the scope')
    assert len(first) == 2
    assert len(second) == 1
    assert first[0]['input_row']['display_kind'] == 'internal_notification'
    assert first[1]['input_row']['display_kind'] is None
    assert len({f['input_id'] for f in first + second}) == 3


@pytest.mark.parametrize('background', [False, True])
def test_copied_context_child_cannot_publish_to_parent_sink(projected_agent_db, background):
    from contextvars import copy_context
    from concurrent.futures import ThreadPoolExecutor
    from agent.turn_input import publish_turn_input

    agent, _, _ = projected_agent_db
    frames = []
    row = {'role': 'user', 'display_kind': 'internal_notification'}
    child = object()
    with turn_input_sink(frames.append, owner=agent):
        ctx = copy_context()
        if background:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(ctx.run, publish_turn_input, row, owner=child).result(timeout=10)
        else:
            ctx.run(publish_turn_input, row, owner=child)
        _build(agent, persist_user_display_kind='internal_notification')
    assert len(frames) == 1
    assert frames[0]['input_row']['display_kind'] == 'internal_notification'
