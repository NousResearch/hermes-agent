"""A deferred global model pick reports a session commit even if saving its default fails."""
import asyncio

import pytest

from tests.fixtures.storage_read import session_row
from tests.waiting import async_wait_until

pytest_plugins = ['tests.gateway.test_model_global_persistence']
pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


@pytest.mark.asyncio
@pytest.mark.parametrize('save_fails', [True, False])
async def test_deferred_global_pick_saves_at_boundary_and_reports_failure(model_owner, monkeypatch, save_fails):
    from gateway.session_contract import Submission
    from hermes_cli import model_switch

    owner = model_owner
    started, release = asyncio.Event(), asyncio.Event()
    events, saves = [], []
    before = owner.path.read_bytes()

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'

    persist = model_switch.persist_model_selection

    def save(*args, **kwargs):
        saves.append(True)
        if save_fails:
            raise OSError('private config error must not reach the event')
        return persist(*args, **kwargs)

    monkeypatch.setattr(owner.authority.runner, '_handle_message', handle, raising=False)
    monkeypatch.setattr(model_switch, 'persist_model_selection', save)
    stream = owner.authority.sessions[owner.ref.session_id].event_stream
    publish = stream.publish
    monkeypatch.setattr(stream, 'publish', lambda sid, payload, **k: (
        events.append((k.get('event_type'), payload)), publish(sid, payload, **k))[1])
    try:
        await owner.authority.submit(owner.connection.actor, Submission(
            'running', owner.ref, {'text': 'RUNNING'}, 'queue'))
        await asyncio.wait_for(started.wait(), timeout=10)
        snap = session_row(owner.db, owner.ref.session_id)
        payload = {'model': 'switched', 'scope': 'global'}
        accepted = await owner.pick(payload)
        assert accepted['result']['status'] == 'deferred', accepted
        assert saves == []
        assert owner.path.read_bytes() == before
        assert session_row(owner.db, owner.ref.session_id)['model'] == 'original'
        task = owner.authority.sessions[owner.ref.session_id].task
        release.set()
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=10)

        def outcomes():
            return [p for t, p in events if t == 'session.updated' and p.get('status') == 'refused']

        await async_wait_until(lambda: owner.db.runtime.deferred_pick(owner.ref.session_id) is None,
                               timeout=10, what='the deferred pick settled at the boundary')
        assert session_row(owner.db, owner.ref.session_id)['model'] == 'switched'
        if save_fails:
            await async_wait_until(outcomes, timeout=10, what='partial apply outcome announced')
            outcome = outcomes()[0]
            assert owner.path.read_bytes() == before
            assert outcome.items() >= {'reason': 'storage_unavailable', 'target_model': 'switched',
                                       'model': 'switched', 'provider': 'custom'}.items()
            assert 'session model changed' in outcome.get('note', '').lower()
            assert 'saving the profile default failed' in outcome['note']
            assert 'issue /model <model> --global again' in outcome['note']
            assert 'private config error' not in str(outcome)
        else:
            from hermes_cli.config import read_user_config_raw
            assert read_user_config_raw(owner.path)['model']['default'] == 'switched'
            assert outcomes() == []
        settled_config = owner.path.read_bytes()
        replay = await owner.pick(payload, expected_revision=snap['runtime_revision'],
                                  expected_generation=snap['runtime_generation'])
        assert replay['result'] == accepted['result']
        assert saves == [True]  # Replaying acceptance never retries the config write.
        assert owner.path.read_bytes() == settled_config
    finally:
        release.set()
        task = owner.authority.sessions[owner.ref.session_id].task
        if task is not None:
            await task
