"""A steer accepted while the claimed turn is still building its agent reaches that agent."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway.session_busy_controls import correct
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit, _wire_turn_agent


class Agent(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._interrupt_requested = False

    def interrupt(self, *args, **kwargs):
        self._interrupt_requested = True


@pytest.mark.asyncio
async def test_steer_before_adoption_reaches_the_rebuilt_agent_not_the_stale_cached_one(tmp_path, monkeypatch):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    stale, fresh = Agent(), Agent()
    cache = {'route': stale}  # the previous turn's reusable agent; this turn rebuilds
    authority.runner._cached_agent_for = cache.get
    claimed, steered = asyncio.Event(), asyncio.Event()
    seen = {}

    async def execute(authority, ref, row):
        claimed.set()
        await asyncio.wait_for(steered.wait(), 5)
        fresh._pending_steer = None
        cache['route'] = fresh
        # The real per-turn wiring runs on the executor thread and calls adopt_agent.
        await asyncio.to_thread(_wire_turn_agent, authority, row['generation'], fresh)
        seen[row['request_id']] = fresh._drain_pending_steer()
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    connection = SimpleNamespace(authority=authority, actor=ACTOR)
    with db:
        await _submit(authority, 'building')
        await asyncio.wait_for(claimed.wait(), 5)
        generation = authority._handle(REF).execution_generation
        for text in ('use the staging db', 'and skip tests'):
            reply = await correct(connection, REF, {'session_id': 's', 'text': text,
                                                    'execution_generation': generation}, verb='steer')
            assert reply['status'] == 'queued'
        steered.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert seen['building'] == 'use the staging db\nand skip tests', 'the acknowledged steer was lost'
        assert stale._pending_steer is None, 'the replaced cached agent must not swallow it'

        # The latch was that generation's: the next turn's agent starts with nothing pending.
        await _submit(authority, 'next')
        steered.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert seen['next'] is None
        assert not authority.pending_steers


@pytest.mark.asyncio
@pytest.mark.parametrize('verb', ['steer', 'redirect'])
async def test_accepted_correction_is_stored_under_the_id_it_was_acknowledged_with(tmp_path, monkeypatch, verb):
    """The Desktop drops its own bubble by this id. Two equal messages joined in one row keep both ids."""
    import threading
    from agent.conversation_loop import _apply_active_turn_redirect
    from agent.voice_turn_route import spoken_steer_row
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    agent = Agent()
    agent._pending_redirect = None
    agent._strip_think_blocks = lambda text: text
    agent._model_request_active = threading.Event()
    agent._model_request_active.set()
    authority.runner._cached_agent_for = {'route': agent}.get
    adopted, corrected = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        await asyncio.to_thread(_wire_turn_agent, authority, row['generation'], agent)
        adopted.set()
        await asyncio.wait_for(corrected.wait(), 5)
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    connection = SimpleNamespace(authority=authority, actor=ACTOR)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(adopted.wait(), 5)
        params = {'session_id': 's', 'text': 'use the staging db',
                  'execution_generation': authority._handle(REF).execution_generation}
        ids = [(await correct(connection, REF, params, verb=verb))['submission_id'] for _ in range(2)]
        if verb == 'steer':
            rows = [spoken_steer_row(agent, agent._drain_pending_steer())]
        else:
            rows = []
            _apply_active_turn_redirect(agent, rows, agent._drain_pending_redirect())
        corrected.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
    assert len(set(ids)) == 2
    assert rows[-1]['display_metadata'] == {'submission_id': ids[0], 'submission_ids': ids}


PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32


@pytest.mark.asyncio
async def test_steer_with_attachments_delivers_captured_media_and_leaves_staged_images(tmp_path, monkeypatch):
    from gateway import session_finite
    from gateway.platforms.base import get_image_cache_dir
    from gateway.session_ingress_media import native_inputs_root
    from persistence.core.errors import AuthorityRefusal

    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr('gateway.run._profile_runtime_scope', lambda _home: nullcontext())  # 'owned' names no home
    agent = Agent()
    authority.runner._cached_agent_for = {'route': agent}.get
    claimed, steered = asyncio.Event(), asyncio.Event()
    seen = {}

    async def execute(authority, ref, row):
        claimed.set()
        await asyncio.wait_for(steered.wait(), 5)
        await asyncio.to_thread(_wire_turn_agent, authority, row['generation'], agent)
        seen[row['request_id']] = agent._drain_pending_steer()
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    staging = get_image_cache_dir()
    staging.mkdir(parents=True, exist_ok=True)
    shot, pending = staging / 'shot.png', staging / 'pending.png'
    shot.write_bytes(PNG)
    pending.write_bytes(PNG + b'other')
    # A composer image staged for the NEXT prompt: a steer must never consume it.
    connection = SimpleNamespace(authority=authority, actor=ACTOR, staged_images={'s': [str(pending)]})
    with db:
        await _submit(authority, 'building')
        await asyncio.wait_for(claimed.wait(), 5)
        generation = authority._handle(REF).execution_generation
        params = {'session_id': 's', 'text': '', 'execution_generation': generation,
                  'attachments': [{'path': str(shot), 'mime': 'image/png'}]}
        with pytest.raises(AuthorityRefusal):
            await correct(connection, REF, dict(params, text='x'), verb='redirect')
        reply = await correct(connection, REF, params, verb='steer')
        assert reply['status'] == 'queued' and reply['text'] == ''
        steered.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
    delivered = seen['building']
    retained = [path for path in native_inputs_root().glob('*/shot.png')]
    assert len(retained) == 1 and retained[0].read_bytes() == PNG
    assert f'vision_analyze using image_url: {retained[0]}' in delivered
    assert str(shot) not in delivered, 'the agent must read the immutable capture, not the staging file'
    assert connection.staged_images == {'s': [str(pending)]} and pending.exists()
