"""A managed worker's turn stays adopted until settlement, after ``execute_managed`` already dropped it
from ``_managed_workers``: the profile stop poll must reach it with the registered-worker Stop, not a
positional-message ``interrupt`` call (the TypeError that aborted the stop mid-drain)."""
import queue
from types import SimpleNamespace

import pytest

from gateway.run_runtime import stop_authority_turns
from gateway.session_managed_worker import ManagedWorker
from persistence.core.errors import AuthorityRefusal


def _queued(worker):
    frames = []
    while True:
        try:
            frames.append(worker.commands.get_nowait())
        except queue.Empty:
            return frames


def _authority_with_adopted(worker):
    live = SimpleNamespace(route='r', event_stream=SimpleNamespace(execution={'execution_generation': 3}))
    return SimpleNamespace(sessions={'s': live}, _managed_workers={}, _managed_spawning={},
                           adopted={'s': (3, worker)}, pending_stops={},
                           runner=SimpleNamespace(_running_agents={}))


def test_profile_stop_reaches_an_adopted_managed_worker_once(caplog):
    """Repeated stop polls queue one Stop."""
    worker = ManagedWorker(SimpleNamespace())
    authority = _authority_with_adopted(worker)
    assert stop_authority_turns(authority, in_process=True) == 1
    assert stop_authority_turns(authority, in_process=True) == 1
    assert _queued(worker) == [{'type': 'stop'}]
    assert authority.pending_stops == {}
    assert 'Stop interrupt' not in caplog.text


@pytest.mark.parametrize('arm', ['closing', 'backpressured'])
def test_profile_stop_treats_an_unqueueable_adopted_managed_worker_as_stopped(arm, caplog):
    worker = ManagedWorker(SimpleNamespace())
    if arm == 'closing':
        worker.closed.set()
    else:
        for _ in range(worker.commands.maxsize):
            worker.commands.put_nowait({'type': 'delta', 'text': '.'})
    authority = _authority_with_adopted(worker)
    assert stop_authority_turns(authority, in_process=True) == 1
    assert 'Stop interrupt' not in caplog.text
    if arm == 'closing':
        assert _queued(worker) == []
    else:
        assert worker.stop.is_set() and worker.stopped_at is not None


@pytest.mark.parametrize('arm', ['pipe_failed', 'stopped_then_pipe_failed', 'stopped_then_full'])
def test_user_stop_keeps_the_worker_refusal(arm):
    """``SessionAuthority.interrupt`` reaches ``ManagedWorker.interrupt``: a writer that failed mid-turn
    (``closed``) or a full queue stays a refusal, also on a second Stop."""
    worker = ManagedWorker(SimpleNamespace())
    if arm != 'pipe_failed':
        worker.interrupt()
    if arm == 'stopped_then_full':
        while not worker.commands.full():
            worker.commands.put_nowait({'type': 'delta', 'text': '.'})
    else:
        worker.closed.set()
    with pytest.raises(AuthorityRefusal) as refused:
        worker.interrupt()
    assert refused.value.reason == ('worker_control_backpressure' if arm == 'stopped_then_full' else 'managed_worker_lost')


class _RaisingAgent:
    def hard_interrupt(self, message=None, *, tool_reason=None):
        raise RuntimeError('interrupt failed')


class _BareInterruptAgent:
    def __init__(self):
        self.stopped = False

    def interrupt(self):
        self.stopped = True


def test_shutdown_join_survives_a_raising_interrupt_and_still_stops_the_other_turns():
    """The other turn is still stopped, and the join releases the agent it logged."""
    import asyncio
    from gateway.session_runtime_workers import join_authority_work

    bare = _BareInterruptAgent()

    async def scenario():
        async def turn(done):
            while not done():
                await asyncio.sleep(0)

        def live(done):
            return SimpleNamespace(route='r', task=asyncio.ensure_future(turn(done)),
                                   event_stream=SimpleNamespace(execution={'execution_generation': 3}))
        authority = SimpleNamespace(
            sessions={'a': live(lambda: True), 'b': live(lambda: bare.stopped)},
            adopted={'a': (3, _RaisingAgent()), 'b': (3, bare)}, _managed_workers={}, _managed_spawning={},
            pending_stops={}, runner=SimpleNamespace(_running_agents={}), profile_id='p')
        await asyncio.wait_for(join_authority_work(authority, 5), 10)
        return authority

    authority = asyncio.run(scenario())
    assert bare.stopped
    assert not hasattr(authority, '_stop_interrupt_failures')
