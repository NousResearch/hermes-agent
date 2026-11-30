"""A profile stop hard-interrupts every adopted agent through ``request_hard_interrupt``, which falls
back to the legacy ``interrupt(message)`` ABI. A managed worker's turn stays adopted until settlement,
after ``execute_managed`` has already dropped it from ``_managed_workers``: the next stop poll must
reach it without a TypeError (which aborted the profile stop mid-drain) and without a closed-pipe error."""
import queue
from types import SimpleNamespace

from gateway.run_runtime import stop_authority_turns
from gateway.session_managed_worker import ManagedWorker


def _queued(worker):
    frames = []
    while True:
        try:
            frames.append(worker.commands.get_nowait())
        except queue.Empty:
            return frames


def _authority_with_adopted(worker):
    """The settlement window: the session still executes generation 3 and ``adopted`` names the
    worker, but ``execute_managed``'s finally already removed it from ``_managed_workers``."""
    live = SimpleNamespace(route='r', event_stream=SimpleNamespace(execution={'execution_generation': 3}))
    return SimpleNamespace(sessions={'s': live}, _managed_workers={}, _managed_spawning={},
                           adopted={'s': (3, worker)}, pending_stops={},
                           runner=SimpleNamespace(_running_agents={}))


def test_profile_stop_reaches_an_adopted_managed_worker_without_raising():
    worker = ManagedWorker(SimpleNamespace())
    authority = _authority_with_adopted(worker)
    assert stop_authority_turns(authority, in_process=True) == 1
    assert _queued(worker) == [{'type': 'stop'}]
    assert authority.pending_stops == {}


def test_profile_stop_treats_a_closed_adopted_managed_worker_as_stopped():
    worker = ManagedWorker(SimpleNamespace())
    worker.closed.set()  # close() began: control() refuses with managed_worker_lost
    authority = _authority_with_adopted(worker)
    assert stop_authority_turns(authority, in_process=True) == 1
    assert _queued(worker) == []


class _RaisingAgent:
    def hard_interrupt(self, message=None, *, tool_reason=None):
        raise RuntimeError('interrupt failed')


class _BareInterruptAgent:
    """An agent-like surface off the documented ABI: ``interrupt()`` takes no message."""

    def __init__(self):
        self.stopped = False

    def interrupt(self):
        self.stopped = True


def test_shutdown_join_survives_a_raising_interrupt_and_still_stops_the_other_turns():
    """``join_authority_work`` (what ``settle_gateway_runtime`` awaits in ``stop()``) must not abort
    on one agent's raising interrupt: the other turn is still stopped and the join returns."""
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

    asyncio.run(scenario())
    assert bare.stopped
