"""Ctrl+C in a classic CLI whose prompt waits behind another turn of its session.

The owner's FIFO is serial: a prompt typed while another turn runs (one this viewer attached into, a
background-process notification, another surface's) is admitted queued, and its ``run_conversation``
waits for the claim. Ctrl+C there stops the turn that is running and takes the waiting prompt back.

Real owner and drain (``initialize_session_authority``), real ``AuthorityConnection.dispatch``, real
``GatewayConnection`` / ``GatewaySessionStore`` / ``GatewayAgent``; the owner writes its frames to the
viewer through the transport its socket would be. Only the admitted turn is stubbed.
"""
import asyncio
import threading
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

# Imported before the home-I/O guard: the drain's lazy import of it probes the checkout root.
import gateway.session_managed_worker

from hermes_cli.gateway_agent import INTERRUPT_SETTLE_SECONDS, GatewayAgent
from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.gateway_session_store import GatewaySessionStore
from tests.gateway.test_canonical_stop_hard_cancel import Agent
from tests.hermes_cli.test_cli_queue_gateway_fifo import TEXT, _Life, _Owners
from tests.waiting import async_wait_until


class _Socket:
    """The viewer's end of the owner's transport: written on the owner's loop, read on the viewer's."""

    def __init__(self, loop):
        self.loop, self.events = loop, asyncio.Queue()

    def write(self, frame):
        self.loop.call_soon_threadsafe(self.events.put_nowait, frame)
        return True

    def close(self):
        pass


class _DrainingOwners(_Owners):
    """``_Owners`` with its FIFO draining and each viewer wired to the owner's event stream."""

    async def start(self, tmp_path, monkeypatch):
        await super().start(tmp_path, monkeypatch)
        del self.current._schedule  # the real drain
        return self

    async def _wire(self, viewer_loop):
        from gateway.session_controls import AuthorityConnection
        socket = _Socket(viewer_loop)
        life = _Life(AuthorityConnection(self.current, socket, {'user_id': 'owner'}), self.loop)
        life.events = socket.events
        self.lives.append(life)
        return life

    @asynccontextmanager
    async def dial(self):
        wired = asyncio.run_coroutine_threadsafe(self._wire(asyncio.get_running_loop()), self.loop)
        yield await asyncio.wrap_future(wired)

    async def other_surface_submits(self, text):
        """Another surface of the same session (a second terminal, the Desktop) sends ``text``."""
        life = await self._wire(self.loop)
        for method, params in (('session.resume', {}), ('prompt.submit', {'submission_id': uuid.uuid4().hex,
                                                                           'text': text})):
            reply = await life.connection.dispatch({'id': 1, 'method': method,
                                                    'params': {'session_id': self.sid, **params}})
            assert 'error' not in reply, reply


class _RunningTurn(Agent):
    """The agent of a stubbed turn: the owner's hard Stop ends the turn."""

    def __init__(self):
        super().__init__()
        self.over = asyncio.Event()

    def hard_interrupt(self, message=None, *, tool_reason=None):
        super().hard_interrupt(message, tool_reason=tool_reason)
        self.over.set()


@asynccontextmanager
async def _prompt_waiting_behind_another_turn(tmp_path, monkeypatch):
    """A viewer attached while its session was idle; another surface's turn then runs, and the
    viewer's own prompt (``TEXT``) waits behind it. Yields the scene; every turn is released after."""
    from gateway import session_finite
    turns, released = {}, asyncio.Event()

    async def execute(authority, ref, row):
        turn = turns[row['payload']['text']] = _RunningTurn()
        authority.adopt_agent(ref.session_id, row['generation'], turn)
        stop, release = asyncio.ensure_future(turn.over.wait()), asyncio.ensure_future(released.wait())
        await asyncio.wait({stop, release}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        stop.cancel()
        release.cancel()
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    owners = await _DrainingOwners().start(tmp_path, monkeypatch)
    conn = GatewayConnection(connect=owners.dial)
    out, worker = {}, None
    try:
        store = GatewaySessionStore(conn)
        await asyncio.to_thread(store.attach, owners.sid)
        await owners.other_surface_submits('ahead')
        await async_wait_until(lambda: 'ahead' in turns, timeout=10, what='the other turn is running')
        agent = await asyncio.to_thread(GatewayAgent, connection=conn, session_id=owners.sid)
        worker = threading.Thread(target=lambda: out.update(agent.run_conversation(TEXT)), daemon=True)
        worker.start()
        await async_wait_until(lambda: [row.status for row in owners.rows()] == ['queued'], timeout=10,
                               what='the typed prompt waits behind the running turn')
        yield SimpleNamespace(owners=owners, agent=agent, turns=turns, out=out, worker=worker)
    finally:
        released.set()
        if worker is not None:
            await asyncio.to_thread(worker.join, INTERRUPT_SETTLE_SECONDS + 5)
        task = owners.current.sessions[owners.sid].task
        if task is not None:
            await asyncio.wait({task}, timeout=10)
        await owners.close(conn)


async def _ctrl_c(agent):
    """Main's Ctrl+C on a running turn (``_tui_handle_ctrl_c``)."""
    from agent.interrupt_compat import request_hard_interrupt
    await asyncio.to_thread(request_hard_interrupt, agent)


@pytest.mark.asyncio
async def test_ctrl_c_stops_the_turn_running_ahead_of_this_viewers_waiting_prompt(tmp_path, monkeypatch):
    """The viewer pumps no frame of the turn ahead of its prompt, so the generation it last heard of is
    an older one: the Stop it sent named that one, the owner refused it (``stale_generation``) and the
    turn ran on, with nothing shown to the user who pressed Ctrl+C."""
    async with _prompt_waiting_behind_another_turn(tmp_path, monkeypatch) as scene:
        await _ctrl_c(scene.agent)
        await async_wait_until(lambda: scene.turns['ahead'].stops == ['hard'], timeout=5,
                               what='the turn running ahead of the waiting prompt is stopped')


@pytest.mark.asyncio
async def test_ctrl_c_takes_back_the_prompt_that_was_still_waiting(tmp_path, monkeypatch):
    """Ctrl+C ends the viewer's turn as interrupted; the prompt it was waiting on stayed queued on the
    owner, which ran it later with no viewer painting it."""
    async with _prompt_waiting_behind_another_turn(tmp_path, monkeypatch) as scene:
        await _ctrl_c(scene.agent)
        # Settled by the owner's own completion of the withdrawn prompt, not by the settle bound.
        await asyncio.to_thread(scene.worker.join, INTERRUPT_SETTLE_SECONDS / 2)
        assert not scene.worker.is_alive(), 'the interrupted turn waited out the settle bound'
        assert scene.out['interrupted'] is True and scene.out['completed'] is False
        rows = [(row.status, row.outcome) for row in scene.owners.rows()]
        assert rows == [('terminal', 'cancelled')], f'the interrupted prompt is still owed a turn: {rows}'
    assert TEXT not in scene.turns, 'the prompt Ctrl+C interrupted ran afterwards'
