"""Visible-silence floor: one lightweight "still working" signal when a live turn goes
quiet for longer than ``display.visible_silence_notice_seconds`` (t_ff9c6e49).

Defect class (2026-12-07 incident): every opt-in lane (tool progress, interim messages,
periodic heartbeat) is off by operator config, and a 49.5-minute live-but-alive turn left
the chat bare-silent with only a stale status line. The floor is the backstop that stays
armed exactly when the periodic heartbeat lane is OFF.

Harness note: the heartbeat tests in ``test_busy_session_ack.py`` build a partial
``GatewayRunner`` via ``object.__new__``; this file does the same for the silence watcher
on ``GatewayTurnProgressMixin`` (reached through ``TurnRunner``).
"""

import asyncio
import time
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.turn_context import TurnContext


def _make_runner(adapter, *, agent=None, heartbeat_mode="off", threshold=0.15, bind_agent=True):
    """Partial runner + turn context wired for the silence watcher.

    ``heartbeat_mode`` mirrors ``_display_surface_mode("long_running_notifications")``:
    "off" disarms the periodic heartbeat, which is what arms the floor.

    ``bind_agent=False`` reproduces the PRODUCTION spawn state: ``agent_holder[0]`` is still
    None when the watcher task is created (``run_turn.py`` spawns the liveness lanes one line
    before ``run_sync`` binds the agent at ``run_turn_runner.py:610``), and the session's slot
    only publishes ``turn.agent`` after that bind (``run_turn.py:1083`` waits for the holder,
    ``:1094`` publishes). The slot stand-in below stays consistent with the holder for exactly
    that reason — a fixture that pre-binds what production leaves empty certifies nothing about
    spawn-time ordering (review round 1, finding 1).
    """
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._draining = runner._restart_requested = False
    runner._delivery_adapter_for = lambda source: adapter
    runner._agent_activity_summary = staticmethod(lambda agent: None)

    agent = agent if agent is not None else MagicMock(name="agent")

    ctx = TurnContext(
        source=SimpleNamespace(chat_id="chat-1", platform="matrix"),
        session_key="***",
        _run_still_current=lambda: True,
    )

    def _peek(sk):
        # Slot state mirrors production ordering: the turn's agent appears only once the
        # holder is bound (run_turn.py:1083-1094), never before.
        _a = ctx.agent_holder[0]
        return SimpleNamespace(turn=SimpleNamespace(agent=_a)) if _a is not None else None

    runner._peek_session_state = _peek
    if bind_agent:
        ctx.agent_holder[0] = agent
    ctx._status_adapter_pinned = adapter

    turn_runner = object.__new__(TurnRunner)
    turn_runner._runner = runner
    turn_runner._ctx = ctx

    disp = MagicMock(name="disp")
    disp._display_surface_mode.return_value = heartbeat_mode
    disp.resolve_display_setting.return_value = threshold
    disp._generic_status_phrase.return_value = "still working on it"
    return runner, turn_runner, ctx, disp


async def _stalled_executor():
    """The executor task of a turn that is still running (never finishes on its own)."""
    await asyncio.Event().wait()


class TestVisibleSilenceFloor:
    @pytest.mark.asyncio
    async def test_long_stall_delivers_exactly_one_signal(self):
        """The user-visible outcome for an injected long stall: one bubble, then quiet."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="floor-1"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=0.15)

        worker = asyncio.create_task(_stalled_executor())
        try:
            await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 5)
        finally:
            worker.cancel()

        assert adapter.send.await_count == 1
        sent_text = adapter.send.await_args.kwargs.get("content") or adapter.send.await_args.args[1]
        assert "Working" in sent_text  # t("gateway.progress.working_heartbeat")

    @pytest.mark.asyncio
    async def test_short_turn_never_fires(self):
        """A turn that ends before the threshold must not produce the signal."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="x"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=10.0)

        worker = asyncio.create_task(asyncio.sleep(0))
        await worker  # executor finished → the run no longer owns the live turn
        await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 2)

        adapter.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_signal_fires_at_most_once_even_across_resets(self):
        """Delivered text resets the clock, but the cap is one signal per turn."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="floor-1"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=0.15)

        worker = asyncio.create_task(_stalled_executor())
        try:
            task = asyncio.create_task(turn_runner._watch_visible_silence(disp, ctx, [worker]))
            await asyncio.sleep(0.05)  # health: allow HX013 -- the threshold window IS the behaviour: touch lands inside the first window, below threshold
            assert adapter.send.await_count == 0  # below threshold so far
            turn_runner._touch_visible_text()      # a progress bubble landed
            await asyncio.wait_for(task, 5)
        finally:
            worker.cancel()

        assert adapter.send.await_count == 1

    @pytest.mark.asyncio
    async def test_delivered_text_delays_the_signal_past_the_first_window(self):
        """A touch at 0.5×threshold pushes the fire past the ORIGINAL deadline."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="floor-1"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=0.2)

        worker = asyncio.create_task(_stalled_executor())
        started = time.monotonic()
        try:
            task = asyncio.create_task(turn_runner._watch_visible_silence(disp, ctx, [worker]))
            await asyncio.sleep(0.1)  # health: allow HX013 -- the threshold window IS the behaviour: the reset must land at ~0.5x threshold
            turn_runner._touch_visible_text()
            await asyncio.wait_for(task, 5)
        finally:
            worker.cancel()

        assert time.monotonic() - started >= 0.25  # fired after the reset window, not at 0.2
        assert adapter.send.await_count == 1

    @pytest.mark.asyncio
    async def test_heartbeat_lane_armed_disarms_the_floor(self):
        """long_running_notifications ON means the periodic lane already breaks silence."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="x"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, heartbeat_mode="raw", threshold=0.1)

        worker = asyncio.create_task(_stalled_executor())
        try:
            await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 2)
        finally:
            worker.cancel()

        adapter.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_zero_threshold_disables(self):
        """display.visible_silence_notice_seconds: 0 is the documented off switch."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="x"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=0)

        worker = asyncio.create_task(_stalled_executor())
        try:
            await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 2)
        finally:
            worker.cancel()

        adapter.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_floor_cancelled_when_the_run_loses_the_turn(self):
        """A /new rebind mid-silence must stop the floor (same guard as the heartbeat)."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="x"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=0.1)

        worker = asyncio.create_task(_stalled_executor())
        try:
            task = asyncio.create_task(turn_runner._watch_visible_silence(disp, ctx, [worker]))
            await asyncio.sleep(0.02)  # health: allow HX013 -- the drain must begin inside the threshold window; the guard is checked per tick
            _runner._draining = True  # drain notice owns the chat now (#10990 parity)
            await asyncio.wait_for(task, 5)
        finally:
            worker.cancel()

        adapter.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_signal_joins_cleanup_progress_when_enabled(self):
        """With cleanup_progress on, the floor bubble is deleted after a successful answer."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="floor-9"))
        _runner, turn_runner, ctx, disp = _make_runner(adapter, threshold=0.1)
        ctx._cleanup_progress = True

        worker = asyncio.create_task(_stalled_executor())
        try:
            await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 5)
        finally:
            worker.cancel()

        assert "floor-9" in ctx._cleanup_msg_ids

    @pytest.mark.asyncio
    async def test_agent_bound_after_spawn_still_fires(self):
        """Production ordering (review round 1, finding 1): the watcher task is created at
        ``run_turn.py:2077`` while ``agent_holder[0]`` stays None until ``run_sync`` binds it a
        line later (``run_turn_runner.py:610``). An unbound agent is a WAIT, not a stop — the
        floor must ride out the bind and still fire exactly once for the injected stall.
        Dead at head: the guard ran before the first sleep, so the watcher returned at t≈0."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="floor-1"))
        agent = MagicMock(name="agent")
        _runner, turn_runner, ctx, disp = _make_runner(
            adapter, agent=agent, threshold=0.15, bind_agent=False)

        async def _bind_later():
            await asyncio.sleep(0.05)  # health: allow HX013 -- the bind-after-spawn delay IS the production ordering under test
            ctx.agent_holder[0] = agent  # mirrors _wire_turn_agent_callbacks

        worker = asyncio.create_task(_stalled_executor())
        binder = asyncio.create_task(_bind_later())
        try:
            await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 5)
        finally:
            worker.cancel()
            binder.cancel()

        assert adapter.send.await_count == 1, (
            "FLOOR DEAD: with the production agent-binding ordering the watcher returned on its "
            f"first tick (guard False while agent_holder[0] is None); send_count="
            f"{adapter.send.await_count}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_shape", ["executor_done", "draining", "restart_requested"])
    async def test_unbound_wait_stops_on_dead_turn_shapes(self, stop_shape):
        """The wait-while-unbound branch must keep every stop verdict the guard owns: while no
        agent is bound, a finished executor or drain/restart (#10990) still ends the floor. The
        binding race must never turn into a bubble for a turn that already ended."""
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="x"))
        runner, turn_runner, ctx, disp = _make_runner(
            adapter, threshold=0.1, bind_agent=False)

        if stop_shape == "executor_done":
            worker = asyncio.create_task(asyncio.sleep(0))
            await worker
        else:
            worker = asyncio.create_task(_stalled_executor())
            setattr(runner, f"_{stop_shape}", True)
        try:
            await asyncio.wait_for(turn_runner._watch_visible_silence(disp, ctx, [worker]), 5)
        finally:
            worker.cancel()

        adapter.send.assert_not_awaited()


class TestLivenessSpawnGate:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("quiet_shape", ["scheduled_heartbeat", "muted_wake", "bot_peer"])
    async def test_quiet_turn_shapes_spawn_no_liveness_tasks(self, quiet_shape, monkeypatch):
        adapter = MagicMock()
        adapter.send = AsyncMock()
        _runner, turn_runner, ctx, disp = _make_runner(adapter)

        if quiet_shape == "scheduled_heartbeat":
            ctx.scheduled_heartbeat = True
        elif quiet_shape == "muted_wake":
            ctx.mute_notification_reply = True
        else:
            import gateway.bot_peer_notices as bpn
            monkeypatch.setattr(bpn, "automatic_notices_allowed", lambda source: False)

        heartbeat, silence = turn_runner.start_turn_liveness_notices(disp, ctx, [None])
        assert heartbeat is None and silence is None
        adapter.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_ordinary_turn_spawns_both_lanes(self):
        adapter = MagicMock()
        _runner, turn_runner, ctx, disp = _make_runner(adapter, heartbeat_mode="off")

        heartbeat, silence = turn_runner.start_turn_liveness_notices(disp, ctx, [None])
        try:
            assert heartbeat is not None and silence is not None
            # Heartbeat is armed-off in this fixture, so it settles immediately; the floor
            # stays parked below its threshold until cancelled by turn cleanup.
            await asyncio.wait_for(heartbeat, 2)
        finally:
            for task in (heartbeat, silence):
                if task is not None and not task.done():
                    task.cancel()


class TestVisibleTextTouchPoints:
    @pytest.mark.asyncio
    async def test_progress_send_success_touches_the_clock(self):
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="p-1"))
        _runner, turn_runner, ctx, _disp = _make_runner(adapter)
        st = turn_runner._progress_edit_state(adapter)
        st.can_edit = True

        assert ctx.visible_text_at[0] is None
        result = await turn_runner._send_progress_text(st, "🔍 searching")
        assert result.success
        assert ctx.visible_text_at[0] is not None

    @pytest.mark.asyncio
    async def test_progress_edit_success_touches_the_clock(self):
        adapter = MagicMock()
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        _runner, turn_runner, ctx, _disp = _make_runner(adapter)
        st = turn_runner._progress_edit_state(adapter)
        st._edit_accepts_metadata = False

        await turn_runner._edit_progress_message(st, "m-1", "line")
        assert ctx.visible_text_at[0] is not None

    @pytest.mark.asyncio
    async def test_failed_progress_send_does_not_touch(self):
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=False, message_id=None))
        _runner, turn_runner, ctx, _disp = _make_runner(adapter)
        st = turn_runner._progress_edit_state(adapter)

        await turn_runner._send_progress_text(st, "🔍 searching")
        assert ctx.visible_text_at[0] is None

    def test_status_lane_success_future_touches(self):
        _runner, turn_runner, ctx, _disp = _make_runner(MagicMock())
        fut = asyncio.Future()
        fut.set_result(SimpleNamespace(success=True, message_id="s-1"))
        turn_runner._touch_from_future(fut)
        assert ctx.visible_text_at[0] is not None

    @pytest.mark.asyncio
    async def test_status_callback_wires_the_touch_on_delivery(self):
        """Wiring pin: ``_status_callback_sync`` registers the touch on its scheduled send, so a
        delivered status update (the 💭 lane) resets the silence-floor clock."""
        _runner, turn_runner, ctx, _disp = _make_runner(MagicMock())
        ctx.user_config = {}
        fut = asyncio.Future()

        def _capture(coro, msg, loop=None):  # capture the scheduled status send; close the stand-in coro
            coro.close()
            return fut

        turn_runner._schedule = _capture

        turn_runner._status_callback_sync("status", "checking the registry")
        assert ctx.visible_text_at[0] is None  # scheduled, not yet delivered

        fut.set_result(SimpleNamespace(success=True, message_id="s-2"))
        await asyncio.sleep(0)  # done-callbacks run on the loop
        assert ctx.visible_text_at[0] is not None  # delivered → touched

    def test_status_lane_failure_future_does_not_touch(self):
        _runner, turn_runner, ctx, _disp = _make_runner(MagicMock())
        fut = asyncio.Future()
        fut.set_result(SimpleNamespace(success=False, message_id=None))
        turn_runner._touch_from_future(fut)
        assert ctx.visible_text_at[0] is None

    @pytest.mark.asyncio
    async def test_interim_status_send_failure_does_not_reset_the_clock(self):
        """Wiring pin (review round 1, finding 2): ``_send_status_text`` (interim-assistant /
        background-review lane) must key the floor reset on DELIVERY, not on the send attempt —
        the sibling lane at ``_status_callback_sync`` already does. Dead at head: the seam
        touched before scheduling, so a failed send delivered nothing yet pushed the one floor
        signal out by a full threshold (fail-open in the backstop)."""
        _runner, turn_runner, ctx, _disp = _make_runner(MagicMock())
        futs = []

        def _capture(coro, log_message, loop=None):  # capture the scheduled sends; close the stand-ins
            with suppress(AttributeError):
                coro.close()
            fut = asyncio.Future()
            futs.append(fut)
            return fut

        turn_runner._schedule = _capture

        turn_runner._send_status_text("checking the registry", None, "interim send")
        assert len(futs) == 1
        assert ctx.visible_text_at[0] is None  # scheduled, not yet delivered

        futs[0].set_result(SimpleNamespace(success=False, message_id=None))
        await asyncio.sleep(0)  # done-callbacks run on the loop
        assert ctx.visible_text_at[0] is None  # failed delivery: no reset

        turn_runner._send_status_text("landed at last", None, "interim send 2")
        futs[1].set_result(SimpleNamespace(success=True, message_id="s-3"))
        await asyncio.sleep(0)
        assert ctx.visible_text_at[0] is not None  # delivered: resets the floor clock
