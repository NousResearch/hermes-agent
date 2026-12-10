"""An interrupted turn that outlives chat()'s post-interrupt wait must stop before the next turn starts.

Context compression ignores ordinary interrupts, so a message typed during a long summary call
leaves the worker alive after the wait and chat() stops watching it. The re-queued message used to
start a second ``run_conversation`` on the same agent right away: its session turn lease wait
aborted on the old turn's interrupt flag and cleared it, so the old turn ran its whole task and the
user's message was reported as not processed.

These drive the real ``HermesCLI.chat`` and the real ``AIAgent.run_conversation`` facade with its
durable turn lease; only the inner turn loop is replaced by one that sits in "compression".
"""

from __future__ import annotations

import queue
import sys
import threading
from unittest.mock import patch

import pytest

from tests.hermes_cli.test_cli_interrupt_ack_race import _make_cli

INTERRUPT = "operator note: stop and read notes.txt"
COMPRESSED = [{"role": "user", "content": "[summary of 80 earlier messages]"},
              {"role": "assistant", "content": "read notes.txt"}]


class _Scenario:
    """Turn 1 sits in interrupt-shielded compression until ``release`` is set, then does what the
    real loop does at its next check: stop if the interrupt flag is still set, else keep working.

    ``release`` fires only once the second chat() is underway, from the seam each version reaches
    there: the base clears the old turn's interrupt from the lease wait, the fix joins the old worker.
    """

    def __init__(self, rotate_to=None, steer_during_wait=None, typed_during_wait=None):
        from hermes_state import SessionDB
        from run_agent import AIAgent

        self.cli = _make_cli()
        self.agent = AIAgent(
            base_url="http://127.0.0.1:9/v1", api_key="test", model="test/model", provider="custom",
            quiet_mode=True, session_db=SessionDB(), session_id=self.cli.session_id, platform="cli",
            skip_context_files=True, skip_memory=True, enabled_toolsets=[],
        )
        self.cli.agent = self.agent
        self.cli._interrupt_queue = queue.Queue()
        self.cli._pending_input = queue.Queue()
        self.cli.conversation_history = [{"role": "user", "content": f"old {i}"} for i in range(80)]
        self.in_compression = threading.Event()
        self.release = threading.Event()
        self.second_chat = threading.Event()
        self.turns: list[dict] = []
        self.worker = None
        self.rotate_to = rotate_to  # compression published a child session before the monitor gave up
        self.overlapped = False
        self.steer_during_wait = steer_during_wait  # a /steer typed while the next chat() waits
        self.typed_during_wait = typed_during_wait  # a plain message typed while the next chat() waits
        clear = self.agent.clear_interrupt

        def clear_interrupt(*args, **kwargs):
            result = clear(*args, **kwargs)
            if self.second_chat.is_set():
                self.release.set()
            return result

        self.agent.clear_interrupt = clear_interrupt
        self.interrupted = threading.Event()  # set once chat()'s monitor interrupts the agent
        interrupt = self.agent.interrupt

        def interrupt_agent(*args, **kwargs):
            result = interrupt(*args, **kwargs)
            self.interrupted.set()
            return result

        self.agent.interrupt = interrupt_agent

    def loop(self, agent, user_message, system_message, history, *args, **kwargs):
        self.turns.append({"user": user_message, "history": list(history or [])})
        if len(self.turns) > 1:
            self.overlapped = self.overlapped or bool(self.worker and self.worker.is_alive())
            self.release.set()
            if self.typed_during_wait:
                # A real turn's first model call: the monitor polls its queue meanwhile and would
                # interrupt with anything waiting there.
                self.interrupted.wait(timeout=0.5)
                if agent._interrupt_requested:  # the loop's interrupt check stops the turn
                    return {"final_response": "Operation interrupted.", "messages": list(history or []),
                            "api_calls": 0, "completed": False, "interrupted": True}
            return {"final_response": "done", "messages": list(history or []), "api_calls": 1, "completed": True}
        self.worker = threading.current_thread()
        join = self.worker.join

        def joined(timeout=None):
            if not self.second_chat.is_set():
                return None  # chat()'s 10 s post-interrupt wait passes at once: the worker outlives it
            if self.steer_during_wait and not self.release.is_set():
                self.agent.steer(self.steer_during_wait)
            if self.typed_during_wait and not self.release.is_set():
                # The TUI still shows the agent busy, so Enter routes it to the interrupt queue.
                self.interrupted.clear()  # only an interrupt from the waited-for turn's monitor counts now
                self.cli._interrupt_queue.put(self.typed_during_wait)
            self.release.set()
            return join(timeout)

        self.worker.join = joined
        if self.rotate_to:
            agent.session_id = self.rotate_to
        self.cli._interrupt_queue.put(INTERRUPT)  # typed while the summary call runs
        self.release.wait()
        stopped = bool(agent._interrupt_requested)
        self.turns[0]["stopped_by_interrupt"] = stopped
        result = {"final_response": "", "messages": list(COMPRESSED), "api_calls": 1,
                  "completed": not stopped, "interrupted": stopped}
        leftover = agent._drain_leftover_steer()  # what agent/turn_finalizer.py hands back
        return {**result, "pending_steer": leftover} if leftover else result

    def patches(self):
        cli = self.cli
        return (
            patch("agent.conversation_loop.run_conversation", self.loop),
            patch.object(cli, "_ensure_runtime_credentials", return_value=True),
            patch.object(cli, "_resolve_turn_agent_config", return_value={
                "signature": cli._active_agent_route_signature, "model": None, "runtime": None,
                "request_overrides": None}),
            patch.object(cli, "_init_agent", return_value=True),
        )


@pytest.mark.parametrize("rotate_to", [None, "compressed-child"])
def test_requeued_message_runs_after_the_interrupted_turn_stops(rotate_to):
    s = _Scenario(rotate_to)
    p_loop, p_creds, p_route, p_init = s.patches()
    try:
        with p_loop, p_creds, p_route, p_init:
            s.cli.chat("long task that triggers compression")
            assert s.worker is not None and s.worker.is_alive()
            pending = s.cli._pending_input.get_nowait()
            assert pending == INTERRUPT
            s.second_chat.set()
            response = s.cli.chat(pending)
    finally:
        s.release.set()

    assert not s.overlapped, "the next turn started while the interrupted turn still ran"
    assert s.turns[0]["stopped_by_interrupt"] is True, "the interrupted turn ran on after its interrupt was cleared"
    assert [t["user"] for t in s.turns[1:]] == [INTERRUPT]
    assert s.turns[1]["history"] == COMPRESSED, "the next turn did not start from the old turn's final transcript"
    assert response == "done"
    assert s.agent._interrupt_requested is False


def test_wedged_turn_keeps_its_stop_and_the_message_stays_queued():
    """Past the bound no second turn starts on the busy agent; the user is told and the message waits."""
    s = _Scenario()
    p_loop, p_creds, p_route, p_init = s.patches()
    printed: list[str] = []
    cli_mod = sys.modules["cli"]
    try:
        with p_loop, p_creds, p_route, p_init, patch("agent.turn_facade_lease.LEASE_WAIT_SECONDS", 0.3):
            s.cli.chat("long task that triggers compression")
            pending = s.cli._pending_input.get_nowait()
            assert s.worker is not None
            # The worker never stops on its own now: joins from the second chat() do not release it.
            s.worker.join = lambda timeout=None: None
            s.second_chat.set()
            with patch.object(cli_mod, "_cprint", side_effect=lambda text="", *a, **k: printed.append(str(text))):
                assert s.cli.chat(pending) is None
            assert s.agent._interrupt_requested is True, "the old turn lost its stop request"
            assert len(s.turns) == 1, "a second turn started on the agent that still runs the first"
            assert s.cli._pending_input_items() == [pending]
            assert any("Waiting for the interrupted turn" in line for line in printed)
    finally:
        s.release.set()


def test_a_steer_the_stopping_turn_never_absorbed_still_reaches_the_model():
    """A /steer typed while chat() waits lands on the stopping turn, whose finalizer hands it back in
    ``pending_steer`` after its render already ran: it is queued as the next turn, never dropped."""
    steer = "also check todo.md"
    s = _Scenario(steer_during_wait=steer)
    p_loop, p_creds, p_route, p_init = s.patches()
    try:
        with p_loop, p_creds, p_route, p_init:
            s.cli.chat("long task that triggers compression")
            pending = s.cli._pending_input.get_nowait()
            s.second_chat.set()
            assert s.cli.chat(pending) == "done"
    finally:
        s.release.set()

    assert [t["user"] for t in s.turns[1:]] == [INTERRUPT]
    assert [str(item) for item in s.cli._pending_input_items()] == [steer], \
        "the steer the stopping turn handed back was dropped"


def test_a_message_typed_during_the_wait_is_answered_after_the_waited_message():
    """A message typed while the "Waiting" notice is up must not stop the message being waited for:
    both are answered, in the order they were typed."""
    third = "and then summarize notes.txt"
    s = _Scenario(typed_during_wait=third)
    p_loop, p_creds, p_route, p_init = s.patches()
    try:
        with p_loop, p_creds, p_route, p_init:
            s.cli.chat("long task that triggers compression")
            pending = s.cli._pending_input.get_nowait()
            s.second_chat.set()
            assert s.cli.chat(pending) == "done", "the waited-for message was stopped before it started"
            queued = s.cli._pending_input_items()
            assert queued == [third], "the message typed during the wait was not queued behind it"
            assert s.cli.chat(queued[0]) == "done"
    finally:
        s.release.set()

    assert [t["user"] for t in s.turns[1:]] == [INTERRUPT, third]


def test_a_turn_that_ends_between_abandonment_and_render_hands_its_steer_on_once():
    """The worker the monitor gave up on can still finish before the render reads its result: the
    leftover steer is delivered by whichever of the render and the next chat() sees it first, once."""
    steer = "also check todo.md"
    s = _Scenario()
    p_loop, p_creds, p_route, p_init = s.patches()
    settle = s.cli._chat_settle_turn

    def worker_finishes_then_settle(turn):
        s.agent.steer(steer)
        s.release.set()
        threading.Thread.join(s.worker, 5)  # the real join: the patched one passes at once here
        return settle(turn)

    try:
        with p_loop, p_creds, p_route, p_init, patch.object(s.cli, "_chat_settle_turn", worker_finishes_then_settle):
            s.cli.chat("long task that triggers compression")
        assert not s.worker.is_alive()
        assert s.cli._pending_input.get_nowait() == INTERRUPT
        with p_loop, p_creds, p_route, p_init:
            s.second_chat.set()
            assert s.cli.chat(INTERRUPT) == "done"
    finally:
        s.release.set()

    assert [str(item) for item in s.cli._pending_input_items()] == [steer], "the leftover steer was queued twice"
