"""Hermetic supervisor tests: the real state machine against a fake runner.

The fake runner speaks the same interface as the CLI runner (spawn ->
Popen-alike) and drives scenario steps keyed by the rendered query-file
names (``go_prompt_cycleN.md`` = executor, ``eval_prompt_dNNNN.md`` =
evaluator), so the tests exercise the real prompt rendering too.
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import pytest

from hermes_cli.mission import supervisor as supervisor_mod
from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import Supervisor

POLL = 0.001


class FakePopen:
    def __init__(self, rc: int, out: str, alive_ticks: int = 0) -> None:
        self._final_rc = rc
        self._ticks = alive_ticks
        self.pid = 2147483000  # nonexistent: group-kill suppresses and falls back
        self.returncode: int | None = None if alive_ticks else rc
        self.stdout = io.StringIO(out)

    def poll(self) -> int | None:
        if self._ticks > 0:
            self._ticks -= 1
            return None
        self.returncode = self._final_rc
        return self._final_rc

    def kill(self) -> None:
        self._ticks = 0
        self.returncode = -9

    def terminate(self) -> None:
        self._ticks = 0
        self.returncode = -15

    def wait(self, timeout: float | None = None) -> int | None:
        return self.poll()


class FakeRunner:
    """Scenario-driven runner: executor/evaluator steps consumed in order."""

    def __init__(
        self,
        store: MissionStore,
        executor_steps: list[dict],
        evaluator_steps: list[dict],
    ) -> None:
        self.store = store
        self.executor_steps = list(executor_steps)
        self.evaluator_steps = list(evaluator_steps)
        self.spawned: list[str] = []

    def spawn(self, argv: list[str]) -> FakePopen:
        name = Path(argv[0]).name
        self.spawned.append(name)
        if name.startswith("go_prompt"):
            assert self.executor_steps, f"unexpected executor spawn: {name}"
            step = self.executor_steps.pop(0)
            if step.get("append_status"):
                with self.store.status.open("a", encoding="utf-8") as fh:
                    fh.write(step["append_status"])
            out = step.get("out", "")
            if step.get("session"):
                out = f"Session: {step['session']}\n{out}"
            return FakePopen(
                step.get("rc", 0), out, alive_ticks=step.get("alive_ticks", 0)
            )
        assert self.evaluator_steps, f"unexpected evaluator spawn: {name}"
        step = self.evaluator_steps.pop(0)
        directive = step.get("directive")
        if directive:
            no = self.store.next_directive_no()
            body = (
                f"# Directive {no:04d} — test\nverdict: {directive}\ncycle: 0\n\n"
                "## Assessment\n\n## Instructions\n1. x\n\n## Plan changes\nnone\n"
            )
            (self.store.directives / f"{no:04d}-test.md").write_text(
                body, encoding="utf-8"
            )
            if directive == "GOAL_MET":
                self.store.set_flag("SLEEP")
        out = step.get("out", "")
        if directive:
            out = f"PMM-VERDICT: {directive}\n{out}"
        return FakePopen(step.get("rc", 0), out)


def make_supervisor(store, runner) -> Supervisor:
    return Supervisor(store, runner=runner, poll_interval=POLL)


def run_in_thread(sup: Supervisor):
    result = {}

    def _run():
        result["rc"] = sup.run()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread, result


def wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture(autouse=True)
def _fast_sleep(monkeypatch):
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda _s: None)


def _filled_goal(store: MissionStore) -> None:
    store.goal.write_text(
        "# Goal: test goal\n\n## Constraints\n- stay inside the mission dir\n\n"
        "## Acceptance criteria\n- artifacts/x exists\n\n## Done means\n- criteria pass\n",
        encoding="utf-8",
    )


def test_bootstrap_cycle_continue_then_goal_met(tmp_path):
    store = MissionStore.init("s1", root=tmp_path)
    _filled_goal(store)
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-a", "append_status": "work done"}],
        evaluator_steps=[{"directive": "CONTINUE"}, {"directive": "GOAL_MET"}],
    )
    sup = make_supervisor(store, runner)
    rc = sup.run()
    assert rc == 0
    assert store.has_flag("SLEEP")
    state = store.load_state()
    assert state["cycle"] == 1
    assert state["executor_session"] == "local-a"
    assert state["last_directive"] == "0001"
    assert "goal-met" in store.log.read_text(encoding="utf-8")
    # the rendered prompts landed in run/ and speak to the right role
    assert (store.run / "go_prompt_cycle1.md").exists()
    assert (store.run / "eval_prompt_d0000.md").exists()
    assert str(store.root) in (store.run / "eval_prompt_d0000.md").read_text(
        encoding="utf-8"
    )


def test_executor_crash_then_goal_met(tmp_path):
    store = MissionStore.init("s2", root=tmp_path)
    _filled_goal(store)
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 3}, {"rc": 0, "session": "local-b"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},
            {"directive": "CONTINUE"},
            {"directive": "GOAL_MET"},
        ],
    )
    sup = make_supervisor(store, runner)
    rc = sup.run()
    assert rc == 0
    log_text = store.log.read_text(encoding="utf-8")
    assert "crash-review" in log_text
    assert "goal-met" in log_text


def test_three_consecutive_crashes_escalate_and_pause(tmp_path):
    store = MissionStore.init("s3", root=tmp_path)
    _filled_goal(store)
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 3}, {"rc": 3}, {"rc": 3}, {"rc": 0}],
        evaluator_steps=[
            {"directive": "CONTINUE"},
            {"directive": "CONTINUE"},
            {"directive": "CONTINUE"},
            {"directive": "GOAL_MET"},
        ],
    )
    sup = make_supervisor(store, runner)
    thread, result = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE"))
    assert (store.run / "ESCALATION.md").exists()
    sup_log = (store.run / "supervisor.log").read_text(encoding="utf-8")
    assert "consecutive=3" in sup_log
    # the human answers and lifts the pause; the INBOX evaluation finishes the mission
    assert wait_until(
        lambda: "paused |" in (store.run / "supervisor.log").read_text(encoding="utf-8")
    )
    store.clear_flag("PAUSE")
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result["rc"] == 0
    sup_log = (store.run / "supervisor.log").read_text(encoding="utf-8")
    assert "trigger=INBOX" in sup_log
    assert store.has_flag("SLEEP")


def test_stall_watchdog_kills_and_reviews(tmp_path, monkeypatch):
    store = MissionStore.init("s4", root=tmp_path)
    _filled_goal(store)
    store.set_tunables(
        {"stall_minutes": 1e-9}
    )  # ~60ns: the first poll always exceeds it
    runner = FakeRunner(
        store,
        executor_steps=[
            {"rc": 0, "alive_ticks": 10000},  # never appends status -> stall-kill
            {"rc": 0, "session": "local-c", "append_status": "recovered"},
        ],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "REDIRECT"},  # STALL review
            {"directive": "GOAL_MET"},
        ],
    )
    sup = make_supervisor(store, runner)
    rc = sup.run()
    assert rc == 0
    sup_log = (store.run / "supervisor.log").read_text(encoding="utf-8")
    assert "stall-kill" in sup_log
    assert "trigger=STALL" in sup_log
    assert "stall" in store.log.read_text(encoding="utf-8")


def test_evaluator_failure_retries_then_escalates(tmp_path):
    store = MissionStore.init("s5", root=tmp_path)
    _filled_goal(store)
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0}],
        evaluator_steps=[
            {"rc": 1, "directive": None},
            {"rc": 1, "directive": None},
        ],
    )
    sup = make_supervisor(store, runner)
    thread, _result = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE"))
    sup_log = (store.run / "supervisor.log").read_text(encoding="utf-8")
    assert sup_log.count("evaluator-failed") >= 2
    store.clear_flag("PAUSE")
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_verdict_falls_back_to_directive_file(tmp_path):
    store = MissionStore.init("s6", root=tmp_path)
    _filled_goal(store)
    # evaluator writes the directive file but its stdout lacks PMM-VERDICT
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-d"}],
        evaluator_steps=[{"directive": "GOAL_MET", "out": "no machine line"}],
    )
    sup = make_supervisor(store, runner)
    rc = sup.run()
    assert rc == 0
    assert store.has_flag("SLEEP")
