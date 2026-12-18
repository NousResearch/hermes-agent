"""Hermetic supervisor tests: the real state machine against a fake runner.

The fake runner speaks the same interface as the CLI runner (spawn ->
Popen-alike, output -> the per-run log file) and drives scenario steps keyed
by the rendered query-file names (``go_prompt_cycleN.md`` = executor,
``eval_prompt_dNNNN.md`` = evaluator), so the tests exercise the real prompt
rendering too. Two tests deliberately use REAL subprocesses (a 1 MiB writer
and a SIGINT-trapping sleeper) to pin the pipe-drain and graceful-stop
invariants that fakes cannot expose.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from hermes_cli.mission import supervisor as supervisor_mod
from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import CliHermesRunner, Supervisor

POLL = 0.01
_real_sleep = time.sleep


class FakePopen:
    def __init__(self, rc: int, out: str, alive_ticks: int = 0) -> None:
        self._final_rc = rc
        self._ticks = alive_ticks
        self.pid = 2147483000  # nonexistent: group-kill suppresses and falls back
        self.returncode: int | None = None if alive_ticks else rc
        self.signals: list[int] = []
        self.stdout = None

    def poll(self) -> int | None:
        if self._ticks > 0:
            self._ticks -= 1
            return None
        self.returncode = self._final_rc
        return self._final_rc

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)
        # a well-behaved child honors the signal and exits
        self._ticks = 0
        self.returncode = -sig if self._final_rc == 0 else self._final_rc

    def kill(self) -> None:
        self._ticks = 0
        self.returncode = -9

    def terminate(self) -> None:
        self._ticks = 0
        self.returncode = -15

    def wait(self, timeout: float | None = None) -> int | None:
        return self.poll()


class FakeRunner:
    """Scenario-driven runner: executor/evaluator steps consumed in order.

    ``spawn`` writes the step's output into the per-run log file exactly the
    way a real child does, and records the environment it was handed.
    """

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
        self.envs: list[dict | None] = []
        self.last_proc: FakePopen | None = None

    def spawn(self, argv: list[str], env=None, stdout=None) -> FakePopen:
        self.envs.append(env)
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
                out = f"session_id: {step['session']}\n{out}"
            proc = FakePopen(
                step.get("rc", 0), out, alive_ticks=step.get("alive_ticks", 0)
            )
        else:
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
            if directive and not step.get("omit_marker"):
                out = f"MISSION-VERDICT: {directive}\n{out}"
            proc = FakePopen(step.get("rc", 0), out)
        if stdout is not None and out:
            stdout.write(out)
            stdout.flush()  # a real child's writes are visible immediately
        self.last_proc = proc
        return proc


class RealRunner:
    """Spawns real subprocesses (used for pipe/graceful-stop invariants)."""

    def __init__(self) -> None:
        self.spawned: list[list[str]] = []

    def spawn(self, argv: list[str], env=None, stdout=None) -> subprocess.Popen:
        self.spawned.append(argv)
        return subprocess.Popen(
            argv,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )


def make_supervisor(store, runner, **kw) -> Supervisor:
    notes: list[str] = []
    return Supervisor(
        store,
        runner=runner,
        poll_interval=kw.pop("poll_interval", POLL),
        notifier=notes.append,
        **kw,
    )


def run_in_thread(sup: Supervisor):
    result = {}

    def _run():
        result["rc"] = sup.run()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread, result


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        _real_sleep(0.005)
    return False


@pytest.fixture(autouse=True)
def _fast_sleep(monkeypatch):
    # Keep loops non-busy (a no-op sleep would spin) but fast.
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda _s: _real_sleep(0.002))


def _filled_goal(store: MissionStore) -> None:
    store.goal.write_text(
        "# Goal: test goal\n\n## Constraints\n- stay inside the mission dir\n\n"
        "## Acceptance criteria\n- artifacts/x exists\n\n## Done means\n- criteria pass\n",
        encoding="utf-8",
    )


def _sup_log(store: MissionStore) -> str:
    path = store.run / "supervisor.log"
    return path.read_text(encoding="utf-8-sig") if path.exists() else ""


def _mission(tmp_path, slug):
    store = MissionStore.init(slug, root=tmp_path)
    _filled_goal(store)
    return store


# --- lifecycle scenarios -------------------------------------------------------
@pytest.mark.platforms("posix")
def test_bootstrap_cycle_continue_then_goal_met(tmp_path):
    store = _mission(tmp_path, "s1")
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
    assert state["pending_eval"] is None
    assert "goal-met" in store.log.read_text(encoding="utf-8")
    # the rendered prompts landed in run/ and speak to the right role
    assert (store.run / "go_prompt_cycle1.md").exists()
    assert (store.run / "eval_prompt_d0000.md").exists()
    assert str(store.root) in (store.run / "eval_prompt_d0000.md").read_text(
        encoding="utf-8"
    )
    # per-run child logs exist (the pipe-drain contract)
    assert (store.run / "logs" / "executor-cycle1.log").exists()
    assert (store.run / "logs" / "evaluator-d0000-a1.log").exists()


@pytest.mark.platforms("posix")
def test_executor_crash_then_goal_met(tmp_path):
    store = _mission(tmp_path, "s2")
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
    assert store.load_state()["consecutive_crashes"] == 0  # reset on success


@pytest.mark.platforms("posix")
def test_three_consecutive_crashes_escalate_and_inbox_resumes(tmp_path):
    store = _mission(tmp_path, "s3")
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
    assert "consecutive=3" in _sup_log(store)
    # crash accounting is durable across a supervisor restart
    assert store.load_state()["consecutive_crashes"] == 3
    assert wait_until(lambda: "paused |" in _sup_log(store))
    store.clear_flag("PAUSE")
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert result["rc"] == 0
    sup_log = _sup_log(store)
    assert "trigger=INBOX" in sup_log
    assert store.has_flag("SLEEP")
    # the resolved escalation was archived, not left to linger
    assert not (store.run / "ESCALATION.md").exists()
    assert list(store.run.glob("ESCALATION.resolved-*.md"))


@pytest.mark.platforms("posix")
def test_stall_watchdog_stops_signal_first_then_reviews(tmp_path):
    store = _mission(tmp_path, "s4")
    store.set_tunables({"stall_minutes": 1e-9})  # first poll always exceeds it
    runner = FakeRunner(
        store,
        executor_steps=[
            {"rc": 0, "alive_ticks": 10000},  # never appends status -> stall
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
    sup_log = _sup_log(store)
    assert "stall-kill" in sup_log
    assert "trigger=STALL" in sup_log
    assert "stall" in store.log.read_text(encoding="utf-8")


@pytest.mark.platforms("posix")
def test_evaluator_failure_retries_then_escalates(tmp_path):
    store = _mission(tmp_path, "s5")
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
    sup_log = _sup_log(store)
    assert sup_log.count("evaluator-failed") >= 2
    # the pending evaluation is durable: a restart will not skip it
    assert store.load_state()["pending_eval"] == "BOOTSTRAP"
    store.clear_flag("PAUSE")
    thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.mark.platforms("posix")
def test_pending_evaluation_runs_before_next_cycle_after_restart(tmp_path):
    store = _mission(tmp_path, "s7")
    # Cycle 1 finished; the supervisor died before evaluating it.
    state = store.load_state()
    state.update(
        {"cycle": 1, "executor_session": "local-r", "pending_eval": "CYCLE_END"}
    )
    store.save_state(state)
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0}],
        evaluator_steps=[{"directive": "GOAL_MET"}],
    )
    sup = make_supervisor(store, runner)
    assert sup.run() == 0
    sup_log = _sup_log(store)
    assert "recovery | pending evaluation CYCLE_END" in sup_log
    # no executor cycle ran before the recovered evaluation completed
    assert "executor-start" not in sup_log
    assert store.load_state()["pending_eval"] is None


# --- verdict fail-closed matrix --------------------------------------------------
@pytest.mark.platforms("posix")
def test_verdict_matrix_fails_closed(tmp_path):
    store = _mission(tmp_path, "s8")
    sup = make_supervisor(store, FakeRunner(store, [], []))
    query = store.run / "eval_prompt_d0001.md"
    query.write_text("eval", encoding="utf-8")

    def fresh_directive(verdict: str, slug: str = "t") -> Path:
        no = store.next_directive_no()
        path = store.directives / f"{no:04d}-{slug}.md"
        path.write_text(
            f"# Directive {no:04d} — {slug}\nverdict: {verdict}\ncycle: 0\n",
            encoding="utf-8",
        )
        return path

    # missing directive file entirely
    no = store.next_directive_no()
    assert sup._parse_verdict(0, "MISSION-VERDICT: CONTINUE", no, query) is None
    # stale directive: predates this evaluation
    stale = fresh_directive("CONTINUE", "stale")
    old = time.time() - 500
    os.utime(stale, (old, old))
    assert sup._parse_verdict(0, "", store.next_directive_no() - 1, query) is None
    # unknown verdict word in the file
    fresh_directive("MAYBE", "unknown")
    assert sup._parse_verdict(0, "", store.next_directive_no() - 1, query) is None
    # unknown verdict word on stdout only
    fresh_directive("CONTINUE", "ok")
    ok_no = store.next_directive_no() - 1
    assert sup._parse_verdict(0, "MISSION-VERDICT: UNKNOWN", ok_no, query) is None
    # conflicting stdout and file verdicts
    assert sup._parse_verdict(0, "MISSION-VERDICT: GOAL_MET", ok_no, query) is None
    # non-zero rc never yields a verdict
    assert sup._parse_verdict(1, "MISSION-VERDICT: CONTINUE", ok_no, query) is None
    # the one accepting path: fresh file + matching stdout marker
    assert (
        sup._parse_verdict(0, "MISSION-VERDICT: CONTINUE", ok_no, query) == "CONTINUE"
    )
    # fresh file alone (stdout marker missing) still works
    fresh_directive("REDIRECT", "fileonly")
    assert sup._parse_verdict(0, "", store.next_directive_no() - 1, query) == "REDIRECT"


# --- single-admission invariant ---------------------------------------------------
@pytest.mark.platforms("posix")
def test_competing_supervisor_spawns_no_child(tmp_path):
    store = _mission(tmp_path, "s9")
    # supervisor A holds the mission lock while paused
    store.set_flag("PAUSE")
    runner_a = FakeRunner(store, [], [{"directive": "GOAL_MET"}])
    sup_a = make_supervisor(store, runner_a)
    thread_a, _ = run_in_thread(sup_a)
    assert wait_until(lambda: "paused |" in _sup_log(store))
    # supervisor B must be refused admission without spawning anything
    runner_b = FakeRunner(store, [{"rc": 0}], [])
    sup_b = make_supervisor(store, runner_b)
    assert sup_b.run() == 0  # clean refusal, not a failure restart loop
    assert runner_b.spawned == []
    assert "another supervisor owns this mission" in _sup_log(store)
    store.clear_flag("PAUSE")
    thread_a.join(timeout=10)
    assert not thread_a.is_alive()


# --- real-subprocess invariants ----------------------------------------------------
@pytest.mark.platforms("posix")
def test_verbose_child_beyond_pipe_capacity_completes(tmp_path):
    """Regression: output is drained via the per-run log file, never a pipe.

    The pre-fix supervisor SIGKILLed such children at 64 KiB and called it
    a stall.
    """
    store = _mission(tmp_path, "s10")
    sup = make_supervisor(store, RealRunner())
    argv = [
        "bash",
        "-c",
        "head -c 1048576 /dev/zero | base64; "
        "echo 'session_id: local-pipe'; echo MISSION-VERDICT: CONTINUE",
    ]
    rc, out = sup._spawn_and_wait("executor", argv, "pipetest", watchdog=True)
    assert rc == 0
    assert len(out) > 1_000_000
    assert "local-pipe" in out
    assert (store.run / "logs" / "executor-pipetest.log").stat().st_size > 1_000_000


@pytest.mark.platforms("posix")
def test_watchdog_stops_child_signal_first(tmp_path):
    """Regression: the stop ladder signals first; a trapping child exits
    gracefully (the gateway-interrupt path), instead of being SIGKILLed."""
    store = _mission(tmp_path, "s11")
    store.set_tunables({"stall_minutes": 1e-6})
    sup = make_supervisor(store, RealRunner())
    argv = ["bash", "-c", "trap 'echo honored; exit 7' INT; sleep 30"]
    rc, out = sup._spawn_and_wait("executor", argv, "graceful", watchdog=True)
    assert sup.killed_by_watchdog is True
    assert rc == 7  # the child's own trap exit, not -9
    assert "honored" in out


# --- flags, sessions, argv ----------------------------------------------------------
@pytest.mark.platforms("posix")
def test_sleep_wins_over_pause_without_spawning(tmp_path):
    store = _mission(tmp_path, "s12")
    store.set_flag("PAUSE")
    runner = FakeRunner(store, [], [])
    sup = make_supervisor(store, runner)
    thread, result = run_in_thread(sup)
    assert wait_until(lambda: "paused |" in _sup_log(store))
    # SLEEP arriving while paused must exit, not keep waiting for unpause
    store.set_flag("SLEEP")
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert result["rc"] == 0
    assert runner.spawned == []
    assert "sleep while paused" in _sup_log(store)


@pytest.mark.platforms("posix")
def test_evaluator_env_never_inherits_yolo(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    store = _mission(tmp_path, "s13")
    runner = FakeRunner(store, [], [{"directive": "GOAL_MET"}])
    sup = make_supervisor(store, runner)
    assert sup.run() == 0
    assert runner.envs, "evaluator must have spawned"
    assert all(env is None or "HERMES_YOLO_MODE" not in env for env in runner.envs)


def test_executor_argv_freezes_session_settings_on_resume(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.chat_launch.hermes_command", lambda args: ["hermes", *args]
    )
    runner = CliHermesRunner()
    fresh = {
        "max_turns": 40,
        "run_budget_seconds": 3600,
        "profile": "work",
        "yolo": False,
    }
    argv = runner.executor_argv(fresh, Path("/tmp/q.md"))
    assert argv[argv.index("--profile") + 1] == "work"
    assert "--max-turns" in argv and "--run-budget" in argv
    assert "--resume" not in argv

    resumed = dict(fresh, executor_session="local-zz", max_turns=80)
    argv = runner.executor_argv(resumed, Path("/tmp/q.md"))
    # frozen at creation: no turn/budget flags on resume, session resumed
    assert "--max-turns" not in argv and "--run-budget" not in argv
    assert argv[argv.index("--resume") + 1] == "local-zz"


def test_session_capture_is_machine_readable(tmp_path):
    store = _mission(tmp_path, "s14")
    sup = make_supervisor(store, FakeRunner(store, [], []))
    sup._capture_session_id("localized: Sitzung: local-de\nsession_id: local-en\n")
    assert sup.state["executor_session"] == "local-en"
