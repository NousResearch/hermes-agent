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

import contextlib
import os
import signal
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
        rc = self.poll()
        if rc is None:
            # real semantics: a live child outlives the wait
            raise subprocess.TimeoutExpired(f"fake:{self.pid}", timeout or 0)
        return rc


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
            # prompt-following: read the evaluator's query file and stage the
            # directive at EXACTLY the path the prompt renders
            prompt_text = Path(argv[0]).read_text(encoding="utf-8")
            staged_path = Path(
                next(
                    ln.strip()
                    for ln in prompt_text.splitlines()
                    if "/staging/" in ln and ln.strip().startswith(str(self.store.root))
                )
            )
            directive = step.get("directive")
            if directive:
                staged_path.parent.mkdir(parents=True, exist_ok=True)
                verdict_line = step.get("verdict_line", f"verdict: {directive}")
                body = (
                    f"# Directive {staged_path.parent.name} — test\n"
                    f"{verdict_line}\ncycle: 0\n\n"
                    "## Assessment\n\n## Instructions\n1. x\n\n## Plan changes\nnone\n"
                )
                staged_path.write_text(body, encoding="utf-8")
                for extra_name, extra_body in step.get("extra_staged", []):
                    (staged_path.parent / extra_name).write_text(
                        extra_body, encoding="utf-8"
                    )
                # (the supervisor sets SLEEP when it ACCEPTS a GOAL_MET
                # verdict; an unvalidated one must never sleep the mission)
            out = step.get("out", "")
            if directive and not step.get("omit_marker"):
                out = (
                    step.get("marker_line", f"MISSION-VERDICT: {directive}")
                    + f"\n{out}"
                )
            proc = FakePopen(
                step.get("rc", 0), out, alive_ticks=step.get("alive_ticks", 0)
            )
        # a real quiet child records its turn outcome to the report file the
        # spawner provides (the settlement signal the supervisor reads back)
        settlement_path = (env or {}).get("HERMES_MISSION_SETTLEMENT_FILE")
        if settlement_path and not step.get("no_report"):
            # a real quiet child publishes its settlement ONCE at the exit
            # funnel (settled success carries it too)
            import json as json_mod

            record = {
                "pid": proc.pid,
                "exit_code": step.get("report_exit_code", step.get("rc", 0)),
            }
            if step.get("failure_reason"):
                record["failure_reason"] = step["failure_reason"]
            Path(settlement_path).write_text(json_mod.dumps(record), encoding="utf-8")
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
        try:
            result["rc"] = sup.run()
        except BaseException as exc:  # recorded, never hidden
            result["crash"] = exc
            raise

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
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "GOAL_MET"},  # CYCLE_END: goal met, sleep
        ],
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
    # INBOX evaluation resumes the mission after the escalation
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
def test_watchdog_stop_pauses_for_manual_resume(tmp_path):
    """Any watchdog/hard-timeout stop interrupted the turn: the CLI's signal
    path only REQUESTS a gateway interrupt, so settlement is unconfirmed and
    the mission pauses durably — no evaluation, no successor cycle."""
    store = _mission(tmp_path, "s4")
    store.set_tunables({"stall_minutes": 1e-9})  # first poll always exceeds it
    runner = FakeRunner(
        store,
        executor_steps=[
            {"rc": 0, "alive_ticks": 10000},  # never appends status -> stall
        ],
        # reached only after the manual resume below (INBOX evaluation)
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "GOAL_MET"},  # INBOX after resume
        ],
    )
    sup = make_supervisor(store, runner)
    thread, result = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    sup_log = _sup_log(store)
    assert "stall-kill" in sup_log
    assert "uncertain-stop" in sup_log
    assert "interrupted" in sup_log
    # no evaluation and no successor cycle ran on the unconfirmed stop
    assert (
        "evaluator-start"
        not in sup_log.replace("evaluator-start | directive 0000 trigger=BOOTSTRAP", "")
        or sup_log.count("evaluator-start") == 1
    )  # only the bootstrap
    assert "executor-start | cycle 2" not in sup_log
    # the stop disposition is durable for recovery
    state = store.load_state()
    assert state["last_stop"] == "interrupted"
    assert state["in_flight"] is None
    # manual resume: INBOX evaluation decides; then the mission can finish
    store.clear_flag("PAUSE")
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert result["rc"] == 0
    assert "trigger=INBOX" in _sup_log(store)
    assert store.has_flag("SLEEP")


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
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.mark.platforms("posix")
def test_pending_evaluation_runs_before_next_cycle_after_restart(tmp_path):
    store = _mission(tmp_path, "s7")
    # Cycle 1 finished; the supervisor died before evaluating it.
    state = store.load_state()
    state.update({"cycle": 1, "executor_session": "local-r"})
    store.save_state(state)
    store.set_pending_eval("CYCLE_END", 0)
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
def test_staged_directive_validation_fails_closed(tmp_path):
    """Only exactly-one-file, exactly-one-bare-verdict staging counts. Every
    ambiguity the round-3/4 reviews demonstrated must fail: template lines,
    trailing junk, duplicated or malformed verdict lines, unknown words,
    multiple staged files, and another attempt's artifact."""
    store = _mission(tmp_path, "s8")

    def staged(number: int, attempt: int, files: list[tuple[str, str]]) -> None:
        store.discard_staging(number, attempt)
        d = store.staging_dir(number, attempt)
        d.mkdir(parents=True, exist_ok=True)
        for name, body in files:
            (d / name).write_text(body, encoding="utf-8")

    no = store.next_directive_no()
    # nothing staged
    assert store.validate_staged_directive(no) is None
    # valid single file, single bare verdict declaration
    staged(no, 1, [("d.md", "# Directive — ok\nverdict: CONTINUE\ncycle: 0\n")])
    assert store.validate_staged_directive(no) == "CONTINUE"
    # template line ("CONTINUE | REDIRECT | ...") is NOT a verdict
    staged(
        no,
        1,
        [("d.md", "verdict: CONTINUE | REDIRECT | GOAL_MET | ESCALATE | BLOCKED\n")],
    )
    assert store.validate_staged_directive(no) is None
    # trailing junk on the verdict line
    staged(no, 1, [("d.md", "verdict: CONTINUE BLOCKED\n")])
    assert store.validate_staged_directive(no) is None
    # round-5 probe: a clean line plus a second, explanatory verdict line
    staged(
        no, 1, [("d.md", "verdict: CONTINUE\nverdict: BLOCKED because missing input\n")]
    )
    assert store.validate_staged_directive(no) is None
    # unknown verdict word
    staged(no, 1, [("d.md", "verdict: MAYBE\n")])
    assert store.validate_staged_directive(no) is None
    # duplicated identical lines
    staged(no, 1, [("d.md", "verdict: CONTINUE\nverdict: CONTINUE\n")])
    assert store.validate_staged_directive(no) is None
    # multiple staged files (ambiguous authority)
    staged(no, 1, [("a.md", "verdict: CONTINUE\n"), ("b.md", "verdict: ESCALATE\n")])
    assert store.validate_staged_directive(no) is None
    # another attempt's artifact is invisible to this attempt
    staged(no, 1, [("a.md", "verdict: CONTINUE\n")])
    assert store.validate_staged_directive(no, attempt=2) is None
    # promotion moves the validated file and numbers it correctly
    staged(no, 1, [("d.md", "# Directive — ship it\nverdict: REDIRECT\ncycle: 0\n")])
    promoted = store.promote_staged_directive(no)
    assert promoted.name == f"{no:04d}-ship-it.md"
    assert promoted.parent == store.directives
    assert not store.staging_dir(no).exists()
    # failed attempts are discarded, never promoted
    staged(no + 1, 1, [("bad.md", "verdict: NOPE\n")])
    store.discard_staging(no + 1)
    assert not store.staging_dir(no + 1).exists()
    assert not list(store.directives.glob(f"{no + 1:04d}-*.md"))


@pytest.mark.platforms("posix")
def test_supervisor_verdict_requires_staged_and_marker_agreement(tmp_path):
    store = _mission(tmp_path, "s8b")
    sup = make_supervisor(store, FakeRunner(store, [], []))
    no = store.next_directive_no()

    def staged(verdict_line: str) -> None:
        store.discard_staging(no)
        d = store.staging_dir(no)
        d.mkdir(parents=True, exist_ok=True)
        (d / "d.md").write_text(
            f"# Directive — t\n{verdict_line}\ncycle: 0\n", encoding="utf-8"
        )

    # non-zero rc never yields a verdict
    staged("verdict: CONTINUE")
    assert sup._validated_verdict(1, "MISSION-VERDICT: CONTINUE", no) is None
    # nothing staged
    store.discard_staging(no)
    assert sup._validated_verdict(0, "MISSION-VERDICT: CONTINUE", no) is None
    # unknown marker on stdout
    staged("verdict: CONTINUE")
    assert sup._validated_verdict(0, "MISSION-VERDICT: UNKNOWN", no) is None
    # round-5 probes: marker with trailing junk, empty marker, prefix junk
    assert sup._validated_verdict(0, "MISSION-VERDICT: CONTINUE BLOCKED", no) is None
    assert sup._validated_verdict(0, "MISSION-VERDICT:", no) is None
    assert sup._validated_verdict(0, "MISSION-VERDICT: GOAL_MET NOW", no) is None
    # contradictory stdout markers
    assert (
        sup._validated_verdict(
            0, "MISSION-VERDICT: BLOCKED\nMISSION-VERDICT: CONTINUE", no
        )
        is None
    )
    # stdout marker disagrees with the staged verdict
    assert sup._validated_verdict(0, "MISSION-VERDICT: GOAL_MET", no) is None
    # the accepting paths: staged + matching marker; staged alone
    assert sup._validated_verdict(0, "MISSION-VERDICT: CONTINUE", no) == "CONTINUE"
    assert sup._validated_verdict(0, "", no) == "CONTINUE"


@pytest.mark.platforms("posix")
def test_prompt_following_evaluator_bootstraps(tmp_path):
    """An evaluator that follows the rendered prompt LITERALLY (writing the
    exact path the prompt names) must bootstrap successfully — the round-4
    review found the prompt and validator disagreeing."""
    store = _mission(tmp_path, "s24")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-p"}],
        evaluator_steps=[{"directive": "GOAL_MET"}],
    )
    assert make_supervisor(store, runner).run() == 0
    assert store.has_flag("SLEEP")
    assert list(store.directives.glob("0000-*.md")), _sup_log(store)
    # the prompt rendered the store's exact staging path
    prompt = (store.run / "eval_prompt_d0000.md").read_text(encoding="utf-8")
    assert str(store.staged_directive_path(0)) in prompt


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
def test_no_spawn_env_inherits_yolo(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    store = _mission(tmp_path, "s13")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-y"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "GOAL_MET"},  # CYCLE_END: completes the mission
        ],
    )
    sup = make_supervisor(store, runner)
    assert sup.run() == 0
    # both roles spawned (evaluator, executor, evaluator), none inherited yolo
    assert len(runner.envs) >= 3
    assert all("HERMES_YOLO_MODE" not in (env or {}) for env in runner.envs)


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
    # quiet mode is the machine-readable contract (session_id on exit)
    assert "-Q" in argv

    resumed = dict(fresh, executor_session="local-zz", max_turns=80)
    argv = runner.executor_argv(resumed, Path("/tmp/q.md"))
    # frozen at creation: no turn/budget flags on resume, session resumed
    assert "--max-turns" not in argv and "--run-budget" not in argv
    assert argv[argv.index("--resume") + 1] == "local-zz"
    assert "-Q" in argv

    # yolo is creation-only: a live session keeps its frozen policy even if
    # the tunable changed (the gateway rejects policy mutation on resume)
    yolo_resumed = dict(resumed, yolo=True)
    argv = runner.executor_argv(yolo_resumed, Path("/tmp/q.md"))
    assert "--yolo" not in argv
    # ...but a fresh session launches with the flag
    argv = runner.executor_argv(dict(fresh, yolo=True), Path("/tmp/q.md"))
    assert "--yolo" in argv


def test_evaluator_argv_is_quiet(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.chat_launch.hermes_command", lambda args: ["hermes", *args]
    )
    runner = CliHermesRunner()
    argv = runner.evaluator_argv(
        {"evaluator_profile": "mission-evaluator", "eval_run_budget_seconds": 600},
        Path("/tmp/q.md"),
    )
    assert "-Q" in argv
    assert argv[argv.index("--profile") + 1] == "mission-evaluator"


def test_session_capture_is_machine_readable(tmp_path):
    store = _mission(tmp_path, "s14")
    sup = make_supervisor(store, FakeRunner(store, [], []))
    sup._capture_session_id("localized: Sitzung: local-de\nsession_id: local-en\n")
    assert sup.state["executor_session"] == "local-en"


# --- round-3 regression: admission, crash windows, uncertain stops ----------------
@pytest.mark.platforms("posix")
def test_delayed_contender_uses_post_lock_state(tmp_path):
    """A supervisor constructed while another held the lock must not run on
    its pre-lock state snapshot (round-2 review, finding 1)."""
    store = _mission(tmp_path, "s16")
    state = store.load_state()
    state.update({"cycle": 4})
    store.save_state(state)
    store.set_pending_eval("CRASH", 0)
    state = store.load_state()
    store.save_state(state)
    # supervisor A holds the lock while paused
    store.set_flag("PAUSE")
    runner_a = FakeRunner(store, [], [{"directive": "GOAL_MET"}])
    sup_a = make_supervisor(store, runner_a)
    thread_a, _ = run_in_thread(sup_a)
    assert wait_until(lambda: "paused |" in _sup_log(store))
    # B is constructed NOW (pre-lock snapshot says cycle 4)...
    runner_b = FakeRunner(store, [], [{"directive": "GOAL_MET"}])
    sup_b = make_supervisor(store, runner_b)
    # ...the incumbent finishes (its final save advances the mission)...
    store.clear_flag("PAUSE")
    thread_a.join(timeout=10)
    assert not thread_a.is_alive()
    # ...and the disk state moves past B's snapshot
    disk = store.load_state()
    disk["cycle"] = 9
    disk["pending_eval"] = None
    store.save_state(disk)
    # B admits only after A released, and reloads state under the lock
    assert sup_b.run() == 0
    log = _sup_log(store)
    assert "cycle=9" in log  # not the stale pre-lock cycle 4
    assert "supervisor-lock" not in log


@pytest.mark.platforms("posix")
def test_crash_between_cycle_and_eval_recoverable(tmp_path):
    """Window A: the supervisor dies after the executor cycle completed but
    before the evaluation ran. The pending marker (saved atomically with the
    cycle) forces the evaluation on restart — no executor cycle in between."""
    store = _mission(tmp_path, "s17")
    runner = FakeRunner(
        store, [{"rc": 0, "session": "local-w"}], [{"directive": "CONTINUE"}]
    )
    sup = make_supervisor(store, runner)

    real_evaluate = sup.evaluate

    def die_on_cycle_end_eval(trigger):
        if trigger == "CYCLE_END":
            raise KeyboardInterrupt("simulated supervisor crash")

        return real_evaluate(trigger)  # bootstrap runs normally

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sup, "evaluate", die_on_cycle_end_eval)
        thread, result = run_in_thread(sup)
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert isinstance(result.get("crash"), KeyboardInterrupt)  # simulated
    # durable state: cycle 1 done, evaluation pending
    state = store.load_state()
    assert state["cycle"] == 1
    assert state["pending_eval"] == "CYCLE_END"
    # a fresh supervisor recovers: evaluation first, no new cycle before it
    runner2 = FakeRunner(store, [], [{"directive": "GOAL_MET"}])
    sup2 = make_supervisor(store, runner2)
    assert sup2.run() == 0
    log = _sup_log(store)
    assert "recovery | pending evaluation CYCLE_END" in log
    assert log.index("recovery") < log.index("verdict | GOAL_MET")
    assert "executor-start | cycle 2" not in log


@pytest.mark.platforms("posix")
def test_crash_between_blocked_verdict_and_escalation(tmp_path):
    """Window B: a BLOCKED verdict was accepted but the supervisor died
    before acting on it. The pending marker is still set, so the restart
    re-runs the evaluation instead of starting a cycle that ignores BLOCKED."""
    store = _mission(tmp_path, "s18")
    runner = FakeRunner(
        store,
        [{"rc": 0, "session": "local-v"}],
        [{"directive": "CONTINUE"}, {"directive": "BLOCKED"}],
    )
    sup = make_supervisor(store, runner)

    def die_on_handle(verdict):
        if verdict == "BLOCKED":
            raise KeyboardInterrupt("simulated crash before escalation")
        return False  # CONTINUE: keep going

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sup, "handle_verdict", die_on_handle)
        thread, result = run_in_thread(sup)
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert isinstance(result.get("crash"), KeyboardInterrupt)  # simulated
    state = store.load_state()
    assert state["pending_eval"] == "CYCLE_END"  # verdict action not committed
    # restart: the evaluation re-runs (directive 0001), never a blind cycle
    runner2 = FakeRunner(store, [], [{"directive": "GOAL_MET"}])
    sup2 = make_supervisor(store, runner2)
    assert sup2.run() == 0
    log = _sup_log(store)
    assert "recovery | pending evaluation CYCLE_END" in log
    assert "executor-start | cycle 2" not in log


@pytest.mark.platforms("posix")
def test_signal_ignoring_child_still_pauses_cleanly(tmp_path):
    """A child that ignores signals forces the ladder to SIGKILL; the mission
    pauses the same way — the outcome policy does not depend on how the
    child reacted to the interrupt request."""
    store = _mission(tmp_path, "s19")
    store.set_tunables({"stall_minutes": 1e-6})

    class SignalIgnoringRunner(FakeRunner):
        def spawn(self, argv, env=None, stdout=None):
            proc = super().spawn(argv, env=env, stdout=stdout)

            def ignore(sig):
                proc.signals.append(sig)  # record but do NOT exit

            proc.send_signal = ignore
            return proc

    runner = SignalIgnoringRunner(
        store,
        executor_steps=[{"rc": 0, "alive_ticks": 10000, "session": "local-u"}],
        evaluator_steps=[{"directive": "CONTINUE"}],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "uncertain-stop" in log
    assert "escalated" in log
    assert "executor-start | cycle 2" not in log
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_interrupted_evaluator_does_not_retry(tmp_path, monkeypatch):
    """A hard-timeout interrupt of the EVALUATOR must not be followed by a
    second attempt on top of an unconfirmed turn (round-3 review)."""
    store = _mission(tmp_path, "s21")
    store.set_tunables({"eval_run_budget_seconds": 1e-9})
    # shrink the grace margin so the hard timeout fires immediately
    monkeypatch.setattr(supervisor_mod.Supervisor, "HARD_TIMEOUT_MARGIN", 0.001)
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-i"}],
        # attempt 1 hangs until the hard timeout; a second attempt must
        # never spawn
        evaluator_steps=[
            {"rc": 0, "directive": "CONTINUE", "alive_ticks": 100000},
            {"directive": "GOAL_MET"},
        ],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    # exactly one evaluator attempt ran, then the pause
    assert log.count("evaluator-start") == 1
    assert "uncertain-stop" in log
    assert "evaluator stopped mid-run" in (store.run / "ESCALATION.md").read_text(
        encoding="utf-8-sig"
    )
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_in_flight_marker_pauses_recovery(tmp_path):
    """A supervisor death while a child was running leaves the execution
    unresolved: recovery pauses durably instead of re-running work whose
    side effects may already be complete (round-3 review, window A)."""
    store = _mission(tmp_path, "s22")
    state = store.load_state()
    state["in_flight"] = {"role": "executor", "cycle": 3}
    store.save_state(state)
    runner = FakeRunner(store, [], [])
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "unresolved in-flight execution" in log
    # nothing was spawned on top of the unresolved execution
    assert runner.spawned == []
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_operator_keys_survive_supervisor_saves(tmp_path):
    """An operator's `mission start` write (profile/spine) made while an
    incumbent supervisor holds stale in-memory state must not be reverted by
    the supervisor's next save (round-3 review)."""
    store = _mission(tmp_path, "s23")
    # supervisor holds its own in-memory state...
    sup = make_supervisor(store, FakeRunner(store, [], []))
    sup.state["cycle"] = 5
    # ...while the operator changes launch settings on disk
    store.set_session_config({"profile": "work", "spine": "tmux"})
    sup.store.save_state(sup.state)
    merged = store.load_state()
    assert merged["cycle"] == 5  # supervisor progress kept
    assert merged["profile"] == "work"  # operator write not reverted
    assert merged["spine"] == "tmux"


@pytest.mark.platforms("posix")
def test_stop_daemon_requires_identity_and_keeps_pidfile_on_refusal(tmp_path):
    """Signaling is gated on full identity (pid+birth+argv): an unrelated
    live process is never signaled, and the pidfile is kept for inspection."""
    import json as json_mod

    import psutil

    from hermes_cli.mission import spines

    store = _mission(tmp_path, "s20")
    # a live process that is NOT a mission supervisor (no mission/supervise
    # argv tokens) with a pidfile claim
    foreign = subprocess.Popen(
        ["bash", "-c", "trap 'exit 0' TERM; sleep 300 & wait $!"],
        start_new_session=True,
    )
    try:
        (store.run / "pid").write_text(
            json_mod.dumps({"pid": foreign.pid, "birth": None}) + "\n",
            encoding="utf-8",
        )
        assert spines.stop_daemon(store) is False  # refused, not signaled
        assert foreign.poll() is None  # still alive — never touched
        assert (store.run / "pid").exists()  # kept for inspection
    finally:
        with contextlib.suppress(Exception):
            foreign.kill()
            foreign.wait(timeout=10)

    # a real supervisor-shaped victim (argv carries mission + supervise +
    # THIS mission's root, real birth) IS stopped through the TERM ladder
    victim = subprocess.Popen(
        [
            "bash",
            "-c",
            "trap 'exit 0' TERM; sleep 300 & wait $!",
            "mission",
            "supervise",
            str(store.root),
        ],
        start_new_session=True,
    )
    try:
        birth = psutil.Process(victim.pid).create_time()
        (store.run / "pid").write_text(
            json_mod.dumps({"pid": victim.pid, "birth": birth}) + "\n",
            encoding="utf-8",
        )
        assert spines.stop_daemon(store) is True
        victim.wait(timeout=15)
        assert victim.returncode == 0  # the trap's exit, not SIGKILL
        assert not (store.run / "pid").exists()
    finally:
        with contextlib.suppress(Exception):
            victim.kill()


@pytest.mark.platforms("posix")
def test_external_signal_death_pauses_instead_of_evaluating(tmp_path):
    """A child killed by an external signal (gateway kill, OOM, operator)
    has unconfirmed settlement: no crash-review continuation on top of it —
    pause for manual resume (round-4 review)."""
    store = _mission(tmp_path, "s25")
    runner = FakeRunner(
        store,
        executor_steps=[
            {"rc": -9, "session": "local-k"}  # SIGKILL, not our ladder
        ],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap only
        ],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "uncertain-stop" in log
    assert "executor rc=-9" in log
    state = store.load_state()
    assert state["last_stop"] == "interrupted"
    assert state["in_flight"] is None
    # rc=130 (SIGINT exit) classifies the same way
    store2 = _mission(tmp_path, "s25b")
    runner2 = FakeRunner(
        store2,
        executor_steps=[{"rc": 130, "session": "local-k2"}],
        evaluator_steps=[{"directive": "CONTINUE"}],
    )
    sup2 = make_supervisor(store2, runner2)
    thread2, _ = run_in_thread(sup2)
    assert wait_until(lambda: store2.has_flag("PAUSE")), _sup_log(store2)
    assert "uncertain-stop" in _sup_log(store2)
    store2.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread2.join(timeout=10)
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_evaluator_signal_death_does_not_retry(tmp_path):
    """An externally killed evaluator (rc<0) must not be retried on top of
    an unconfirmed turn (round-4 review)."""
    store = _mission(tmp_path, "s26")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-k3"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"rc": -9},  # CYCLE_END attempt 1: SIGKILL
            {"directive": "GOAL_MET"},  # must never run
        ],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert log.count("evaluator-start") == 2  # bootstrap + one attempt only
    assert "evaluator rc=-9" in log
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_resume_with_supervisor_down_runs_inbox_evaluation(tmp_path):
    """Supervisor-down resume: the CLI transition must leave a durable
    pending_eval=INBOX so a restart evaluates the operator's answer instead
    of launching the executor directly, and must not re-pause on the
    acknowledged interruption (round-4 review)."""
    store = _mission(tmp_path, "s27")
    state = store.load_state()
    state.update({"last_stop": "interrupted", "cycle": 4})
    store.save_state(state)
    (store.run / "ESCALATION.md").write_text(
        "# Escalation\n\nexecutor cycle 4 was interrupted\n", encoding="utf-8"
    )
    store.set_flag("PAUSE")
    # supervisor is DOWN; the operator answers and resumes
    inbox = store.root / "INBOX.md"
    inbox.write_text("## answer\ncontinue with the reduced scope\n", encoding="utf-8")
    from hermes_cli.subcommands import mission as mission_cli

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)
    assert mission_cli.cmd_resume(args) == 0
    disk = store.load_state()
    assert disk["last_stop"] == "acknowledged"
    assert disk["pending_eval"] == "INBOX"
    assert not store.has_flag("PAUSE")
    # a restarted supervisor processes the INBOX evaluation first
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-r"}],
        evaluator_steps=[{"directive": "GOAL_MET"}],  # the INBOX evaluation
    )
    assert make_supervisor(store, runner).run() == 0
    assert "trigger=INBOX" in _sup_log(store)
    assert store.has_flag("SLEEP")


@pytest.mark.platforms("posix")
def test_stop_daemon_requires_birth_and_this_mission(tmp_path):
    """Identity requires a verified birth AND this mission's root in argv:
    another mission's supervisor (or an unverifiable pidfile) is never
    signaled; a refused stop keeps the spine record (round-4 review)."""
    import json as json_mod

    from hermes_cli.mission import spines

    store = _mission(tmp_path, "s28")
    # a supervisor-shaped victim for a DIFFERENT mission directory
    other_dir = tmp_path / "other-mission"
    other_dir.mkdir()
    victim = subprocess.Popen(
        [
            "bash",
            "-c",
            "trap 'exit 0' TERM; sleep 300 & wait $!",
            "mission",
            "supervise",
            str(other_dir),
        ],
        start_new_session=True,
    )
    try:
        import psutil

        birth = psutil.Process(victim.pid).create_time()
        (store.run / "pid").write_text(
            json_mod.dumps({"pid": victim.pid, "birth": birth}) + "\n",
            encoding="utf-8",
        )
        # correct birth, but the argv serves another mission: refused
        assert spines.stop_daemon(store) is False
        assert victim.poll() is None
        # missing birth entirely: refused even with matching argv
        (store.run / "pid").write_text(
            json_mod.dumps({"pid": victim.pid, "birth": None}) + "\n",
            encoding="utf-8",
        )
        assert spines.stop_daemon(store) is False
        assert victim.poll() is None
        assert (store.run / "pid").exists()
        # a refused stop propagates: spine record kept, cmd_stop fails
        spines._save_spine(store, "daemon", [], "")
        assert spines.stop(store) is False
        assert spines.spine_record(store) is not None
    finally:
        with contextlib.suppress(Exception):
            victim.kill()
            victim.wait(timeout=10)


@pytest.mark.platforms("posix")
def test_retry_prompt_names_the_retrys_own_staging_path(tmp_path):
    """A prompt-following evaluator must succeed on attempt 2 after a failed
    attempt 1: each attempt's prompt names ITS staging directory (round-5
    review: attempt 2 received attempt 1's path and could never validate)."""
    store = _mission(tmp_path, "s29")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-t"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"rc": 1, "directive": "REDIRECT"},  # CYCLE_END attempt 1: fails
            {"directive": "GOAL_MET"},  # attempt 2: valid, must validate
        ],
    )
    assert make_supervisor(store, runner).run() == 0
    log = _sup_log(store)
    assert log.count("evaluator-start") == 3  # bootstrap + 2 attempts
    assert "verdict | GOAL_MET" in log
    assert store.has_flag("SLEEP")


@pytest.mark.platforms("posix")
def test_stale_staging_cannot_authorize_a_later_invocation(tmp_path):
    """An interrupted evaluation's staged CONTINUE must never be promoted by
    a later invocation whose evaluator writes nothing (round-5 review:
    attempt numbers reset per invocation)."""
    store = _mission(tmp_path, "s30")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-t2"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"rc": -9, "directive": "CONTINUE"},  # stages, then killed
            {"rc": 0},  # INBOX evaluator writes nothing
        ],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    # the interrupted evaluation's staging still exists on disk...
    leftovers = list((store.run / "staging").glob("d0001-*"))
    assert leftovers
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)
    log = _sup_log(store)
    # ...but nothing was promoted from it and the mission did not continue
    assert "verdict | CONTINUE (directive 0001" not in log
    assert "executor-start | cycle 2" not in log


@pytest.mark.platforms("posix")
def test_fast_resume_is_consumed_without_observing_pause(tmp_path):
    """A resume executed while the incumbent is still INSIDE the iteration
    that escalated (PAUSE set and cleared before the next loop check) must
    still run the INBOX evaluation — the loop-top reload consumes the
    durable transition (round-5 review)."""
    store = _mission(tmp_path, "s31")
    runner = FakeRunner(
        store,
        executor_steps=[
            {"rc": -9, "session": "local-t3"}  # cycle 1: external kill
        ],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "GOAL_MET"},  # the INBOX evaluation after resume
        ],
    )
    sup = make_supervisor(store, runner)
    from hermes_cli.subcommands import mission as mission_cli

    original_escalate = sup.escalate

    def escalate_then_fast_resume(reason: str) -> None:
        original_escalate(reason)  # writes ESCALATION.md + PAUSE
        # the operator answers and resumes BEFORE the incumbent's next loop
        # iteration — the PAUSE flag is gone by the time the loop checks
        (store.root / "INBOX.md").write_text(
            "## answer\nsession checked, continue\n", encoding="utf-8"
        )

        class _Args:
            pass

        args = _Args()
        args.mission_dir = str(store.root)
        mission_cli.cmd_resume(args)

    sup.escalate = escalate_then_fast_resume
    thread, result = run_in_thread(sup)
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert result["rc"] == 0
    log = _sup_log(store)
    assert "trigger=INBOX" in log  # the transition was consumed
    assert "executor-start | cycle 2" not in log  # no work before it
    assert store.has_flag("SLEEP")  # the INBOX evaluation decided GOAL_MET


@pytest.mark.platforms("posix")
def test_gateway_disconnect_is_uncertain_for_both_roles(tmp_path):
    """rc=1 with failure_reason=gateway_connection in the emitted result
    record: the gateway calls the outcome unknown — the mission pauses
    instead of running a crash evaluation (executor) or retrying
    (evaluator). A plain rc=1 stays a settled crash."""
    # executor: gateway disconnect pauses (no CRASH evaluation on top).
    # The child reports failure_reason through the quiet turn-report file —
    # the same transport production uses (round-6 review: JSON stdout was
    # never emitted by the real -Q runner).
    store = _mission(tmp_path, "s32")
    runner = FakeRunner(
        store,
        executor_steps=[
            {"rc": 1, "session": "local-x", "failure_reason": "gateway_connection"}
        ],
        evaluator_steps=[{"directive": "CONTINUE"}],  # bootstrap only
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "uncertain-stop" in log
    assert store.load_state()["last_stop"] == "interrupted"
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)

    # evaluator: gateway disconnect does not retry
    store2 = _mission(tmp_path, "s32b")
    runner2 = FakeRunner(
        store2,
        executor_steps=[{"rc": 0, "session": "local-x2"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"rc": 1, "failure_reason": "gateway_connection"},  # attempt 1
            {"directive": "GOAL_MET"},  # must never run
        ],
    )
    sup2 = make_supervisor(store2, runner2)
    thread2, _ = run_in_thread(sup2)
    assert wait_until(lambda: store2.has_flag("PAUSE")), _sup_log(store2)
    assert _sup_log(store2).count("evaluator-start") == 2
    store2.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread2.join(timeout=10)

    # a settled rc=1 (no failure_reason in the report) stays the CRASH path
    store3 = _mission(tmp_path, "s32c")
    runner3 = FakeRunner(
        store3,
        executor_steps=[{"rc": 1, "session": "local-x3", "out": "boom\n"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "GOAL_MET"},  # the CRASH evaluation runs
        ],
    )
    assert make_supervisor(store3, runner3).run() == 0
    assert "trigger=CRASH" in _sup_log(store3)


@pytest.mark.platforms("posix")
def test_indented_declarations_are_still_declarations(tmp_path):
    """An indented `verdict:`/`MISSION-VERDICT:` line after a clean one is a
    conflicting declaration, not decoration (round-5 review)."""
    store = _mission(tmp_path, "s33")
    sup = make_supervisor(store, FakeRunner(store, [], []))
    no = store.next_directive_no()
    d = store.staging_dir(no)
    d.mkdir(parents=True, exist_ok=True)
    (d / "directive.md").write_text(
        "# Directive — t\nverdict: CONTINUE\n    verdict: BLOCKED\n", encoding="utf-8"
    )
    assert store.validate_staged_directive(no) is None
    assert (
        sup._validated_verdict(
            0, "MISSION-VERDICT: CONTINUE\n  MISSION-VERDICT: ESCALATE\n", no
        )
        is None
    )


@pytest.mark.platforms("posix")
def test_unvalidated_goal_met_never_sleeps(tmp_path):
    """Only the supervisor writes verdict-derived SLEEP: an INVALID GOAL_MET
    evaluation (rc!=0) must not leave the mission asleep (round-5 review)."""
    store = _mission(tmp_path, "s34")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-t4"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"rc": 1, "directive": "GOAL_MET"},  # invalid: staged but rc=1
            {"rc": 1, "directive": "GOAL_MET"},  # both attempts invalid
        ],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    assert not store.has_flag("SLEEP")  # never slept on an unvalidated verdict
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_fast_resume_after_blocking_verdict_keeps_inbox(tmp_path):
    """BLOCKED/ESCALATE + a resume from the escalation notifier: the
    supervisor's own pending resolution must not overwrite the operator's
    newer INBOX request (round-6 review P0-2). No second escalation, no
    executor cycle on top of the operator's answer."""
    store = _mission(tmp_path, "s35")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-b"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "BLOCKED"},  # CYCLE_END -> escalate + PAUSE
            {"directive": "GOAL_MET"},  # the INBOX evaluation after resume
        ],
    )
    sup = make_supervisor(store, runner)
    from hermes_cli.subcommands import mission as mission_cli

    original_escalate = sup.escalate

    def escalate_then_resume(reason: str) -> None:
        original_escalate(reason)
        (store.root / "INBOX.md").write_text(
            "## answer\nunblocked, continue\n", encoding="utf-8"
        )

        class _Args:
            pass

        args = _Args()
        args.mission_dir = str(store.root)
        mission_cli.cmd_resume(args)

    sup.escalate = escalate_then_resume
    thread, result = run_in_thread(sup)
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert result["rc"] == 0
    log = _sup_log(store)
    assert "trigger=INBOX" in log  # the operator's request survived
    assert "executor-start | cycle 2" not in log
    assert log.count("escalat") <= 2  # no duplicate escalation spam
    assert store.has_flag("SLEEP")


@pytest.mark.platforms("posix")
def test_resume_preserves_live_in_flight_marker(tmp_path):
    """cmd_resume must not erase an in-flight marker while an incumbent may
    still own live work (round-6 review P0-3). With the supervisor DOWN, a
    resume (pending INBOX) IS the explicit acknowledgement: recovery clears
    the marker and runs the INBOX evaluation instead of pausing."""
    store = _mission(tmp_path, "s36")
    state = store.load_state()
    state["in_flight"] = {"role": "executor", "cycle": 3, "token": "tok-36"}
    store.save_state(state)
    from hermes_cli.subcommands import mission as mission_cli

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)
    mission_cli.cmd_resume(args)
    # the marker survives the CLI transition...
    assert store.load_state()["in_flight"] == {
        "role": "executor",
        "cycle": 3,
        "token": "tok-36",
    }
    assert store.load_state()["ack_in_flight"] == "tok-36"  # bound to IT
    assert store.load_state()["pending_eval"] == "INBOX"
    # ...and recovery treats the resume as its acknowledgement
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-f"}],
        evaluator_steps=[{"directive": "GOAL_MET"}],
    )
    assert make_supervisor(store, runner).run() == 0
    log = _sup_log(store)
    assert "in-flight execution acknowledged by resume" in log
    assert "trigger=INBOX" in log
    assert store.load_state()["in_flight"] is None
    assert store.has_flag("SLEEP")


@pytest.mark.platforms("posix")
def test_operator_resume_during_evaluation_supersedes_clear(tmp_path):
    """An INBOX queued by the operator WHILE an evaluation runs survives the
    evaluation's own pending resolution (generation guard)."""
    store = _mission(tmp_path, "s37")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-g"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "REDIRECT"},  # CYCLE_END (operator interrupts it)
            {"directive": "GOAL_MET"},  # the superseding INBOX evaluation
        ],
    )
    sup = make_supervisor(store, runner)
    from hermes_cli.subcommands import mission as mission_cli

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)

    # hook: queue the operator INBOX from inside the CYCLE_END evaluation's
    # spawn (i.e. while the evaluation runs, before its resolution)
    original_spawn = runner.spawn

    def spawn_with_operator_interrupt(argv, env=None, stdout=None):
        proc = original_spawn(argv, env=env, stdout=stdout)
        if runner.evaluator_steps and "d0001" in str(argv[0]):
            mission_cli.cmd_resume(args)  # operator acts mid-evaluation
        return proc

    runner.spawn = spawn_with_operator_interrupt
    thread, result = run_in_thread(sup)
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert result["rc"] == 0
    log = _sup_log(store)
    assert "pending-superseded" in log or "trigger=INBOX" in log
    assert "trigger=INBOX" in log  # the operator's request was processed


@pytest.mark.platforms("posix")
def test_stop_daemon_never_kills_a_recycled_pid(tmp_path, monkeypatch):
    """If the TERM'd pid dies and the number is recycled, the ladder must
    confirm OUR process is gone — never SIGKILL the replacement
    (round-6 review P1)."""
    import json as json_mod

    from hermes_cli.mission import spines

    store = _mission(tmp_path, "s38")
    # a live "replacement" process occupying the pidfile's pid
    replacement = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        import psutil

        birth = psutil.Process(replacement.pid).create_time()
        (store.run / "pid").write_text(
            json_mod.dumps({"pid": replacement.pid, "birth": birth - 100}) + "\n",
            encoding="utf-8",
        )
        # identity: initially ours (pretend), then gone after the TERM
        states = {"ours": True}
        signals: list = []

        def fake_daemon_pid(_store):
            return replacement.pid if states["ours"] else None

        monkeypatch.setattr(spines, "daemon_pid", fake_daemon_pid)

        # never deliver a real signal — but ONLY during the ladder: the
        # finally-block cleanup below must deliver its kill for real
        def record_kill(_pid, sig):
            signals.append(sig)
            states["ours"] = False  # the TERM ends OUR process

        with monkeypatch.context() as ladder_ctx:
            ladder_ctx.setattr(os, "kill", record_kill)
            ladder_ctx.setattr(spines.time, "sleep", lambda _s: None)
            assert spines.stop_daemon(store) is True
        assert signals == [signal.SIGTERM]  # TERM only — never SIGKILL
        assert replacement.poll() is None  # the replacement was never touched
        assert not (store.run / "pid").exists()  # ours confirmed gone
    finally:
        with contextlib.suppress(Exception):
            replacement.kill()
            replacement.wait(timeout=10)


@pytest.mark.platforms("posix")
def test_stop_tmux_requires_positive_absence_evidence(tmp_path, monkeypatch):
    """A failing has-session probe proves absence only when it says so; a
    permission error is unknown, not gone (round-6 review P1)."""
    from hermes_cli.mission import spines

    store = _mission(tmp_path, "s39")

    class Proc:
        def __init__(self, rc, err=""):
            self.returncode = rc
            self.stderr = err

    def run_perm_denied(cmd, **_kw):
        return Proc(1, "permission denied")

    monkeypatch.setattr(spines.subprocess, "run", run_perm_denied)
    assert spines.stop_tmux(store) is False

    def run_gone(cmd, **_kw):
        if "kill-session" in cmd:
            return Proc(1, "error connecting")
        return Proc(1, "can't find session: x")

    monkeypatch.setattr(spines.subprocess, "run", run_gone)
    assert spines.stop_tmux(store) is True

    def run_killed(cmd, **_kw):
        return Proc(0, "")

    monkeypatch.setattr(spines.subprocess, "run", run_killed)
    assert spines.stop_tmux(store) is True


@pytest.mark.platforms("posix")
def test_resume_during_executor_cycle_evaluates_inbox_not_cycle_end(tmp_path):
    """An operator resume filed DURING the executor cycle: commit_cycle
    preserves the INBOX; the supervisor must NOT evaluate its own CYCLE_END
    against the operator's generation — loop-top admission consumes the
    operator's request exactly once (round-7 review P0-1)."""
    store = _mission(tmp_path, "s40")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-c"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"directive": "GOAL_MET"},  # the operator's INBOX evaluation
        ],
    )
    sup = make_supervisor(store, runner)
    from hermes_cli.subcommands import mission as mission_cli

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)
    original_spawn = runner.spawn

    def spawn_with_resume(argv, env=None, stdout=None):
        proc = original_spawn(argv, env=env, stdout=stdout)
        if "go_prompt_cycle1" in str(argv[0]):  # the executor cycle itself
            mission_cli.cmd_resume(args)
        return proc

    runner.spawn = spawn_with_resume
    thread, result = run_in_thread(sup)
    thread.join(timeout=15)
    assert not thread.is_alive()
    assert result["rc"] == 0
    log = _sup_log(store)
    assert "trigger=CYCLE_END" not in log  # never evaluated our trigger
    assert "pending-superseded" in log
    assert log.count("trigger=INBOX") == 1  # the operator's request, once
    assert "executor-start | cycle 2" not in log
    assert store.has_flag("SLEEP")
    assert store.load_state()["cycle"] == 1  # the cycle ran and committed


@pytest.mark.platforms("posix")
def test_stale_resume_does_not_acknowledge_a_new_interruption(tmp_path):
    """An INBOX queued for an EARLIER interruption must not acknowledge a
    LATER one: acknowledgement binds to the in-flight token (round-7
    review P0-2)."""
    store = _mission(tmp_path, "s41")
    state = store.load_state()
    # a NEW unresolved execution (token B), acknowledged only for an OLD one
    state["in_flight"] = {"role": "evaluator", "directive": 7, "token": "tok-B"}
    state["ack_in_flight"] = "tok-A"  # the resume answered tok-A, not tok-B
    state["pending_eval"] = "INBOX"
    store.save_state(state)
    runner = FakeRunner(store, [], [])
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "unresolved in-flight execution" in log  # NOT acknowledged
    assert runner.spawned == []  # no evaluator launched on top of it
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_missing_turn_report_fails_closed(tmp_path):
    """rc=1 with NO turn report (the report write itself failed): settlement
    is unknown — pause, never the CRASH path (round-7 review P0-3)."""
    store = _mission(tmp_path, "s42")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 1, "session": "local-m", "no_report": True}],
        evaluator_steps=[{"directive": "CONTINUE"}],  # bootstrap only
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "uncertain-stop" in log
    assert store.load_state()["last_stop"] == "interrupted"
    assert "trigger=CRASH" not in log
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_malformed_state_never_admits_the_executor(tmp_path):
    """Malformed/unreadable state.json: admission refuses (never substitutes
    defaults and runs the executor); the supervisor escalates and exits
    non-zero; the file is not modified; cmd_resume also refuses (round-7
    review P0-4)."""
    store = _mission(tmp_path, "s43")
    # existing directives: defaults-based admission would run the executor
    (store.directives / "0000-seed.md").write_text(
        "# Directive — seed\nverdict: CONTINUE\n", encoding="utf-8"
    )
    store.state_file.write_text("{not json", encoding="utf-8")
    before = store.state_file.read_text(encoding="utf-8")
    runner = FakeRunner(store, [], [])
    sup = make_supervisor(store, runner)
    rc = sup.run()
    assert rc == 1
    log = _sup_log(store)
    assert "state-error" in log
    assert runner.spawned == []  # nothing admitted on defaults
    assert store.has_flag("PAUSE")
    assert store.state_file.read_text(encoding="utf-8") == before  # untouched

    from hermes_cli.subcommands import mission as mission_cli

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)
    with pytest.raises(SystemExit, match="cannot resume"):
        mission_cli.cmd_resume(args)
    assert store.state_file.read_text(encoding="utf-8") == before


@pytest.mark.platforms("posix")
def test_delayed_resume_never_releases_a_newer_pause(tmp_path, monkeypatch):
    """A resume may only release the pause it OBSERVED: a newer escalation
    that arrived while the resume command ran keeps its pause (round-8
    review P0-1)."""
    from hermes_cli.subcommands import mission as mission_cli

    store = _mission(tmp_path, "s44")
    store.set_flag_locked("PAUSE", "pause-A")  # the pause the operator saw

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)

    # a NEWER escalation lands between the resume's observation and its
    # release (hooked into the transition the resume performs; patched on
    # the CLASS because cmd_resume builds its own store instance)
    from hermes_cli.mission.store import MissionStore

    real_transition = MissionStore.set_operator_transition

    def transition_with_new_escalation(self, updates):
        real_transition(self, updates)
        self.set_flag_locked("PAUSE", "pause-B")  # the newer escalation

    monkeypatch.setattr(
        MissionStore, "set_operator_transition", transition_with_new_escalation
    )
    mission_cli.cmd_resume(args)
    # the newer pause stands; the operator must answer IT and resume again
    assert store.has_flag("PAUSE")
    assert store.flag_token("PAUSE") == "pause-B"
    # the unit under the interleaving: conditional release refuses the old token
    assert store.clear_flag_if("PAUSE", "pause-A") is False
    assert store.clear_flag_if("PAUSE", "pause-B") is True
    assert not store.has_flag("PAUSE")


@pytest.mark.platforms("posix")
def test_earlier_turn_report_is_not_settlement_evidence(tmp_path):
    """One child can write several turn reports; if the final write fails,
    an EARLIER turn's surviving report must not authorize continuation —
    the report's exit code must agree with the observed exit (round-8
    review P0-2)."""
    store = _mission(tmp_path, "s45")
    runner = FakeRunner(
        store,
        executor_steps=[
            {
                "rc": 1,  # the final turn failed with rc=1...
                "session": "local-e",
                "report_exit_code": 0,  # ...but the surviving report is the
                # EARLIER successful turn's (exit 0)
            }
        ],
        evaluator_steps=[{"directive": "CONTINUE"}],  # bootstrap only
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    log = _sup_log(store)
    assert "uncertain-stop" in log  # mismatched report = no evidence
    assert "trigger=CRASH" not in log
    store.set_flag("SLEEP")  # teardown: never admit an unconfigured evaluator
    thread.join(timeout=10)


@pytest.mark.platforms("posix")
def test_shape_invalid_state_never_admits_and_routine_saves_refuse(tmp_path):
    """`[]`/`null` state documents and corruption arriving DURING a routine
    supervisor save both fail closed (round-8 review P0-3)."""
    store = _mission(tmp_path, "s46")
    (store.directives / "0000-seed.md").write_text(
        "# Directive — seed\nverdict: CONTINUE\n", encoding="utf-8"
    )
    for bad in ("[]", "null"):
        store.state_file.write_text(bad, encoding="utf-8")
        runner = FakeRunner(store, [], [])
        sup = make_supervisor(store, runner)
        assert sup.run() == 1
        assert "state-error" in _sup_log(store)
        assert runner.spawned == []
        assert store.state_file.read_text(encoding="utf-8") == bad  # untouched
        store.clear_flag("PAUSE")
    # corruption during a routine save: the save REFUSES instead of
    # replacing the file (which would erase the pending evaluation)
    store.state_file.write_text(
        '{"cycle": 2, "pending_gen": 1, "pending_eval": "CYCLE_END"}', encoding="utf-8"
    )
    state = store.load_state()
    state["in_flight"] = {"role": "executor", "cycle": 3, "token": "t"}
    store.state_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot parse"):
        store.save_state(state)
    assert store.state_file.read_text(encoding="utf-8") == "{corrupt"


@pytest.mark.platforms("posix")
def test_real_escalate_keeps_pause_identity(tmp_path, monkeypatch):
    """The production escalate() must leave a token-bearing pause: the
    delayed-resume release refuses everything except the pause it observed
    (round-9 review P0-1 — the regression previously bypassed escalate)."""
    store = _mission(tmp_path, "s47")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 0, "session": "local-pi"}],
        evaluator_steps=[
            {"directive": "CONTINUE"},  # bootstrap
            {"rc": 1},  # CYCLE_END attempt 1: settled failure
            {"rc": 1},  # attempt 2: the evaluation fails -> escalate
        ],
    )
    sup = make_supervisor(store, runner)
    from hermes_cli.subcommands import mission as mission_cli

    class _Args:
        pass

    args = _Args()
    args.mission_dir = str(store.root)

    # the operator's resume runs BETWEEN two real escalations
    original_escalate = sup.escalate

    calls = {"n": 0}
    second_escalation = threading.Event()

    def escalate_and_resume_after_first(reason: str) -> None:
        original_escalate(reason)  # REAL escalate: PAUSE with a fresh token
        assert store.flag_token("PAUSE"), "escalate destroyed its own pause token"
        calls["n"] += 1
        if calls["n"] == 1:  # explicit first-call guard (INBOX.md exists from init)
            (store.root / "INBOX.md").write_text(
                "## answer\ncontinue\n", encoding="utf-8"
            )
            mission_cli.cmd_resume(args)  # releases THIS pause only
            # a NEWER escalation arrives after the resume completed
            original_escalate("a newer interruption")
            second_escalation.set()

    sup.escalate = escalate_and_resume_after_first
    thread, _result = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    assert second_escalation.wait(timeout=5), "the second escalation never ran"
    # the newer pause stands; no INBOX evaluation was admitted over it
    assert store.flag_token("PAUSE"), "the newer escalation's token survived"
    log = _sup_log(store)
    assert "trigger=INBOX" not in log
    assert "executor-start | cycle 2" not in log
    # end the pause wait cleanly
    store.set_flag("SLEEP")
    thread.join(timeout=15)
    assert not thread.is_alive()


@pytest.mark.platforms("posix")
def test_tombstone_and_muted_diagnostic_are_not_settlement(tmp_path):
    """Round-9 review P0-2, both follow-up cases: a tombstone left by a
    turn whose report write failed, and an rc=0 exit whose report carries a
    muted diagnostic turn's gateway_connection — both unsettled."""
    # (a) the final settlement write itself failed (best-effort writes):
    # NO settlement evidence exists -> unsettled, fail closed
    store = _mission(tmp_path, "s48")
    runner = FakeRunner(
        store,
        executor_steps=[{"rc": 1, "session": "local-t1", "no_report": True}],
        evaluator_steps=[{"directive": "CONTINUE"}],
    )
    sup = make_supervisor(store, runner)
    thread, _ = run_in_thread(sup)
    assert wait_until(lambda: store.has_flag("PAUSE")), _sup_log(store)
    assert "uncertain-stop" in _sup_log(store)
    assert "trigger=CRASH" not in _sup_log(store)
    store.set_flag("SLEEP")
    thread.join(timeout=10)

    # (b) suppressed diagnostic follow-up: exit 0, report carries the
    # muted diagnostic turn's failure_reason
    store2 = _mission(tmp_path, "s48b")
    runner2 = FakeRunner(
        store2,
        executor_steps=[
            {"rc": 0, "session": "local-t2", "failure_reason": "gateway_connection"}
        ],
        evaluator_steps=[{"directive": "CONTINUE"}],
    )
    sup2 = make_supervisor(store2, runner2)
    thread2, _ = run_in_thread(sup2)
    assert wait_until(lambda: store2.has_flag("PAUSE")), _sup_log(store2)
    assert "uncertain-stop" in _sup_log(store2)
    assert store2.load_state()["last_stop"] == "interrupted"
    store2.set_flag("SLEEP")
    thread2.join(timeout=10)


@pytest.mark.parametrize("bad", ["[]", "null", "{corrupt"])
@pytest.mark.platforms("posix")
def test_every_state_reader_refuses_every_corruption(tmp_path, bad):
    """Admission snapshot, operator transition AND routine saves raise on
    all corruption forms — one shared strict decoder (round-9 P0-3)."""
    store = _mission(tmp_path, f"s49-{bad.strip('{}') or 'x'}")
    store.state_file.write_text(
        '{"cycle": 2, "pending_gen": 1, "pending_eval": "CYCLE_END"}',
        encoding="utf-8",
    )
    store.state_file.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        store.admission_snapshot()
    with pytest.raises(ValueError):
        store.set_operator_transition({"pending_eval": "INBOX"})
    with pytest.raises(ValueError):
        store.save_state({"cycle": 3})
    assert store.state_file.read_text(encoding="utf-8") == bad  # untouched


@pytest.mark.platforms("posix")
def test_real_driver_settlement_sequences(tmp_path):
    """The reviewer's driver-level sequences against the REAL quiet-driver
    logic (not the fake runner): presentation-then-stop in the notification
    loop, and steer admission gated on the tracked settlement class."""
    from hermes_cli import quiet_single_query as qsq
    from hermes_cli import single_query_steer as steer_mod

    def event_text_pair(text, kind="completion"):
        return ({"kind": kind, "payload": {}}, text)

    def decide(follow, muted, last="main answer"):
        """The production decision with the mute classification pinned: the
        sequences under test are OUR presentation-then-stop ordering, not
        the notification classifier itself."""
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(qsq, "_diagnostic_only_wake_muted", lambda _e: muted)
            return qsq.after_follow_up_decision(
                follow,
                [event_text_pair("x")],
                last,
            )

    # (1) muted disconnect: presentation unchanged, follow-ups stop
    follow = {"final_response": "", "failure_reason": "gateway_connection"}
    last, stop = decide(follow, muted=True)
    assert last == "main answer" and stop is True

    # (2) VISIBLE disconnect: presentation displaced (drives exit 1), stop
    last, stop = decide(follow, muted=False)
    assert last is follow and stop is True

    # (3) visible timeout failure: displaced, but the loop CONTINUES
    # (round-11 regression: this must not exit 0)
    timeout_follow = {"final_response": "", "failure_reason": "timeout"}
    last, stop = decide(timeout_follow, muted=False)
    assert last is timeout_follow and stop is False

    # (4) muted success: presentation unchanged, loop continues
    success = {"final_response": "ok"}
    last, stop = decide(success, muted=True)
    assert last == "main answer" and stop is False

    # (5) the pending-steer sequence with the corrected gate: a steer may
    # NOT run after an unknown outcome, even when the presentation result
    # is still the successful main turn
    steered = []
    steers = ["/steer do more"]

    def take():
        pending = steers[:]
        steers.clear()
        return pending

    def run_steer(text):
        steered.append(text)
        return False

    presentation_result = {"final_response": "main ok"}  # success
    last_failure_reason = "gateway_connection"  # but the tracked class says unknown
    may_run = (
        last_failure_reason != "gateway_connection"
        and steer_mod.may_run_steer_turns(presentation_result)
    )
    assert may_run is False
    steer_mod.deliver_leftover_steers(take, run_steer, may_run=may_run)
    assert steered == []  # the steer never ran
    # and the gate admits when the tracked class is clean
    steers.append("/steer do more")  # a fresh pending steer
    clean_failure_reason = None  # the tracked class: no unknown outcome
    may_run = clean_failure_reason != "gateway_connection" and (
        steer_mod.may_run_steer_turns(presentation_result)
    )
    steer_mod.deliver_leftover_steers(take, run_steer, may_run=may_run)
    assert steered == ["/steer do more"]
