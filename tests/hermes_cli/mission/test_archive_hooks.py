"""C5 auto-archive hook tests: the real supervisor state machine on scratch stores.

Covers: cycle-end archives exactly the COMPLETED subagent children (in-flight
and already-archived skipped, idempotent), GOAL_MET/BLOCKED archive the whole
mission set (executor + children + recorded evaluator ids), ESCALATE archives
nothing, archive errors are logged and never fail the cycle, and D8 records
evaluator session ids in state.json evaluator_sessions[].
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from hermes_cli.mission import archive as archive_mod
from hermes_cli.mission import supervisor as supervisor_mod
from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import Supervisor
from persistence.conversation.sessions import NewSession

POLL = 0.01
_real_sleep = time.sleep


class _Proc:
    def __init__(self, rc: int, out: str) -> None:
        self._rc = rc
        self.pid = 2147483000  # nonexistent: group-kill suppresses and falls back
        self.returncode = rc
        self.stdout = None

    def poll(self) -> int:
        return self._rc

    def wait(self, timeout: float | None = None) -> int:
        return self._rc

    def send_signal(self, sig: int) -> None:
        pass

    def kill(self) -> None:
        pass

    def terminate(self) -> None:
        pass


class _Runner:
    """Scenario runner: executor steps keyed by go_prompt*, evaluator steps by eval_prompt*."""

    def __init__(self, store: MissionStore, executor_steps: list[dict], evaluator_steps: list[dict]) -> None:
        self.store = store
        self.executor_steps = list(executor_steps)
        self.evaluator_steps = list(evaluator_steps)
        self.spawned: list[str] = []

    def spawn(self, argv: list[str], env=None, stdout=None):
        name = Path(argv[0]).name
        self.spawned.append(name)
        if name.startswith("go_prompt"):
            assert self.executor_steps, f"unexpected executor spawn: {name}"
            step = self.executor_steps.pop(0)
            out = step.get("out", "")
            if step.get("session"):
                out = f"session_id: {step['session']}\n{out}"
            rc = step.get("rc", 0)
        else:
            assert self.evaluator_steps, f"unexpected evaluator spawn: {name}"
            step = self.evaluator_steps.pop(0)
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
                staged_path.write_text(
                    f"# Directive {staged_path.parent.name} — test\n"
                    f"verdict: {directive}\ncycle: 0\n\n"
                    "## Assessment\n\n## Instructions\n1. x\n\n## Plan changes\nnone\n",
                    encoding="utf-8",
                )
            out = f"MISSION-VERDICT: {directive}\n" if directive else ""
            if step.get("session"):
                out = f"session_id: {step['session']}\n{out}"
            rc = step.get("rc", 0)
        proc = _Proc(rc, out)
        settlement_path = (env or {}).get("HERMES_MISSION_SETTLEMENT_FILE")
        if settlement_path and not step.get("no_report"):
            Path(settlement_path).write_text(
                json.dumps({"pid": proc.pid, "exit_code": rc}), encoding="utf-8"
            )
        if stdout is not None and out:
            stdout.write(out)
            stdout.flush()
        return proc


@pytest.fixture(autouse=True)
def _fast_sleep(monkeypatch):
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda _s: _real_sleep(0.002))


@pytest.fixture
def profile_stores(tmp_path, monkeypatch):
    """Scratch executor/evaluator profile stores; archive.open_profile_sessions routes to them."""
    from persistence_assembly import open_persistence, profile_scope

    opened = []

    def make(name):
        home = tmp_path / name
        home.mkdir(parents=True, exist_ok=True)
        handle = open_persistence(profile_scope(home=home), eager=True)
        opened.append(handle)
        return handle

    executor = make("executor-profile")
    evaluator = make("evaluator-profile")
    monkeypatch.setattr(
        archive_mod,
        "open_profile_sessions",
        lambda profile: evaluator.sessions if profile == "mission-evaluator" else executor.sessions,
    )
    yield executor.sessions, evaluator.sessions
    for handle in opened:
        try:
            handle.close()
        except Exception:
            pass


def _mission(tmp_path, slug):
    store = MissionStore.init(slug, root=tmp_path / "missions")
    store.goal.write_text(
        "# Goal: test goal\n\n## Constraints\n- stay inside the mission dir\n\n"
        "## Acceptance criteria\n- artifacts/x exists\n\n## Done means\n- criteria pass\n",
        encoding="utf-8",
    )
    return store


def _sup(store, runner) -> Supervisor:
    return Supervisor(store, runner=runner, poll_interval=POLL, notifier=lambda _t: None)


def _seed_executor(sessions, executor="exec-1"):
    sessions.create(NewSession(session_id=executor, source="oneshot"))
    sessions.create(NewSession(session_id="child-done-a", source="subagent", parent_session_id=executor))
    sessions.end("child-done-a", "completed")
    sessions.create(NewSession(session_id="child-done-b", source="subagent", parent_session_id=executor))
    sessions.end("child-done-b", "completed")
    sessions.create(NewSession(session_id="child-live", source="subagent", parent_session_id=executor))
    sessions.create(NewSession(session_id="child-arch", source="subagent", parent_session_id=executor))
    sessions.end("child-arch", "completed")
    sessions.set_archived("child-arch", True)
    sessions.create(NewSession(session_id="exec-2", source="oneshot"))
    sessions.create(NewSession(session_id="child-other", source="subagent", parent_session_id="exec-2"))
    sessions.end("child-other", "completed")


def _archived(sessions, sid):
    record = sessions.get(sid)
    assert record is not None, f"missing session row {sid}"
    return bool(record.archived), bool(record.auto_archived)


def _run_until(sup, predicate, timeout=10.0):
    thread = threading.Thread(target=sup.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            break
        _real_sleep(0.01)
    return thread


def _sup_log(store: MissionStore) -> str:
    path = store.run / "supervisor.log"
    return path.read_text(encoding="utf-8-sig") if path.exists() else ""


def test_cycle_end_archives_completed_children_and_escalate_archives_no_mission_set(tmp_path, profile_stores):
    executor, evaluator = profile_stores
    _seed_executor(executor)
    evaluator.create(NewSession(session_id="eval-1", source="oneshot"))
    store = _mission(tmp_path, "c5-escalate")
    runner = _Runner(
        store,
        [{"rc": 0, "session": "exec-1"}],
        [{"directive": "CONTINUE"}, {"directive": "ESCALATE", "session": "eval-1"}],
    )
    sup = _sup(store, runner)

    thread = _run_until(sup, lambda: store.has_flag("PAUSE") and "escalated" in _sup_log(store))
    sup.terminated = True
    thread.join(timeout=10)
    assert not thread.is_alive()

    # cycle-end: exactly the completed, not-yet-archived children of exec-1
    assert _archived(executor, "child-done-a") == (True, False)
    assert _archived(executor, "child-done-b") == (True, False)
    assert _archived(executor, "child-live") == (False, False), "in-flight children are never archived"
    assert _archived(executor, "child-arch") == (True, False), "already-archived rows are left as they were"
    assert _archived(executor, "child-other") == (False, False), "another mission's child is untouched"
    # ESCALATE: the mission set (executor + evaluator) is NOT archived
    assert _archived(executor, "exec-1") == (False, False)
    assert _archived(evaluator, "eval-1") == (False, False)
    # D8 recorded the evaluator session id; the log names both events
    assert store.load_state()["evaluator_sessions"] == ["eval-1"]
    log_text = store.log.read_text(encoding="utf-8")
    assert "archived 2 completed subagent session(s)" in log_text
    assert "evaluator-session | eval-1" in _sup_log(store)
    sup_log = _sup_log(store)
    assert "archive-children | archived 2:" in sup_log
    assert "child-done-a" in sup_log and "child-done-b" in sup_log
    assert "archive-mission-set" not in _sup_log(store)


def test_goal_met_archives_the_whole_mission_set_including_evaluator(tmp_path, profile_stores):
    executor, evaluator = profile_stores
    _seed_executor(executor)
    evaluator.create(NewSession(session_id="eval-g", source="oneshot"))
    store = _mission(tmp_path, "c5-goal")
    runner = _Runner(
        store,
        [{"rc": 0, "session": "exec-1"}],
        [{"directive": "CONTINUE"}, {"directive": "GOAL_MET", "session": "eval-g"}],
    )
    sup = _sup(store, runner)
    assert sup.run() == 0
    assert store.has_flag("SLEEP")

    assert _archived(executor, "exec-1") == (True, False)
    for child in ("child-done-a", "child-done-b", "child-live", "child-arch"):
        assert _archived(executor, child)[0] is True, f"{child} belongs to the finished mission"
        assert _archived(executor, child)[1] is False
    assert _archived(executor, "child-other") == (False, False)
    assert _archived(evaluator, "eval-g") == (True, False)
    assert store.load_state()["evaluator_sessions"] == ["eval-g"]
    sup_log = _sup_log(store)
    assert "evaluator-session | eval-g" in sup_log
    assert "archive-mission-set |" in sup_log
    assert "archive-evaluator | archived 1: eval-g" in sup_log
    log_text = store.log.read_text(encoding="utf-8")
    assert "goal-met" in log_text
    assert "archived 1 evaluator session(s)" in log_text
    assert log_text.index("goal-met") < log_text.index("mission session(s)"), "flag/log durable before the archive"


def test_blocked_archives_mission_set(tmp_path, profile_stores):
    executor, evaluator = profile_stores
    _seed_executor(executor)
    evaluator.create(NewSession(session_id="eval-b", source="oneshot"))
    store = _mission(tmp_path, "c5-blocked")
    runner = _Runner(
        store,
        [{"rc": 0, "session": "exec-1"}],
        [{"directive": "CONTINUE"}, {"directive": "BLOCKED", "session": "eval-b"}],
    )
    sup = _sup(store, runner)
    thread = _run_until(sup, lambda: store.has_flag("PAUSE") and "archive-mission-set" in _sup_log(store))
    sup.terminated = True
    thread.join(timeout=10)
    assert not thread.is_alive()

    assert _archived(executor, "exec-1") == (True, False)
    assert _archived(executor, "child-done-a")[0] is True
    assert _archived(evaluator, "eval-b") == (True, False)
    assert store.load_state()["evaluator_sessions"] == ["eval-b"]
    assert "archive-mission-set" in _sup_log(store)


def test_cycle_end_archive_is_idempotent(tmp_path, profile_stores):
    executor, _evaluator = profile_stores
    _seed_executor(executor)
    store = _mission(tmp_path, "c5-idem")
    sup = _sup(store, _Runner(store, [], []))
    sup.state["executor_session"] = "exec-1"
    sup._archive_cycle_children()
    sup._archive_cycle_children()
    log_text = store.log.read_text(encoding="utf-8")
    assert log_text.count("archived 2 completed subagent session(s)") == 1
    assert _archived(executor, "child-done-a") == (True, False)


def test_archive_error_is_logged_and_never_fails_the_cycle(tmp_path, profile_stores, monkeypatch):
    executor, _evaluator = profile_stores
    _seed_executor(executor)
    store = _mission(tmp_path, "c5-err")
    runner = _Runner(store, [{"rc": 0, "session": "exec-1"}], [{"directive": "CONTINUE"}, {"directive": "GOAL_MET"}])
    sup = _sup(store, runner)
    monkeypatch.setattr(
        archive_mod,
        "archive_completed_children",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-archive")),
    )
    monkeypatch.setattr(
        archive_mod,
        "archive_mission_set",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-mission-set")),
    )
    assert sup.run() == 0, "an archive error must never fail the cycle or the verdict"
    assert store.has_flag("SLEEP")
    log_text = store.log.read_text(encoding="utf-8")
    assert "goal-met" in log_text
    assert "archive failed: boom-archive" in log_text
    assert "archive failed: boom-mission-set" in log_text
    sup_log = _sup_log(store)
    assert "archive-error | cycle-end archive failed: RuntimeError: boom-archive" in sup_log
    assert "archive-error | mission-set archive failed: RuntimeError: boom-mission-set" in sup_log


def test_per_session_archive_error_is_recorded_and_skipped(tmp_path, profile_stores):
    executor, _evaluator = profile_stores
    _seed_executor(executor)
    store = _mission(tmp_path, "c5-err2")
    sup = _sup(store, _Runner(store, [], []))
    sup.state["executor_session"] = "exec-1"

    class _Flaky:
        def __init__(self, inner):
            self.inner = inner

        def get(self, sid):
            return self.inner.get(sid)

        def list_sessions(self, *a, **kw):
            return self.inner.list_sessions(*a, **kw)

        def set_archived(self, sid, archived):
            if sid == "child-done-b":
                raise RuntimeError("row locked")
            return self.inner.set_archived(sid, archived)

    original = archive_mod.open_profile_sessions
    archive_mod.open_profile_sessions = lambda _p: _Flaky(executor)
    try:
        sup._archive_cycle_children()
    finally:
        archive_mod.open_profile_sessions = original
    assert _archived(executor, "child-done-a") == (True, False)
    assert _archived(executor, "child-done-b") == (False, False), "the failed id stays unarchived"
    log_text = store.log.read_text(encoding="utf-8")
    assert "archive failed for child-done-b: RuntimeError: row locked" in log_text
    assert "archived 1 completed subagent session(s)" in log_text


def test_d8_evaluator_session_ids_recorded_once(tmp_path, profile_stores):
    store = _mission(tmp_path, "c5-d8")
    sup = _sup(store, _Runner(store, [], []))
    sup.state["evaluator_sessions"] = []
    sup._capture_evaluator_session_id("noise\nsession_id: eval-x\n")
    sup._capture_evaluator_session_id("session_id: eval-x\n")
    sup._capture_evaluator_session_id("session_id: eval-y\n")
    assert sup.state["evaluator_sessions"] == ["eval-x", "eval-y"]
    assert store.load_state()["evaluator_sessions"] == ["eval-x", "eval-y"]
    assert _sup_log(store).count("evaluator-session | eval-x") == 1
