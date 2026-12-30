"""C5b naming-wiring tests: --title on fresh spawns, per-cycle executor title refresh."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli.mission import archive as archive_mod
from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import (
    CliHermesRunner,
    Supervisor,
    evaluator_title,
    executor_title,
    mission_slug,
)
from persistence.conversation.sessions import NewSession, TitleSource

POLL = 0.01
_real_sleep = time.sleep


class _Proc:
    def __init__(self, rc: int, out: str) -> None:
        self._rc = rc
        self.pid = 2147483000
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
    """Executor-only fake runner (evaluator argv is covered by the CliHermesRunner tests)."""

    def __init__(self, store: MissionStore, executor_steps: list[dict]) -> None:
        self.store = store
        self.executor_steps = list(executor_steps)

    def spawn(self, argv: list[str], env=None, stdout=None):
        name = Path(argv[0]).name
        assert name.startswith("go_prompt"), f"unexpected spawn: {name}"
        step = self.executor_steps.pop(0)
        out = step.get("out", "")
        if step.get("session"):
            out = f"session_id: {step['session']}\n{out}"
        rc = step.get("rc", 0)
        proc = _Proc(rc, out)
        settlement_path = (env or {}).get("HERMES_MISSION_SETTLEMENT_FILE")
        if settlement_path and not step.get("no_report"):
            import json

            Path(settlement_path).write_text(
                json.dumps({"pid": proc.pid, "exit_code": rc}), encoding="utf-8"
            )
        if stdout is not None and out:
            stdout.write(out)
            stdout.flush()
        return proc


@pytest.fixture(autouse=True)
def _fast_sleep(monkeypatch):
    from hermes_cli.mission import supervisor as supervisor_mod

    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda _s: _real_sleep(0.002))


@pytest.fixture
def scratch_sessions(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "executor-profile"
    home.mkdir(parents=True, exist_ok=True)
    handle = open_persistence(profile_scope(home=home), eager=True)
    monkeypatch.setattr(archive_mod, "open_profile_sessions", lambda _profile: handle.sessions)
    yield handle.sessions
    try:
        handle.close()
    except Exception:
        pass


def _mission(tmp_path, slug):
    store = MissionStore.init(slug, root=tmp_path / "missions")
    store.goal.write_text(
        "# Goal: test goal\n\n## Constraints\n- x\n\n## Acceptance criteria\n- y\n\n## Done means\n- z\n",
        encoding="utf-8",
    )
    return store


def _mission_root(tmp_path, slug="2026-12-19_0309_missions-view"):
    root = tmp_path / slug
    (root / "run").mkdir(parents=True, exist_ok=True)
    return root


def _cli_runner(monkeypatch):
    monkeypatch.setattr("hermes_cli.chat_launch.hermes_command", lambda args: ["hermes", *args])
    return CliHermesRunner()


def test_slug_derivation():
    assert mission_slug("2026-12-19_0309_missions-view") == "missions-view"
    assert mission_slug("/home/x/plans/2026-12/2026-12-18_2339_desktop-sessionui-perf") == "desktop-sessionui-perf"
    assert mission_slug("2026-01-02_0304_plain") == "plain"
    assert mission_slug("no-prefix-mission") == "no-prefix-mission"
    assert mission_slug("/") == "mission"
    assert executor_title("missions-view", 1) == "mission missions-view — executor cycle 1"
    assert evaluator_title("missions-view", 14) == "mission missions-view — evaluator d0014"


def test_executor_bootstrap_argv_carries_title_and_resume_never_does(monkeypatch, tmp_path):
    runner = _cli_runner(monkeypatch)
    root = _mission_root(tmp_path)
    query_file = root / "run" / "go_prompt_cycle1.md"
    fresh = {"max_turns": 40, "run_budget_seconds": 3600, "profile": "default", "yolo": False, "cycle": 0}
    argv = runner.executor_argv(fresh, query_file)
    assert "--title" in argv
    assert argv[argv.index("--title") + 1] == "mission missions-view — executor cycle 1"
    assert "--resume" not in argv
    # the title flag sits on the chat subparser (after the subcommand)
    assert argv.index("chat") < argv.index("--title")

    resumed = dict(fresh, executor_session="local-zz", cycle=3)
    argv = runner.executor_argv(resumed, query_file)
    assert "--title" not in argv, "a resumed executor session must never carry --title"
    assert argv[argv.index("--resume") + 1] == "local-zz"


def test_evaluator_argv_title_on_first_attempt_only(monkeypatch, tmp_path):
    runner = _cli_runner(monkeypatch)
    root = _mission_root(tmp_path)
    query_file = root / "run" / "eval_prompt_d0007.md"
    state = {"evaluator_profile": "mission-evaluator", "eval_run_budget_seconds": 600}

    argv = runner.evaluator_argv(state, query_file, 7, attempt=1)
    assert argv[argv.index("--title") + 1] == "mission missions-view — evaluator d0007"
    assert argv.index("chat") < argv.index("--title")
    assert "-Q" in argv

    retry = runner.evaluator_argv(state, query_file, 7, attempt=2)
    assert "--title" not in retry, "a retry attempt's session stays untitled"
    assert "-Q" in retry

    plain = runner.evaluator_argv(state, query_file)
    assert "--title" not in plain


def test_per_cycle_refresh_moves_the_executor_title(tmp_path, scratch_sessions):
    scratch_sessions.create(NewSession(session_id="exec-1", source="oneshot"))
    scratch_sessions.set_title("exec-1", "mission missions-view — executor cycle 1")
    store = _mission(tmp_path, "missions-view")
    sup = Supervisor(store, runner=_Runner(store, []), poll_interval=POLL, notifier=lambda _t: None)
    sup.state["executor_session"] = "exec-1"
    sup.state["profile"] = "default"

    sup._refresh_executor_title(2)

    record = scratch_sessions.get("exec-1")
    assert record.title == "mission missions-view — executor cycle 2"
    assert record.title_source is TitleSource.USER, "same provenance the --title creation flag produces"
    assert record.display_name is None
    log = (store.run / "supervisor.log").read_text(encoding="utf-8-sig")
    assert "title-refresh | cycle 2: mission missions-view — executor cycle 2" in log


def test_executor_cycle_calls_the_refresh_at_spawn(tmp_path, scratch_sessions):
    scratch_sessions.create(NewSession(session_id="exec-1", source="oneshot"))
    scratch_sessions.set_title("exec-1", "mission missions-view — executor cycle 1")
    store = _mission(tmp_path, "missions-view")
    runner = _Runner(store, [{"rc": 0, "session": "exec-1"}])
    sup = Supervisor(store, runner=runner, poll_interval=POLL, notifier=lambda _t: None)
    sup.state["cycle"] = 1
    sup.state["executor_session"] = "exec-1"
    sup.state["profile"] = "default"
    cycle, rc, _out = sup.executor_cycle()
    assert (cycle, rc) == (2, 0)
    assert scratch_sessions.get_title("exec-1") == "mission missions-view — executor cycle 2"


def test_refresh_error_is_logged_and_non_fatal(tmp_path, monkeypatch):
    store = _mission(tmp_path, "missions-view")
    sup = Supervisor(store, runner=_Runner(store, []), poll_interval=POLL, notifier=lambda _t: None)
    sup.state["executor_session"] = "exec-1"
    monkeypatch.setattr(
        archive_mod, "open_profile_sessions", lambda _p: (_ for _ in ()).throw(RuntimeError("no store"))
    )
    sup._refresh_executor_title(2)  # must not raise
    log = (store.run / "supervisor.log").read_text(encoding="utf-8-sig")
    assert "title-refresh-error | cycle 2: RuntimeError: no store" in log
    assert "title refresh failed: no store" in store.log.read_text(encoding="utf-8")


def test_refresh_title_collision_is_logged_and_non_fatal(tmp_path, monkeypatch):
    store = _mission(tmp_path, "missions-view")
    sup = Supervisor(store, runner=_Runner(store, []), poll_interval=POLL, notifier=lambda _t: None)
    sup.state["executor_session"] = "exec-1"

    class _Sessions:
        def set_title(self, sid, title):
            raise ValueError(f"Title '{title}' is already in use by session other")

    monkeypatch.setattr(archive_mod, "open_profile_sessions", lambda _p: _Sessions())
    sup._refresh_executor_title(3)
    log = (store.run / "supervisor.log").read_text(encoding="utf-8-sig")
    assert "title-refresh-error | cycle 3: ValueError" in log
    assert "title refresh failed:" in store.log.read_text(encoding="utf-8")
