"""Once the host kernel has faulted, every local terminal result warns the agent. With
``terminal.host_fault_guard: hold`` Hermes also stops piling work onto the machine: nothing new is
started (subagents, continues, auto-resumes, kanban workers, cron agent jobs). The host fact (the
kernel taint mask) is the only thing faked."""

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

import agent.host_fault_guard as guard
from agent.subagents.spawn import delegate_task
from hermes_constants import get_hermes_home
from terminal_backends.process_registry import process_registry
from tests.tools.test_delegate_auto_resume_route import _limited_child_of_session, _runner, _start
from tests.tools.test_delegate_continue import _completion, _parent, _ScriptedModel
from tests.tools.test_delegate_resumable import _db_rows
from tools.terminal_tool import terminal_tool


class _Parent:
    """A parent agent that has never delegated."""


def _fault(monkeypatch, present: bool) -> None:
    monkeypatch.setattr(guard, "kernel_fault_since_boot", lambda: present)


@pytest.fixture
def faulted_home(tmp_path, monkeypatch):
    """A Hermes home on a machine whose kernel reports a fault since boot."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(guard, "_logged_once", set())
    _fault(monkeypatch, True)
    return home


def _hold() -> None:
    """Set ``terminal.host_fault_guard: hold`` in this test's config.yaml, keeping what it holds."""
    path = get_hermes_home() / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(yaml.safe_dump({**config, "terminal": {"host_fault_guard": "hold"}}), encoding="utf-8")


@pytest.fixture
def holding_home(faulted_home):
    """The faulted machine's home with the guard set to hold new agent work."""
    _hold()
    return faulted_home


def _run_foreground_and_background(task_id: str) -> tuple[dict, dict]:
    foreground = json.loads(terminal_tool("echo hello", task_id=task_id))
    background = json.loads(terminal_tool("sleep 30", background=True, task_id=task_id))
    process_registry.kill_process(background["session_id"])
    return foreground, background


@pytest.mark.platforms("linux")
def test_by_default_a_faulted_kernel_warns_and_a_subagent_still_starts(faulted_home):
    """No config: warning is the default, holding new agent work is opt-in."""
    foreground, _background = _run_foreground_and_background("kfault-default")
    model = _ScriptedModel()
    with patch("run_agent.AIAgent", side_effect=model):
        spawned = json.loads(delegate_task(tasks=[{"goal": "inspect the repo"}], background=True,
                                           parent_agent=_parent()))
        assert spawned.get("status") == "dispatched", spawned
        _completion(spawned["delegation_id"])
    assert foreground["host_warning"] == guard.HOST_WARNING
    assert [turn["message"] for turn in model.turns] == ["inspect the repo"]


@pytest.mark.platforms("linux")
def test_local_terminal_results_warn_while_the_kernel_is_faulted(holding_home):
    foreground, background = _run_foreground_and_background("kfault-on")
    assert foreground["output"] == "hello" and foreground["exit_code"] == 0
    assert background["output"] == "Background process started"
    assert foreground["host_warning"] == background["host_warning"] == guard.HOST_WARNING


@pytest.mark.platforms("linux")
def test_a_declared_filesystem_that_is_not_mounted_warns_by_default_and_refuses_spawns_on_hold(tmp_path, monkeypatch):
    """The kernel is healthy; /etc/fstab declares a filesystem in the user's home and none is mounted."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(guard, "_logged_once", set())
    _fault(monkeypatch, False)
    monkeypatch.setattr(guard, "unmounted_declared_mounts", lambda scope: ("/home/u/data",), raising=False)
    foreground, background = _run_foreground_and_background("unmounted")
    model = _ScriptedModel()
    with patch("run_agent.AIAgent", side_effect=model):
        spawned = json.loads(delegate_task(tasks=[{"goal": "inspect the repo"}], background=True,
                                           parent_agent=_parent()))
        assert spawned.get("status") == "dispatched", spawned
        _completion(spawned["delegation_id"])
    assert foreground["host_warning"] == background["host_warning"]
    assert "/home/u/data" in foreground["host_warning"] and "underlying disk" in foreground["host_warning"]
    _hold()
    refused = json.loads(delegate_task(goal="inspect the repo", parent_agent=_Parent()))["error"]
    assert refused.startswith("Refused:") and "/home/u/data is not mounted" in refused


def test_delegate_task_starts_no_subagent_while_the_kernel_is_faulted(holding_home):
    refused = json.loads(delegate_task(goal="inspect the repo", parent_agent=_Parent()))
    assert refused == {"error": guard.SPAWN_REFUSAL}
    # Running subagents are left alone: the control actions still answer.
    assert json.loads(delegate_task(action="list", parent_agent=_Parent()))["action"] == "list"


@pytest.mark.platforms("linux")
def test_host_fault_guard_off_turns_the_reaction_off(faulted_home):
    # Bare, as a user writes it: YAML hands the reader a boolean false for it.
    (faulted_home / "config.yaml").write_text("terminal:\n  host_fault_guard: off\n", encoding="utf-8")
    foreground, background = _run_foreground_and_background("kfault-off")
    assert "host_warning" not in foreground and "host_warning" not in background
    assert guard.spawn_refusal() is None and not guard.holds_new_work("cron agent jobs")


def test_a_finished_child_is_neither_continued_nor_auto_resumed_while_the_kernel_is_faulted(tmp_path, monkeypatch):
    """The child stopped on a rate limit before the fault; the fault appears while it waits."""
    from agent.subagents.auto_resume import tick
    parent, model, sid = _limited_child_of_session(tmp_path)
    built = []
    factory, start = _start(_runner(), model, built)
    _hold()
    _fault(monkeypatch, True)
    with patch("run_agent.AIAgent", side_effect=factory):
        continued = json.loads(delegate_task(action="continue", subagent_id=sid, message="go on", parent_agent=parent))
        assert tick(start, capacity=3) == []
    state, _pinned, record = _db_rows(parent)[sid]
    assert continued["error"] == guard.SPAWN_REFUSAL and built == []
    assert (state, record.get("auto_attempts", 0), record.get("auto_off")) == ("resumable", 0, None)
    _fault(monkeypatch, False)  # after the reboot
    with patch("run_agent.AIAgent", side_effect=factory):
        assert tick(start, capacity=3) == [sid]


def test_kanban_cards_stay_queued_while_the_kernel_is_faulted(holding_home, tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli import profiles
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    monkeypatch.setattr(kbd, "_system_memory_sample", lambda: None)
    kb.init_db()
    spawns = []

    def spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42

    with kbc.connect() as conn:
        task = kb.create_task(conn, title="a", assignee="alice")
        kbd.dispatch_once(conn, spawn_fn=spawn)
        row = kb.get_task(conn, task)
        assert spawns == [] and row is not None and row.status == "ready"
        _fault(monkeypatch, False)  # after the reboot
        kbd.dispatch_once(conn, spawn_fn=spawn)
    assert spawns == [task]


def test_cron_holds_agent_jobs_due_and_still_runs_script_jobs(holding_home, monkeypatch, caplog):
    import cron.jobs as J
    import cron.scheduler as S
    from cron import scheduler_authority
    home = holding_home
    (home / "cron").mkdir()
    (home / "scripts").mkdir()
    for name, value in (("HERMES_DIR", home), ("CRON_DIR", home / "cron"),
                        ("JOBS_FILE", home / "cron" / "jobs.json"), ("OUTPUT_DIR", home / "cron" / "output")):
        monkeypatch.setattr(J, name, value)
    monkeypatch.setattr(S, "_hermes_home", home)
    monkeypatch.setattr(S, "_sweep_mcp_orphans", lambda: None)
    monkeypatch.setattr(S, "_maybe_run_worktree_maintenance", lambda: None)
    monkeypatch.setattr(scheduler_authority, "reconcile_pending", lambda *, allow_connect=True: None)
    S._running_job_ids.clear()
    launched = []  # the gateway that would run the agent turn
    monkeypatch.setattr(scheduler_authority, "run_canonical_job",
                        lambda job, **kw: launched.append(job["id"]) or (True, "doc", "ok", None))
    fires = home / "fires.txt"
    script = home / "scripts" / "fire.sh"
    script.write_text(f"#!/bin/sh\necho fired >> {fires}\necho fired\n", encoding="utf-8")
    script.chmod(0o755)
    agent = J.create_job(prompt="summarise inbox", schedule="every 1h", name="agent", deliver="local")
    J.create_job(prompt=None, schedule="every 1h", name="script", script="fire.sh", no_agent=True, deliver="local")
    stored = J.load_jobs()
    slot = (J._hermes_now() - timedelta(minutes=1)).replace(microsecond=0).isoformat()
    for job in stored:
        job["next_run_at"] = slot
    J.save_jobs(stored)

    with caplog.at_level("WARNING", logger="agent.host_fault_guard"):
        assert S.tick(verbose=False) == 1
        S.tick(verbose=False)

    held = next(job for job in J.load_jobs() if job["id"] == agent["id"])
    assert launched == [] and fires.read_text(encoding="utf-8").count("fired") == 1
    assert (held["last_run_at"], held["next_run_at"]) == (None, slot) and "pending_slot" not in held
    assert "kernel fault" in held["last_fire_error"]["detail"]
    assert len([r for r in caplog.records if "holding cron agent jobs" in r.getMessage()]) == 1
    _fault(monkeypatch, False)  # after the reboot
    S.tick(verbose=False)
    assert launched == [agent["id"]]
