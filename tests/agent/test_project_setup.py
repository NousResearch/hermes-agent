"""Contract for project preparation tasks (``hooks.project_setup``, run by ``hermes hooks setup``).

Real subprocesses against a temp checkout; the allowlist lives in the test's isolated HERMES_HOME.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import project_setup, shell_hooks


@pytest.fixture(autouse=True)
def _reset():
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _checkout(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    (root / ".git").mkdir(parents=True)
    (root / "src").mkdir()
    return root


def _script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "prep.sh"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    return path


@pytest.mark.platforms("posix")
def test_changed_script_needs_renewed_consent_and_failure_is_never_ready(tmp_path):
    root = _checkout(tmp_path, "proj")
    script = _script(tmp_path, "echo $PWD >> runs.log")
    tasks = project_setup.configured_tasks({"hooks": {"project_setup": [{"command": str(script)}]}})
    run = lambda accept: project_setup.run_setup(tasks, root=str(root), phase="init", accept=accept, interactive=False)

    # Present in config alone is not consent.
    assert run(False)["status"] == "needs_consent" and not (root / "runs.log").exists()
    assert run(True)["status"] == "ready"
    assert run(False)["status"] == "ready"  # the recorded approval holds while the script is unchanged
    assert (root / "runs.log").read_text().split() == [str(root), str(root)]  # once per run, in the root

    script.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
    stale = run(False)
    assert stale["status"] == "needs_consent" and stale["tasks"][0]["status"] == "changed"
    failed = run(True)
    assert failed["status"] == "failed" and failed["tasks"][0]["returncode"] == 3


@pytest.mark.platforms("posix")
def test_relative_consent_follows_execution_directory_and_safe_mode(tmp_path, monkeypatch):
    repo, lane = _checkout(tmp_path, "repo"), _checkout(tmp_path, "lane with spaces")
    monkeypatch.chdir(repo)
    _script(repo, "true")
    _script(lane, "touch wrong-script")
    task = {"command": "./prep.sh", "phase": "worktree"}
    cfg = {"hooks": {"project_setup": [task]}}
    shell_hooks._record_approval("project_setup", "./prep.sh")
    report = project_setup.bootstrap_lane(cfg, lane=str(lane), repo_root=str(repo))
    assert report and report["status"] == "needs_consent" and not (lane / "wrong-script").exists()
    tasks = project_setup.configured_tasks(cfg)
    assert project_setup.run_setup(tasks, root=str(lane), phase="worktree", accept=True, interactive=False)["status"] == "ready"
    assert project_setup.plan(tasks, root=str(repo), phase="worktree")["tasks"][0]["consent"] == "changed"
    (lane / "wrong-script").unlink()
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    assert project_setup.bootstrap_lane(cfg, lane=str(lane), repo_root=str(repo)) is None
    assert not (lane / "wrong-script").exists()


@pytest.mark.platforms("posix")
def test_cancel_reports_only_the_interrupted_task(tmp_path, monkeypatch):
    original = project_setup.run_task

    def interrupt_second(task, **kwargs):
        if task.command == "second":
            raise KeyboardInterrupt
        return original(task, **kwargs)

    monkeypatch.setattr(project_setup, "run_task", interrupt_second)
    tasks = [project_setup.SetupTask(command=cmd, phase="worktree") for cmd in ("true", "second", "third")]
    report = project_setup.run_setup(tasks, root=str(tmp_path), phase="worktree", accept=True, interactive=False)
    assert report["status"] == "cancelled"
    assert [row["status"] for row in report["tasks"]] == ["ok", "cancelled", "skipped"]


def test_explicit_invalid_bindings_never_become_global():
    entries = [{"command": "true", "project": bad} for bad in ([], False, None, " ")]
    assert not project_setup.configured_tasks({"hooks": {"project_setup": entries}})


def test_selection_by_phase_and_project_and_plan_runs_nothing(tmp_path):
    root, other = _checkout(tmp_path, "proj"), _checkout(tmp_path, "other")
    marker = tmp_path / "ran"
    cfg = {"hooks": {"project_setup": [
        {"command": f"touch {marker}", "project": str(root)},
        {"command": f"touch {marker}", "project": str(other)},
        {"command": f"touch {marker}", "phase": "maintenance"},
        {"command": "true"},
    ]}}
    tasks = project_setup.configured_tasks(cfg)
    assert project_setup.project_root(str(root / "src")) == str(root.resolve())
    chosen = project_setup.select_tasks(tasks, phase="init", root=project_setup.project_root(str(root / "src")))
    assert [t.command for t in chosen] == [f"touch {marker}", "true"]
    assert chosen[0].project == str(root.resolve())

    report = project_setup.plan(chosen, root=str(root), phase="init")
    assert report["status"] == "plan" and [r["consent"] for r in report["tasks"]] == ["needs_consent"] * 2
    assert not marker.exists() and not shell_hooks.allowlist_path().exists()
    # The section is not an event: the turn-time registrar neither wires nor flags it as malformed.
    assert shell_hooks._parse_hooks(cfg["hooks"]) == ([], True)

@pytest.mark.platforms("posix")
def test_new_lane_bootstrap_is_opt_in_failure_keeps_lane_and_edit_needs_consent(tmp_path):
    import json
    import subprocess

    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q",
                    "--allow-empty", "-m", "init"], check=True)
    lanes = {}
    for name in ("good", "bad", "edited"):
        lanes[name] = repo / ".worktrees" / name
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", name, str(lanes[name])], check=True)
    script = _script(tmp_path, 'case "$PWD" in *bad) exit 4;; esac\ntouch deps-installed')
    task = {"command": str(script), "phase": "worktree", "project": str(repo)}
    boot = lambda cfg, lane: project_setup.bootstrap_lane(cfg, lane=str(lanes[lane]), repo_root=str(repo))

    # Opt-in: no worktree-phase task configured -> nothing runs, nothing reported.
    assert boot({"hooks": {"project_setup": [{**task, "phase": "init"}]}}, "good") is None
    cfg = {"hooks": {"project_setup": [task]}}
    assert boot(cfg, "good")["status"] == "needs_consent"  # a configured script is never auto-trusted
    assert not (lanes["good"] / "deps-installed").exists()

    shell_hooks._prompt_and_record("project_setup", str(script), accept_hooks=True)
    assert boot(cfg, "good")["status"] == "ready" and (lanes["good"] / "deps-installed").exists()
    tasks = project_setup.configured_tasks(cfg)
    assert project_setup.select_tasks(tasks, phase="worktree", root=str(lanes["bad"])) == tasks
    unrelated = repo / ".worktrees" / "unregistered"
    unrelated.mkdir()
    (unrelated / ".git").write_text((lanes["bad"] / ".git").read_text())
    assert not project_setup.select_tasks(tasks, phase="worktree", root=str(unrelated))
    nested = lanes["good"] / ".worktrees" / "nested"
    subprocess.run(["git", "-C", str(lanes["good"]), "worktree", "add", "-q", "--detach", str(nested)], check=True)
    bound = project_setup.SetupTask(command=str(script), phase="worktree", project=str(lanes["good"]))
    assert project_setup.select_tasks([bound], phase="worktree", root=str(nested)) == [bound]
    bad = boot(cfg, "bad")
    assert bad["status"] == "failed" and bad["tasks"][0]["returncode"] == 4
    assert lanes["bad"].is_dir() and not (lanes["bad"] / "deps-installed").exists()  # usable, visibly unready

    script.write_text(script.read_text() + "echo edited\n")
    edited = boot(cfg, "edited")
    assert edited["tasks"][0]["status"] == "changed" and not (lanes["edited"] / "deps-installed").exists()

    from hermes_constants import get_hermes_home
    log = [json.loads(line) for line in (get_hermes_home() / "logs" / "lane_setup.jsonl").read_text().splitlines()]
    assert [(row["status"], row["tasks"][0]["returncode"]) for row in log] == [
        ("needs_consent", None), ("ready", 0), ("failed", 4), ("needs_consent", None)]


@pytest.mark.platforms("posix")
def test_unverifiable_interpreter_script_is_blocked_even_with_opt_in(tmp_path):
    root = _checkout(tmp_path, "proj")
    tasks = project_setup.configured_tasks({"hooks": {"project_setup": [{"command": "sh build"}]}})
    assert project_setup.consent_state(tasks[0], root=str(root)) == "unverifiable"
    report = project_setup.run_setup(tasks, root=str(root), phase="init", accept=True, interactive=False)
    assert report["status"] == "failed" and report["tasks"][0]["status"] == "error"
    assert "cannot verify" in report["tasks"][0]["error"]
    assert shell_hooks.allowlist_entry_for("project_setup", "sh build") is None
