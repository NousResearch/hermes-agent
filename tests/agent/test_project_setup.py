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
