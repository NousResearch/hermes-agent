"""``hermes hooks setup --phase worktree``: the retry a failed lane setup prints.

Real git worktrees and real task subprocesses; the allowlist lives in the test's isolated HERMES_HOME.
"""

from __future__ import annotations

import io
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import project_setup, shell_hooks
from hermes_cli import hooks as hooks_cli


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _repo_with_lanes(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q",
                    "--allow-empty", "-m", "init"], check=True)
    for name in ("live", "gone"):
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", name,
                        str(repo / ".worktrees" / name)], check=True)
    subprocess.run(["git", "-C", str(repo), "worktree", "remove", str(repo / ".worktrees" / "gone")], check=True)
    fake = repo / ".worktrees" / "fake"
    fake.mkdir()
    (fake / ".git").write_text((repo / ".worktrees" / "live" / ".git").read_text())
    (repo / ".worktrees" / "live" / "sub").mkdir()
    return repo


def _setup(monkeypatch, tmp_path: Path, repo: Path, script: Path, project: Path) -> tuple[int, str]:
    from hermes_cli import config as config_mod
    cfg = {"hooks": {"project_setup": [{"command": str(script), "phase": "worktree", "project": str(repo)}]}}
    monkeypatch.setattr(config_mod, "load_config", lambda: cfg)
    args = SimpleNamespace(hooks_action="setup", phase="worktree", project=str(project), plan=False,
                           json=False, accept_hooks=True)
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out), pytest.raises(SystemExit) as exc:
        hooks_cli.hooks_command(args)
    return exc.value.code, out.getvalue()


@pytest.mark.platforms("posix")
def test_lane_retry_runs_only_in_an_existing_registered_lane(tmp_path, monkeypatch):
    repo = _repo_with_lanes(tmp_path)
    log = tmp_path / "ran.log"
    script = tmp_path / "prep.sh"
    script.write_text(f'#!/bin/sh\npwd >> "{log}"\n')
    script.chmod(0o755)

    # A deleted lane, a copied .git pointer and a subdirectory never resolve to a checkout that runs.
    for name in ("gone", "fake", "live/sub"):
        code, out = _setup(monkeypatch, tmp_path, repo, script, repo / ".worktrees" / name)
        assert code == 1 and "Nothing was run" in out, (name, out)
    assert not log.exists()

    # The registered lane itself runs the repo-bound task, in the lane.
    lane = repo / ".worktrees" / "live"
    code, out = _setup(monkeypatch, tmp_path, repo, script, lane)
    assert code == 0 and "Project ready." in out
    assert log.read_text().split() == [str(lane.resolve())]

    assert project_setup.registered_lane_root(str(lane), str(repo)) == str(lane.resolve())
    other = tmp_path / "other"
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    with pytest.raises(ValueError):
        project_setup.registered_lane_root(str(lane), str(other))


@pytest.mark.platforms("posix")
def test_cancelled_retry_exits_130_and_hint_names_the_profile(tmp_path, monkeypatch, capsys):
    repo = _repo_with_lanes(tmp_path)
    lane = repo / ".worktrees" / "live"

    def interrupt(task, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(project_setup, "run_task", interrupt)
    code, out = _setup(monkeypatch, tmp_path, repo, Path("/bin/true"), lane)
    assert code == 130 and "Setup cancelled: project is NOT ready." in out

    # A lane created under a named profile prints a retry that reads that profile's config.
    root = tmp_path / "hermes-root"
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "config.yaml").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    monkeypatch.setattr(project_setup, "bootstrap_lane", lambda cfg, **kw: {
        "status": "failed", "tasks": [{"command": "prep", "status": "failed", "returncode": 7}]})
    from hermes_cli.worktree_ops import _bootstrap_lane
    assert _bootstrap_lane({"path": str(lane), "repo_root": str(repo)}) == "failed"
    assert f"Retry: hermes -p work hooks setup --phase worktree --project {lane}" in capsys.readouterr().out


def test_retry_distinguishes_named_custom_from_an_unrelated_home(tmp_path, monkeypatch):
    from hermes_cli.worktree_ops import _profile_flag
    root = tmp_path / ".hermes"
    named = root / "profiles" / "custom"
    named.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(named))
    assert _profile_flag() == " -p custom"
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "not-a-profile" / "extra"))
    assert _profile_flag() != " -p custom"


def test_default_profile_retry_pins_default_over_a_sticky_profile(tmp_path, monkeypatch, capsys):
    """A lane made under ``-p default`` while ``hermes profile use work`` is sticky: a bare
    ``hermes hooks setup`` would read work's config, so the retry must name default."""
    root = tmp_path / "hermes-root"
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "active_profile").write_text("work\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(project_setup, "bootstrap_lane", lambda cfg, **kw: {
        "status": "failed", "tasks": [{"command": "prep", "status": "failed", "returncode": 7}]})
    from hermes_cli.worktree_ops import _bootstrap_lane
    lane = tmp_path / "lane"
    assert _bootstrap_lane({"path": str(lane), "repo_root": str(tmp_path)}) == "failed"
    assert f"Retry: hermes -p default hooks setup --phase worktree --project {lane}" in capsys.readouterr().out
