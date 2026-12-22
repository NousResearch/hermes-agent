"""One unreadable file must not cost the whole checkpoint.

``git add -A`` bails out with ``error: open("<path>"): Permission denied`` /
``fatal: adding files failed`` when any staged candidate cannot be read, and every caller
(``_take``, ``diff``, safe restore) treated that as "the snapshot failed". In production
the unreadable file is normal background noise — a root-owned script in ``/tmp``, a
systemd-private runtime dir, another daemon's spool — so the store silently stopped
recording checkpoints for the whole directory.

The staging preflight now excludes both refusal classes (over the size cap, unreadable)
by pathspec, so the snapshot keeps everything else. These tests simulate the read refusal
rather than chmod-ing a file: CI runs as root, and root reads everything.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import agent.checkpoints.manager as checkpoints
from agent.checkpoints.manager import CheckpointManager, _project_hash, _ref_name, _store_path
from hermes_constants import get_hermes_home


def _snapshot_paths(workdir: Path) -> list[str]:
    store = _store_path(get_hermes_home() / "checkpoints")
    ref = _ref_name(_project_hash(str(workdir)))
    out = subprocess.run(
        ["git", f"--git-dir={store}", "ls-tree", "-r", "--name-only", ref],
        capture_output=True, text=True, check=True,
    ).stdout
    return sorted(p for p in out.split() if p)


@pytest.fixture()
def project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "readable.txt").write_text("keep me", encoding="utf-8")
    return project


def _refusing_git(unreadable_name: str, calls: list[list[str]]):
    """A ``_run_git`` that refuses ``add`` unless *unreadable_name* is excluded.

    Mirrors git's own behaviour: an unreadable candidate aborts the whole add with
    ``fatal: adding files failed`` regardless of how many other paths were staged.
    """
    real = checkpoints._run_git

    def fake(args, *rest, **kwargs):
        if args and args[0] == "add":
            calls.append(list(args))
            pathspec_file = next(
                (a.split("=", 1)[1] for a in args if a.startswith("--pathspec-from-file=")),
                None,
            )
            excluded = ""
            if pathspec_file:
                excluded = Path(pathspec_file).read_bytes().decode("utf-8", "replace")
            if f":(exclude,top,literal){unreadable_name}" not in excluded:
                return (
                    False,
                    "",
                    f'error: open("{unreadable_name}"): Permission denied\n'
                    f"error: unable to index file '{unreadable_name}'\n"
                    "fatal: adding files failed",
                )
        return real(args, *rest, **kwargs)

    return fake


def test_snapshot_keeps_the_readable_tree_when_a_candidate_is_unreadable(
    project, monkeypatch,
):
    unreadable = project / "locked.sh"
    unreadable.write_text("secret", encoding="utf-8")
    monkeypatch.setattr(
        checkpoints, "_readable_bit",
        lambda path: Path(path).name != "locked.sh",
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(checkpoints, "_run_git", _refusing_git("locked.sh", calls))

    manager = CheckpointManager(enabled=True)
    assert manager.ensure_checkpoint(str(project), "repro") is True
    assert _snapshot_paths(project) == ["readable.txt"]
    assert len(calls) == 1, "the preflight should have excluded it on the first try"


def test_staging_retries_with_an_open_probe_when_the_mode_bits_look_readable(
    project, monkeypatch,
):
    """ACLs and root-squashed mounts defeat ``os.access``; the second pass must catch it."""
    (project / "locked.sh").write_text("secret", encoding="utf-8")
    monkeypatch.setattr(checkpoints, "_readable_bit", lambda path: True)
    monkeypatch.setattr(
        checkpoints, "_opens_for_read",
        lambda path: Path(path).name != "locked.sh",
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(checkpoints, "_run_git", _refusing_git("locked.sh", calls))

    manager = CheckpointManager(enabled=True)
    assert manager.ensure_checkpoint(str(project), "repro") is True
    assert _snapshot_paths(project) == ["readable.txt"]
    assert len(calls) == 2, "one refusing add, then one retry with the open-probe excludes"


def test_diff_still_works_for_a_directory_holding_an_unreadable_file(
    project, monkeypatch,
):
    manager = CheckpointManager(enabled=True)
    assert manager.ensure_checkpoint(str(project), "baseline")
    baseline = manager.list_checkpoints(str(project))[0]["hash"]

    (project / "readable.txt").write_text("edited", encoding="utf-8")
    (project / "locked.sh").write_text("secret", encoding="utf-8")
    monkeypatch.setattr(
        checkpoints, "_readable_bit",
        lambda path: Path(path).name != "locked.sh",
    )
    monkeypatch.setattr(checkpoints, "_run_git", _refusing_git("locked.sh", []))

    result = manager.diff(str(project), baseline)
    assert result["success"] is True
    assert "readable.txt" in result["diff"]
