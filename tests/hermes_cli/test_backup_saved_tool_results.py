"""A conversation in state.db points at its saved tool results by path, so a restore has to bring the files too."""

import os
import sqlite3
from argparse import Namespace
from pathlib import Path

import pytest


@pytest.mark.parametrize("collision", [False, True])
def test_saved_tool_results_survive_backup_and_import(tmp_path, monkeypatch, collision):
    from hermes_cli import backup

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(backup, "_revive_gateway_after_import", lambda *a, **k: None)
    home, out = tmp_path / ".hermes", tmp_path / "out.zip"
    kept = ["cache/spillover/call_1.txt", "cache/pruned/s1_terminal.json", "profiles/sage/cache/pruned/s2_terminal.txt"]
    for rel in [*kept, "cache/model_catalog.json", "config.yaml", "profiles/sage/config.yaml"]:
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("{}" if rel.endswith(("yaml", "catalog.json")) else f"full output {rel}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    backup.run_backup(Namespace(output=str(out)))

    restored = tmp_path / "restored"
    restored.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(restored))
    backup.run_import(Namespace(zipfile=str(out), force=True))
    assert {rel: (restored / rel).read_text() if (restored / rel).is_file() else None for rel in kept} == {
        rel: f"full output {rel}\n" for rel in kept}
    assert not (restored / "cache/model_catalog.json").exists()

    # A transfer from a fresh installation leaves existing databases and their result files in place.
    clean = tmp_path / "clean"
    fresh = tmp_path / "fresh.zip"
    for root in (clean, clean / "profiles/sage"):
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.yaml").write_text("{}")
    if collision:
        for rel in kept:
            (clean / rel).parent.mkdir(parents=True, exist_ok=True)
            (clean / rel).write_text("different result, same name")
    for root in (restored, restored / "profiles/sage"):
        with sqlite3.connect(root / "state.db") as db:
            db.execute("CREATE TABLE IF NOT EXISTS retained_chat (message TEXT)")
    monkeypatch.setenv("HERMES_HOME", str(clean))
    backup.run_backup(Namespace(output=str(fresh)))
    monkeypatch.setenv("HERMES_HOME", str(restored))
    backup.run_import(Namespace(zipfile=str(fresh), force=True, keep_host=True))
    for rel in kept:
        assert (restored / rel).read_text() == f"full output {rel}\n"


def test_restoring_many_results_does_not_flush_each_one(tmp_path, monkeypatch):
    """A busy home holds over 100,000 results; a disk flush for each made its restore take most of an hour."""
    from hermes_cli import backup

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(backup, "_revive_gateway_after_import", lambda *a, **k: None)
    home, out = tmp_path / ".hermes", tmp_path / "out.zip"
    (home / "cache/pruned").mkdir(parents=True)
    (home / "config.yaml").write_text("{}")
    for i in range(60):
        (home / f"cache/pruned/s{i}_terminal.txt").write_text(f"full output {i}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    backup.run_backup(Namespace(output=str(out)))

    flushed, real = [], os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (flushed.append(fd), real(fd))[1])
    restored = tmp_path / "restored"
    restored.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(restored))
    backup.run_import(Namespace(zipfile=str(out), force=True))
    assert len(list((restored / "cache/pruned").iterdir())) == 60
    assert 0 < len(flushed) < 60
