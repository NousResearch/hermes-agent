"""`hermes profile delete` previews what it removes, per category, before anything goes.

``--dry-run`` prints that preview and changes nothing; the real delete prints the same preview
before its confirmation prompt. Sizes that cannot be measured read ``size unknown``.
"""

import json
import os
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import profiles
from hermes_cli.profiles import create_profile, delete_profile


@pytest.fixture
def seeded(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    for stub in ("_cleanup_gateway_service", "_maybe_unregister_gateway_service", "_stop_profile_backends"):
        monkeypatch.setattr(profiles, stub, lambda *a, **k: None)
    monkeypatch.setattr(profiles, "_purge_identity", lambda canon: True)  # the synthetic state.db has no routing schema
    home = create_profile("scratchbot", no_alias=True)
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO sessions VALUES (?)", [("a",), ("b",), ("c",)])
    (home / "memories").mkdir(exist_ok=True)
    (home / "memories" / "MEMORY.md").write_text("fact\n")
    (home / ".env").write_text("SYNTHETIC_KEY=x\n")
    (home / "cron").mkdir(exist_ok=True)
    (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{"id": "j1"}, {"id": "j2"}]}))
    (home / "logs").mkdir(exist_ok=True)
    (home / "logs" / "agent.log").write_text("x" * 2048)
    shared = tmp_path / "shared-skills" / "team-skill"
    shared.mkdir(parents=True)
    (shared / "SKILL.md").write_text("---\nname: team-skill\n---\n")
    (home / "skills").mkdir(exist_ok=True)
    os.symlink(shared, home / "skills" / "team-skill")
    return home, shared


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.is_symlink(), p.lstat().st_size) for p in sorted(root.rglob("*"))}


@pytest.mark.platforms("posix")
def test_dry_run_lists_every_category_and_deletes_nothing(seeded, capsys, monkeypatch):
    home, shared = seeded
    unreadable = home / "workspace" / "locked"
    unreadable.mkdir(parents=True)
    real_iterdir = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: (_ for _ in ()).throw(PermissionError("denied"))
                        if self == unreadable else real_iterdir(self))
    before = _snapshot(home.parent.parent)

    delete_profile("scratchbot", dry_run=True)

    assert _snapshot(home.parent.parent) == before
    out = capsys.readouterr().out
    rows = {line.split()[0]: line for line in out.splitlines() if line.startswith("  ") and line.split()}
    assert "3 sessions" in rows["sessions"] and "state.db" in rows["sessions"]
    assert "memories/" in rows["memory"]
    assert ".env" in rows["credentials"] and str(home) not in rows["credentials"]
    assert "2 jobs" in rows["cron"]
    assert "agent.log" not in rows["logs"] and "logs/" in rows["logs"] and "2.0 KB" in rows["logs"]
    assert "size unknown" in rows["other"]
    assert "the link is removed, its target is not" in out
    assert "Dry run: nothing was deleted." in out
    assert (shared / "SKILL.md").exists()


@pytest.mark.platforms("posix")
def test_real_delete_shows_the_same_preview_before_confirmation(seeded, capsys, monkeypatch):
    home, shared = seeded
    delete_profile("scratchbot", dry_run=True)
    preview = capsys.readouterr().out.split("\nDry run:")[0]
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "no")

    delete_profile("scratchbot")

    declined = capsys.readouterr().out
    assert preview in declined and declined.index(preview) < declined.index("Cancelled.")
    assert prompts == ["Type 'scratchbot' to confirm: "] and home.exists()

    monkeypatch.setattr("builtins.input", lambda prompt: "scratchbot")
    delete_profile("scratchbot")
    assert not home.exists() and (shared / "SKILL.md").exists()
