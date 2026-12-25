"""project-keeper helper: scaffolding, idempotent registration, sweep, index.

The ``hermes`` CLI is a boundary double that writes the two native tables the
helper reads, so the read path runs against a real SQLite file.
"""
import importlib.util
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (Path(__file__).resolve().parents[2]
          / "optional-skills/productivity/project-keeper/scripts/project_keeper.py")


@pytest.fixture
def pk(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("project_keeper", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    db = home / "projects.db"
    con = sqlite3.connect(db)
    con.executescript(
        "create table projects (id text primary key, slug text unique, name text, archived integer default 0);"
        "create table project_folders (project_id text, path text);")
    con.close()
    calls = []

    def fake_hermes(*args):
        calls.append(args)
        con = sqlite3.connect(db)
        if args[:2] == ("project", "create"):
            slug = args[args.index("--slug") + 1]
            con.execute("insert into projects (id, slug, name) values (?, ?, ?)", (slug, slug, args[2]))
            con.execute("insert into project_folders values (?, ?)", (slug, args[3]))
        elif args[:2] == ("project", "archive"):
            con.execute("update projects set archived = 1 where slug = ?", (args[2],))
        con.commit()
        con.close()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod, "hermes", fake_hermes)
    mod.calls = calls
    return mod


def _creates(pk):
    return [c for c in pk.calls if c[:2] == ("project", "create")]


def test_slugify():
    spec = importlib.util.spec_from_file_location("project_keeper_plain", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.slugify("Rocket Quiz!") == "rocket-quiz"
    assert mod.slugify("***") == "project"


def test_new_scaffolds_registers_and_is_idempotent(pk, capsys):
    pk.main(["new", "Rocket Quiz", "--goal", "A space quiz"])
    folder = pk.default_root() / "rocket-quiz"
    card = (folder / "PROJECT.md").read_text()
    assert "name: Rocket Quiz" in card and 'goal: "A space quiz"' in card
    assert pk.registered() == {str(folder.resolve()): "rocket-quiz"}
    assert "rocket-quiz/" in (pk.default_root() / "PROJECTS.md").read_text()

    pk.main(["new", "Rocket Quiz"])
    assert len(_creates(pk)) == 1
    assert "exists: Rocket Quiz" in capsys.readouterr().out


def test_slug_collision_gets_a_suffix(pk, tmp_path):
    pk.main(["new", "Notes"])
    other = tmp_path / "elsewhere" / "notes"
    other.mkdir(parents=True)
    pk.main(["adopt", str(other), "--name", "Notes"])
    assert sorted(pk.registered().values()) == ["notes", "notes-2"]


def test_sweep_registers_unfiled_and_skips_empty(pk, capsys):
    root = pk.default_root()
    (root / "loose-thing").mkdir(parents=True)
    (root / "loose-thing" / "a.txt").write_text("x")
    (root / "empty").mkdir()
    (root / ".hidden").mkdir()
    pk.main(["sweep"])
    assert "1 new: Loose Thing (loose-thing)" in capsys.readouterr().out
    assert (root / "loose-thing" / "PROJECT.md").exists()
    pk.main(["sweep"])
    assert len(_creates(pk)) == 1


def test_sweep_never_overwrites_a_card(pk):
    folder = pk.default_root() / "kept"
    folder.mkdir(parents=True)
    (folder / "main.py").write_text("pass")
    (folder / "PROJECT.md").write_text("---\nname: My Own Title\n---\nmine\n")
    pk.main(["sweep"])
    assert (folder / "PROJECT.md").read_text().endswith("mine\n")
    assert _creates(pk)[0][2] == "My Own Title"


def test_sandbox_sweep_uses_the_container_workspace(pk):
    ws = pk.hermes_home() / "sandboxes" / "docker" / "profile_x-1" / "workspace"
    (ws / "number-guess").mkdir(parents=True)
    (ws / "number-guess" / "game.py").write_text("pass")
    (pk.hermes_home() / "sandboxes" / "docker" / "prompt-probe" / "workspace").mkdir(parents=True)
    pk.main(["sweep", "--sandbox"])
    assert pk.registered() == {str((ws / "number-guess").resolve()): "number-guess"}


def test_log_and_status(pk):
    pk.main(["new", "Alpha"])
    pk.main(["log", "alpha", "did a thing"])
    pk.main(["status", "alpha", "done"])
    card = (pk.default_root() / "alpha" / "PROJECT.md").read_text()
    assert "did a thing" in card and "status: done" in card
    assert ("project", "archive", "alpha") in pk.calls
    assert "| done | Alpha |" in (pk.default_root() / "PROJECTS.md").read_text()


def test_unknown_slug_fails_loud(pk):
    with pytest.raises(SystemExit, match="no project 'nope'"):
        pk.main(["log", "nope", "x"])


def test_missing_cli_fails_loud(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("project_keeper_nocli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delenv("HERMES_BIN", raising=False)
    monkeypatch.setattr(mod.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit, match="hermes CLI not found"):
        mod.hermes("project", "list")
