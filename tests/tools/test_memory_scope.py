"""P3: project-scoped memory.

Scope resolution ('profile' default, 'project:<slug>' when memory.scope=project and
the session workspace owns a desktop Project), the dir mapping, the pin lifecycle,
store+ledger roundtrip inside a project scope, the curator's --scope isolation, and
the CLI inspector --scope.
"""

import argparse
import json
from pathlib import Path

import pytest

import tools.memory_tool as mt
from tools.memory_tool import (
    get_memory_dir,
    memory_dir_for_scope,
    pin_memory_scope,
    resolve_memory_scope,
    undo_memory_scope,
    valid_memory_scope,
)
from tools import memory_ledger
from tools.memory_tool_store import MemoryStore


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolate get_hermes_home so scope paths land under tmp_path."""
    monkeypatch.setattr(mt, "get_hermes_home", lambda: tmp_path)
    return tmp_path


# ---------- scope validation and dir mapping ----------

def test_dir_for_profile_scope(home):
    assert memory_dir_for_scope("profile") == home / "memories"
    assert memory_dir_for_scope(None) == home / "memories"
    assert memory_dir_for_scope("") == home / "memories"


def test_dir_for_project_scope(home):
    assert memory_dir_for_scope("project:neurodiag") == home / "projects" / "neurodiag" / "memories"


def test_invalid_scopes_rejected(home):
    for bad in ("project:../evil", "project:", "project:Bad Slug", "other", "project:a/b",
                "project:.", "project:.."):
        assert not valid_memory_scope(bad)
        with pytest.raises(ValueError):
            memory_dir_for_scope(bad)
    assert valid_memory_scope("profile")
    assert valid_memory_scope("project:ok-slug_1")


def test_get_memory_dir_default_is_profile(home):
    assert get_memory_dir() == home / "memories"


# ---------- pin lifecycle ----------

def test_pinned_scope_changes_dir(home):
    handle = pin_memory_scope("project:neurodiag")
    try:
        assert mt.get_memory_scope() == "project:neurodiag"
        assert get_memory_dir() == home / "projects" / "neurodiag" / "memories"
    finally:
        undo_memory_scope(handle)
    assert mt.get_memory_scope() == "profile"
    assert get_memory_dir() == home / "memories"


def test_pin_validates_scope(home):
    handle = pin_memory_scope("project:../evil")
    try:
        assert mt.get_memory_scope() == "profile"  # invalid pin coerced to profile
    finally:
        undo_memory_scope(handle)


def test_bad_pinned_scope_falls_back_to_profile(home):
    prev = mt._memory_scope.get()
    mt._memory_scope.set("project:../evil")  # raw set, bypassing validation
    try:
        assert get_memory_dir() == home / "memories"  # coerced to profile, no traversal
    finally:
        mt._memory_scope.set(prev)


# ---------- resolve_memory_scope ----------

def _pin_project_resolution(monkeypatch, slug="neurodiag", cwd="/repo/x"):
    import hermes_cli.config as hcfg
    import hermes_cli.projects_db as pdb
    import tools.terminal_tool as tt

    monkeypatch.setattr(hcfg, "load_config_readonly", lambda: {"memory": {"scope": "project"}})
    monkeypatch.setattr(tt, "resolve_task_overrides",
                        lambda task_id: {"cwd": cwd, "cwd_source": "session"})

    class _Proj:
        def __init__(self, s):
            self.slug = s

    class _Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(pdb, "connect_closing", lambda *a, **k: _Ctx())
    monkeypatch.setattr(pdb, "project_for_path",
                        lambda conn, path: _Proj(slug) if path == cwd else None)


def test_resolve_scope_project_when_configured(home, monkeypatch):
    _pin_project_resolution(monkeypatch, slug="neurodiag")
    assert resolve_memory_scope("task-1") == "project:neurodiag"


def test_resolve_scope_defaults_to_profile(home, monkeypatch):
    import hermes_cli.config as hcfg
    monkeypatch.setattr(hcfg, "load_config_readonly", lambda: {"memory": {"scope": "profile"}})
    assert resolve_memory_scope("task-1") == "profile"
    monkeypatch.setattr(hcfg, "load_config_readonly", dict)
    assert resolve_memory_scope("task-1") == "profile"
    monkeypatch.setattr(hcfg, "load_config_readonly",
                        lambda: (_ for _ in ()).throw(RuntimeError("no config")))
    assert resolve_memory_scope("task-1") == "profile"
    # project mode but no task id -> profile
    monkeypatch.setattr(hcfg, "load_config_readonly", lambda: {"memory": {"scope": "project"}})
    assert resolve_memory_scope(None) == "profile"


def test_resolve_scope_no_project_for_cwd(home, monkeypatch):
    _pin_project_resolution(monkeypatch)
    import hermes_cli.projects_db as pdb

    class _Proj:
        slug = None

    class _Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(pdb, "connect_closing", lambda *a, **k: _Ctx())
    monkeypatch.setattr(pdb, "project_for_path", lambda conn, path: _Proj())
    assert resolve_memory_scope("task-1") == "profile"


def test_resolve_scope_failure_falls_back(home, monkeypatch):
    import hermes_cli.config as hcfg
    import tools.terminal_tool as tt
    monkeypatch.setattr(hcfg, "load_config_readonly", lambda: {"memory": {"scope": "project"}})

    def boom(task_id):
        raise RuntimeError("no overrides table")

    monkeypatch.setattr(tt, "resolve_task_overrides", boom)
    assert resolve_memory_scope("task-1") == "profile"


def test_with_task_scope_pins_only_during_call(home, monkeypatch):
    _pin_project_resolution(monkeypatch, slug="wproj", cwd="/w")
    inside = mt._with_task_scope("t1", lambda: get_memory_dir())
    assert inside == home / "projects" / "wproj" / "memories"
    assert get_memory_dir() == home / "memories"  # pin undone after the call


# ---------- store + ledger inside a project scope ----------

def test_store_and_ledger_roundtrip_in_project_scope(home, monkeypatch):
    monkeypatch.setattr(memory_ledger, "_cfg", lambda key, default: default)
    handle = pin_memory_scope("project:demo")
    try:
        store = MemoryStore(memory_char_limit=5000, user_char_limit=5000)
        store.load_from_disk()
        result = store.add("memory", "entrada de prueba del scope de proyecto")
        assert result["success"]
        pdir = home / "projects" / "demo" / "memories"
        assert (pdir / "MEMORY.md").exists()
        assert memory_ledger.ledger_path().parent == pdir
        rows = memory_ledger.read_entries(limit=10)
        assert rows and rows[-1]["action"] == "add" and rows[-1]["target"] == "memory"
        # profile store untouched
        assert not (home / "memories" / "MEMORY.md").exists()
        assert not (home / "memories" / ".memory_ledger.jsonl").exists()
    finally:
        undo_memory_scope(handle)


# ---------- curator --scope isolation ----------

def test_curator_scope_dir_and_list_scopes(tmp_path):
    from scripts import memory_curator as mc
    assert mc.scope_dir(tmp_path, "profile") == tmp_path / "memories"
    assert mc.scope_dir(tmp_path, "project:a-b_1") == tmp_path / "projects" / "a-b_1" / "memories"
    with pytest.raises(ValueError):
        mc.scope_dir(tmp_path, "project:../x")
    (tmp_path / "projects" / "demo" / "memories").mkdir(parents=True)
    (tmp_path / "projects" / "bad!name").mkdir(parents=True)  # not a valid scope dir
    (tmp_path / "projects" / "empty").mkdir(parents=True)     # no memories dir yet
    assert mc.list_scopes(tmp_path) == ["profile", "project:demo"]


def _policy():
    from scripts import memory_curator as mc
    return mc.Policy(max_entry_chars=0, min_entry_chars=0, protected_patterns=(),
                     memory_char_limit=5000, user_char_limit=5000)


def test_curator_apply_only_touches_target_scope(tmp_path):
    from scripts import memory_curator as mc
    prof = tmp_path / "memories"
    prof.mkdir(parents=True)
    profile_entry = "entrada del store de perfil que el curador no debe tocar"
    (prof / "MEMORY.md").write_text(profile_entry, encoding="utf-8")

    pdir = tmp_path / "projects" / "demo" / "memories"
    pdir.mkdir(parents=True)
    victim = "entrada obsoleta del proyecto demo que si se puede podar"
    keep = "entrada vigente del proyecto demo que debe quedar"
    (pdir / "MEMORY.md").write_text("\n§\n".join([victim, keep]), encoding="utf-8")

    plan = {"target": "memory",
            "operations": [{"action": "remove", "old_text": victim}]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    written, message = mc.apply_plan(plan_path, tmp_path, _policy(), yes=True, scope="project:demo")
    assert written, message
    assert "scope project:demo" in message
    assert (pdir / "MEMORY.md").read_text(encoding="utf-8").strip() == keep
    assert (prof / "MEMORY.md").read_text(encoding="utf-8") == profile_entry  # untouched
    # snapshot landed inside the project scope, not the profile scope
    snaps = list((pdir / ".snapshots").glob("MEMORY.md-*.md"))
    assert len(snaps) == 1
    assert not (prof / ".snapshots").exists()


def test_curator_report_scoped_and_list_scopes(tmp_path, monkeypatch, capsys):
    from scripts import memory_curator as mc
    (tmp_path / "projects" / "demo" / "memories").mkdir(parents=True)
    (tmp_path / "projects" / "demo" / "memories" / "MEMORY.md").write_text(
        "entrada visible solo en el scope del proyecto", encoding="utf-8")
    monkeypatch.setattr(mc, "_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(mc, "policy_from_config", _policy)

    assert mc.main(["report", "--list-scopes"]) == 0
    out = capsys.readouterr().out
    assert "profile" in out and "project:demo" in out

    assert mc.main(["report", "--scope", "project:demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["scope"] == "project:demo"
    assert payload[0]["path"].endswith(str(Path("projects") / "demo" / "memories" / "MEMORY.md"))
    assert payload[0]["entries"] == 1

    # default (no --scope) reports the profile scope, which is empty here
    assert mc.main(["report", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert all(p["scope"] == "profile" for p in payload)

    # traversal attempt refused with exit code 2
    assert mc.main(["report", "--scope", "project:../evil"]) == 2
    assert mc.main(["apply", "--plan", "x.json", "--scope", "project:.."]) == 2


def test_curator_apply_rejects_bad_scope(tmp_path):
    from scripts import memory_curator as mc
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"target": "memory", "operations": []}), encoding="utf-8")
    written, message = mc.apply_plan(plan_path, tmp_path, _policy(), yes=True, scope="project:../x")
    assert not written and "invalid scope" in message


# ---------- CLI inspector --scope ----------

def test_ledger_parser_accepts_scope():
    from hermes_cli.subcommands.memory import build_memory_parser
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    build_memory_parser(sub, cmd_memory=lambda a: None)
    args = parser.parse_args(["memory", "ledger", "--scope", "project:demo"])
    assert args.scope == "project:demo"
    args = parser.parse_args(["memory", "ledger"])
    assert args.scope is None


def test_cli_ledger_scope_reads_project_ledger(tmp_path, monkeypatch, capsys):
    import hermes_cli.main_agent_cmds as mac
    monkeypatch.setattr(mt, "get_hermes_home", lambda: tmp_path)
    pdir = tmp_path / "projects" / "demo" / "memories"
    pdir.mkdir(parents=True)
    row = {"id": "r1", "ts": "2026-11-15T00:00:00", "actor": "agent", "target": "memory",
           "action": "add", "ops": 1,
           "before": {"count": 0, "chars": 0, "entries_sha256": "a"},
           "after": {"count": 1, "chars": 5, "entries_sha256": "b"}, "changed": []}
    (pdir / ".memory_ledger.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    class Args:
        target = None
        action = None
        actor = None
        limit = 20
        verbose = False
        scope = "project:demo"

    mac._cmd_memory_ledger(Args())
    out = capsys.readouterr().out
    assert "scope: project:demo" in out and "memory/add" in out and "1 row(s)" in out

    class BadArgs(Args):
        scope = "project:../evil"

    mac._cmd_memory_ledger(BadArgs())
    assert "error: invalid memory scope" in capsys.readouterr().out
