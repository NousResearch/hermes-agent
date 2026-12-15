"""Tests for the bundled ``kanban-guards`` plugin (``plugins/kanban-guards``).

The plugin is a ``pre_tool_call`` hook that refuses malformed Kanban tool calls before the tool runs.
These tests go through the real path where it matters:

  * the plugin is enabled through ``plugins.enabled`` and loaded by a real ``PluginManager``;
  * calls go through ``tools.calls.handle_function_call``, so the hook, the block directive and the
    tool result a model would see are all exercised together;
  * "nothing changed" is asserted on the board DB, not on a return string.

It also pins the opt-in contract: with the plugin off the tools still work, and nothing the plugin
checks is silently lost for a surface that has a DB-level check (CLI, dashboard).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = ROOT / "plugins" / "kanban-guards"


def _load_plugin_module():
    """Import the plugin's ``__init__`` the way the loader names it."""
    if "hermes_plugins" not in sys.modules:
        ns = types.ModuleType("hermes_plugins")
        ns.__path__ = []
        sys.modules["hermes_plugins"] = ns
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.kanban_guards", PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hermes_plugins.kanban_guards"
    mod.__path__ = [str(PLUGIN_DIR)]
    sys.modules["hermes_plugins.kanban_guards"] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_profile(home: Path, name: str) -> Path:
    """A live named profile: ``config.yaml`` is the identity marker."""
    d = home / "profiles" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text("{}\n", encoding="utf-8")
    return d


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated orchestrator-context home with an initialised board and one real profile."""
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.setenv("HERMES_PROFILE", "test-orchestrator")
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_ID", "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    _install_profile(h, "worker")
    return h


@pytest.fixture
def guarded(home, monkeypatch):
    """The real plugin, enabled and loaded; the process-wide manager is swapped for the test."""
    import hermes_yaml as yaml
    from hermes_cli import plugins as pmod

    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["kanban-guards"]}}), encoding="utf-8")
    mgr = pmod.PluginManager()
    mgr.discover_and_load()
    loaded = mgr._plugins["kanban-guards"]
    assert loaded.enabled, loaded.error
    monkeypatch.setattr(pmod, "_plugin_manager", mgr, raising=False)
    monkeypatch.setattr(pmod, "get_plugin_manager", lambda: mgr)
    monkeypatch.setattr(pmod, "_delivery_manager", lambda: mgr)
    return mgr


def _call(name: str, args: dict) -> dict:
    from tools.calls import handle_function_call

    out = handle_function_call(name, args)
    return out if isinstance(out, dict) else json.loads(out)


def _db():
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    return kb, kbc


def _snapshot():
    """Every board table a refused call must not have touched: tasks, events, runs and links."""
    _, kbc = _db()
    with kbc.connect() as conn:
        return {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2")]
                for t in ("tasks", "task_events", "task_runs", "task_links")}


def _blocked_card():
    kb, kbc = _db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="to archive", assignee="worker")
        assert kb.claim_task(conn, tid) is not None
        assert kb.block_task(conn, tid, reason="stuck", kind="capability") is True
        assert kb.get_task(conn, tid).status == "blocked"
        return tid


# --------------------------------------------------------------------------- manifest / registration


def test_manifest_declares_exactly_the_hooks_it_registers():
    import hermes_yaml as yaml

    manifest = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8"))
    registered: list[str] = []

    class Ctx:
        def register_hook(self, name, _cb):
            registered.append(name)

    _load_plugin_module().register(Ctx())
    assert set(manifest["provides_hooks"]) == set(registered) == {"pre_tool_call"}
    assert manifest["name"] == "kanban-guards"


def test_plugin_is_opt_in_and_not_loaded_by_default(home):
    from hermes_cli import plugins as pmod

    mgr = pmod.PluginManager()
    mgr.discover_and_load()
    loaded = mgr._plugins["kanban-guards"]
    assert loaded.manifest.source == "bundled"
    assert not loaded.enabled and loaded.error and "not enabled" in loaded.error


# --------------------------------------------------------------------------- check(): pure unit level


@pytest.mark.parametrize("tool", ["kanban_show", "kanban_comment", "kanban_complete", "terminal", ""])
def test_tools_the_plugin_does_not_guard_are_never_touched(tool):
    check = _load_plugin_module().check
    assert check(tool, {"assignee": "ghost", "reviewer": "ghost", "reason": ""}) is None


@pytest.mark.parametrize("args", [None, "x", ["assignee"], 3])
def test_non_dict_args_are_ignored_not_crashed_on(args):
    check = _load_plugin_module().check
    for tool in ("kanban_create", "kanban_reassign", "kanban_request_review", "kanban_archive"):
        assert check(tool, args) is None


@pytest.mark.parametrize("tool", ["kanban_create", "kanban_reassign"])
@pytest.mark.parametrize("blank", [None, "", "   "])
def test_a_missing_assignee_is_left_to_the_tools_own_required_error(tool, blank):
    """The hook only judges a name that was supplied; wording 'is required' is the tool's."""
    assert _load_plugin_module().check(tool, {"assignee": blank}) is None
    assert _load_plugin_module().check(tool, {}) is None


def test_request_review_without_a_reviewer_is_not_this_hooks_business(home):
    """No reviewer = the card's saved/previous reviewer or the DB's own first-handoff refusal."""
    assert _load_plugin_module().check("kanban_request_review", {"summary": "done"}) is None


# --------------------------------------------------------------------------- end to end, plugin ON


def test_create_with_an_unknown_assignee_is_blocked_and_the_board_is_untouched(guarded):
    before = _snapshot()
    out = _call("kanban_create", {"title": "typo'd profile", "assignee": "nope"})
    assert out.get("ok") is not True
    err = out["error"]
    assert "profile 'nope' was not found" in err and "not installed" not in err
    assert "kanban_discover" in err and "worker" in err  # roster named back
    assert err.rstrip().endswith("Nothing changed.")
    assert _snapshot() == before, "a refused create wrote to the board"


def test_create_with_a_markerless_directory_is_blocked(guarded, home):
    (home / "profiles" / "ghost").mkdir(parents=True)  # no config.yaml: not a live profile
    out = _call("kanban_create", {"title": "ghost card", "assignee": "ghost"})
    assert out.get("ok") is not True and "profile 'ghost' was not found" in out["error"]


def test_create_with_a_real_profile_and_with_default_goes_through(guarded):
    for assignee in ("worker", "default"):
        out = _call("kanban_create", {"title": f"card for {assignee}", "assignee": assignee})
        assert out.get("ok") is True, out
        kb, kbc = _db()
        with kbc.connect() as conn:
            assert kb.get_task(conn, out["task_id"]).assignee == assignee


def test_reassign_to_an_unknown_profile_is_blocked_and_nothing_moves(guarded):
    kb, kbc = _db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="default")
    before = _snapshot()
    out = _call("kanban_reassign", {"task_id": tid, "assignee": "nope"})
    assert out.get("ok") is not True and "profile 'nope' was not found" in out["error"]
    assert _snapshot() == before


def test_reassign_to_a_real_profile_goes_through(guarded):
    kb, kbc = _db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="default")
    out = _call("kanban_reassign", {"task_id": tid, "assignee": "worker"})
    assert out.get("ok") is True and out["assignee"] == "worker", out


def test_request_review_with_an_unknown_reviewer_is_blocked(guarded):
    kb, kbc = _db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="impl", assignee="worker")
        kb.claim_task(conn, tid)
    before = _snapshot()
    out = _call("kanban_request_review", {"task_id": tid, "summary": "done", "reviewer": "ghost"})
    assert out.get("ok") is not True and "reviewer profile 'ghost' was not found" in out["error"]
    assert _snapshot() == before


@pytest.mark.parametrize(
    "bad_args",
    [{}, {"reason": None}, {"reason": ""}, {"reason": "   \n\t "}, {"reason": 7}, {"reason": ["x"]}, {"reason": {"w": "x"}}],
    ids=["missing", "null", "empty", "whitespace", "int", "array", "object"],
)
def test_archive_without_a_usable_reason_is_blocked_and_the_card_is_untouched(guarded, bad_args):
    tid = _blocked_card()
    before = _snapshot()
    out = _call("kanban_archive", {"task_id": tid, **bad_args})
    assert out.get("ok") is not True
    assert "reason" in out["error"] and out["error"].rstrip().endswith("Nothing changed.")
    assert _snapshot() == before
    kb, kbc = _db()
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "blocked"


def test_archive_with_a_reason_goes_through_and_records_it(guarded):
    tid = _blocked_card()
    out = _call("kanban_archive", {"task_id": tid, "reason": "folded into the parent card"})
    assert out.get("ok") is True and out["status"] == "archived", out
    _, kbc = _db()
    with kbc.connect() as conn:
        rows = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'archived'", (tid,)).fetchall()
    payload = json.loads(rows[-1][0])
    assert payload["reason"] == "folded into the parent card" and payload["source"] == "kanban_archive"


# --------------------------------------------------------------------------- plugin OFF: contract


def test_with_the_plugin_off_the_tools_still_run_and_keep_the_db_level_guarantees(home):
    """Opt-in means opt-in: nothing here may depend on the plugin being enabled.

    * archive works without a reason (the event just carries none);
    * a reviewer the DB kernel can refuse (unknown profile) is still refused by ``create_task`` itself,
      because the CLI and dashboard rely on that and must not need a plugin."""
    tid = _blocked_card()
    out = _call("kanban_archive", {"task_id": tid})
    assert out.get("ok") is True, out
    kb, kbc = _db()
    with kbc.connect() as conn:
        rows = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'archived'", (tid,)).fetchall()
        assert "reason" not in json.loads(rows[-1][0])
        with pytest.raises(ValueError, match="was not found"):
            kb.create_task(conn, title="x", assignee="worker", reviewer="ghost")
