"""Tests for the ``pre_tool_call`` hook of the bundled Kanban plugin (``plugins/kanban``).

The hook refuses bad Kanban tool calls before the tool runs. It is on by default, so these tests load
plugins with a real ``PluginManager`` from a home whose config enables nothing, and drive calls through
the real tool paths: ``tools.calls.handle_function_call`` and the agent loop's two executors, where
hooks see the model's arguments *before* type coercion.

"Nothing changed" is asserted on the board DB, not on a return string.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ARCHIVE_MISSING = ("reason is required — say why this task is being archived; it is "
                   "recorded on the archive event. Nothing changed.")
ARCHIVE_BLANK = ("reason must not be empty or whitespace-only — say why this task is "
                 "being archived. Nothing changed.")
SELF_EDGE = "a task cannot depend on itself"


def _install_profile(home: Path, name: str) -> None:
    """A live named profile: ``config.yaml`` is the identity marker."""
    d = home / "profiles" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text("{}\n", encoding="utf-8")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated orchestrator-context home with an initialised board and one real profile."""
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.setenv("HERMES_PROFILE", "test-orchestrator")
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_ID", "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_DELEGATED_CHILD_CONTEXT", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_SAFE_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    _install_profile(h, "worker")
    return h


def _discover(monkeypatch):
    """A real discovery sweep; the process-wide manager is swapped for the test."""
    from hermes_cli import plugins as pmod

    mgr = pmod.PluginManager()
    mgr.discover_and_load()
    monkeypatch.setattr(pmod, "_plugin_manager", mgr, raising=False)
    monkeypatch.setattr(pmod, "get_plugin_manager", lambda: mgr)
    monkeypatch.setattr(pmod, "_delivery_manager", lambda: mgr)
    return mgr


@pytest.fixture
def plugins(home, monkeypatch):
    """Default config: nothing enabled, nothing disabled."""
    mgr = _discover(monkeypatch)
    loaded = mgr._plugins["kanban"]
    assert loaded.enabled, loaded.error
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


def _card(*, claim: bool = False, **kw) -> str:
    kb, kbc = _db()
    kw.setdefault("title", "card")
    kw.setdefault("assignee", "worker")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, **kw)
        if claim:
            assert kb.claim_task(conn, tid) is not None
        return tid


def _blocked_card() -> str:
    kb, kbc = _db()
    tid = _card(claim=True, title="to archive")
    with kbc.connect() as conn:
        assert kb.block_task(conn, tid, reason="stuck", kind="capability") is True
    return tid


def _unknown(what: str, name: str) -> str:
    from hermes_cli.kanban_validation import profile_not_found_message

    return profile_not_found_message(what, name)


def _refused(out: dict, message: str, before: dict) -> None:
    assert out.get("ok") is not True, out
    assert out["error"] == message
    assert _snapshot() == before, "a refused call wrote to the board"


# --------------------------------------------------------------------------- loading


def test_manifest_declares_exactly_the_hooks_the_plugin_registers(plugins):
    loaded = plugins._plugins["kanban"]
    assert loaded.manifest.source == "bundled"
    assert set(loaded.manifest.provides_hooks) == set(loaded.hooks_registered) == {"pre_tool_call"}


def test_overlapping_calls_without_call_ids_are_not_refused_by_the_hook(plugins, monkeypatch, tmp_path):
    """The hook is on by default and sees every tool call. Two calls inside it at once, with no ids to
    tell them apart (the hermes-tools MCP bridge sends none), must both run, Kanban tool or not."""
    note = tmp_path / "note.txt"
    note.write_text("hello\n", encoding="utf-8")
    calls = [("kanban_show", {"task_id": _card()}), ("read_file", {"path": str(note)})]
    both_inside = threading.Barrier(len(calls))
    checks = plugins._plugins["kanban"].module._CHECKS
    for name, _ in calls:  # hold the plugin's own callback open until both calls are in it
        monkeypatch.setitem(checks, name, lambda _args: both_inside.wait(timeout=5.0) and None)
    outs: dict[str, dict] = {}

    def run(name, args):
        outs[name] = _call(name, args)

    threads = [threading.Thread(target=run, args=call, daemon=True) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30.0)

    assert len(outs) == len(calls)
    assert [out.get("error") for out in outs.values()] == [None, None], outs


def test_disabling_the_plugin_turns_the_checks_off_and_keeps_the_upstream_and_board_guards(home, monkeypatch):
    (home / "config.yaml").write_text("plugins:\n  disabled: [kanban]\n", encoding="utf-8")
    assert not _discover(monkeypatch)._plugins["kanban"].enabled
    tid = _blocked_card()
    assert _call("kanban_archive", {"task_id": tid}).get("ok") is True
    kb, kbc = _db()
    with kbc.connect() as conn:
        rows = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'archived'", (tid,)).fetchall()
        assert "reason" not in json.loads(rows[-1][0])
        with pytest.raises(ValueError, match="was not found"):
            kb.create_task(conn, title="x", assignee="worker", reviewer="ghost")
    # Upstream refused an unknown reviewer inside the tool; that must not depend on a plugin.
    impl = _card(claim=True)
    before = _snapshot()
    out = _call("kanban_request_review", {"task_id": impl, "summary": "done", "reviewer": "ghost"})
    assert out.get("ok") is not True and "'ghost'" in out["error"]
    assert _snapshot() == before


# --------------------------------------------------------------------------- refusals, default config


def test_create_with_an_unknown_assignee_is_refused(plugins):
    before = _snapshot()
    _refused(_call("kanban_create", {"title": "typo", "assignee": "nope"}), _unknown("assignee", "nope"), before)


def test_create_with_a_markerless_directory_is_refused(plugins, home):
    (home / "profiles" / "ghost").mkdir(parents=True)  # no config.yaml: not a live profile
    before = _snapshot()
    _refused(_call("kanban_create", {"title": "t", "assignee": "ghost"}), _unknown("assignee", "ghost"), before)


def test_create_with_a_real_profile_and_with_default_goes_through(plugins):
    for assignee in ("worker", "default"):
        out = _call("kanban_create", {"title": f"card for {assignee}", "assignee": assignee})
        assert out.get("ok") is True, out


def test_reassign_to_an_unknown_profile_is_refused_and_a_real_one_goes_through(plugins):
    tid = _card(assignee="default")
    before = _snapshot()
    _refused(_call("kanban_reassign", {"task_id": tid, "assignee": "nope"}), _unknown("assignee", "nope"), before)
    out = _call("kanban_reassign", {"task_id": tid, "assignee": "worker"})
    assert out.get("ok") is True and out["assignee"] == "worker", out


@pytest.mark.parametrize("tool", ["kanban_create", "kanban_reassign"])
@pytest.mark.parametrize("missing", [None, "", 0, False])
def test_a_missing_assignee_keeps_the_tools_own_required_error(plugins, tool, missing):
    args = {"title": "t", "assignee": missing} if tool == "kanban_create" else {"task_id": _card(), "assignee": missing}
    before = _snapshot()
    out = _call(tool, args)
    assert out.get("ok") is not True and "assignee is required" in out["error"], out
    assert _snapshot() == before


@pytest.mark.parametrize("tool,args,required", [
    ("kanban_create", {"assignee": "nope"}, "title is required"),
    ("kanban_reassign", {"assignee": "nope"}, "task_id is required"),
    ("kanban_archive", {}, "task_id is required"),
    ("kanban_request_review", {"task_id": "$card", "reviewer": "ghost"}, "summary is required"),
], ids=["create", "reassign", "archive", "request_review"])
def test_a_missing_required_argument_is_reported_before_any_policy(plugins, tool, args, required):
    if args.get("task_id") == "$card":
        args = {**args, "task_id": _card(claim=True)}
    before = _snapshot()
    out = _call(tool, args)
    assert out.get("ok") is not True and required in out["error"], out
    assert _snapshot() == before


@pytest.mark.parametrize("tool,args", [
    ("kanban_reassign", {"assignee": "nope"}),
    ("kanban_archive", {}),
], ids=["reassign", "archive"])
def test_a_worker_is_told_the_tool_is_orchestrator_only_before_any_policy(plugins, monkeypatch, tool, args):
    tid = _card(claim=True)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    before = _snapshot()
    out = _call(tool, {"task_id": tid, **args})
    assert out.get("ok") is not True and f"{tool} is orchestrator-only" in out["error"], out
    assert _snapshot() == before


def test_request_review_with_an_unknown_reviewer_is_refused(plugins):
    tid = _card(claim=True)
    before = _snapshot()
    out = _call("kanban_request_review", {"task_id": tid, "summary": "done", "reviewer": "ghost"})
    _refused(out, _unknown("reviewer", "ghost"), before)


def test_a_whitespace_only_name_gets_the_same_answer_as_the_tools_gave(plugins):
    todo, running = _card(), _card(claim=True)
    before = _snapshot()
    _refused(_call("kanban_create", {"title": "t", "assignee": "   "}),
             "assignee must be a non-empty profile name.", before)
    _refused(_call("kanban_request_review", {"task_id": running, "summary": "done", "reviewer": "   "}),
             "reviewer must be a non-empty profile name.", before)
    out = _call("kanban_reassign", {"task_id": todo, "assignee": "   "})
    assert "assignee is required" in out["error"] and _snapshot() == before, out


def test_a_secret_shaped_reviewer_is_not_echoed_back(plugins):
    secret = "sk-proj-" + "a1B2c3D4" * 6
    tid = _card(claim=True)
    out = _call("kanban_request_review", {"task_id": tid, "summary": "done", "reviewer": secret})
    assert "was not found" in out["error"] and secret not in out["error"], out


@pytest.mark.parametrize("bad_args,message", [
    ({}, ARCHIVE_MISSING),
    ({"reason": None}, ARCHIVE_MISSING),
    ({"reason": ""}, ARCHIVE_BLANK),
    ({"reason": "   \n\t "}, ARCHIVE_BLANK),
], ids=["missing", "null", "empty", "whitespace"])
def test_archive_without_a_reason_is_refused(plugins, bad_args, message):
    tid = _blocked_card()
    before = _snapshot()
    _refused(_call("kanban_archive", {"task_id": tid, **bad_args}), message, before)


def test_archive_with_a_reason_goes_through_and_records_it(plugins):
    tid = _blocked_card()
    out = _call("kanban_archive", {"task_id": tid, "reason": "folded into the parent card"})
    assert out.get("ok") is True and out["status"] == "archived", out
    _, kbc = _db()
    with kbc.connect() as conn:
        rows = conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'archived'", (tid,)).fetchall()
    payload = json.loads(rows[-1][0])
    assert payload["reason"] == "folded into the parent card" and payload["source"] == "kanban_archive"


def test_unlinking_a_task_from_itself_is_refused(plugins):
    tid = _card()
    before = _snapshot()
    _refused(_call("kanban_unlink", {"parent_id": tid, "child_id": tid}), SELF_EDGE, before)


# --------------------------------------------------------------------------- through the agent loop

EXECUTORS = ("_execute_tool_calls_sequential", "_execute_tool_calls_concurrent")
TOOLS = ("kanban_create", "kanban_reassign", "kanban_request_review", "kanban_archive", "kanban_unlink")


def _agent():
    from run_agent import AIAgent

    defs = [{"type": "function", "function": {"name": n, "description": n,
             "parameters": {"type": "object", "properties": {}}}} for n in TOOLS]
    with patch("tools.schemas.get_tool_definitions", return_value=defs), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cli")
    agent.client = MagicMock()
    return agent


def _agent_call(executor: str, name: str, args: dict) -> dict:
    call = SimpleNamespace(id=f"c-{os.urandom(4).hex()}", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    messages: list = []
    getattr(_agent(), executor)(SimpleNamespace(content="", tool_calls=[call]), messages, "t-hooks")
    return json.loads(messages[-1]["content"])


# (tool, argument under test, raw model value, message builder). Values the handler would otherwise
# receive unchanged by coercion: JSON-encoded strings and non-strings in string fields.
RAW_VALUES = [
    ("kanban_create", "assignee", '["worker"]', lambda v: _unknown("assignee", v)),
    ("kanban_create", "assignee", ["worker"], lambda v: _unknown("assignee", str(v))),
    ("kanban_create", "assignee", 7, lambda v: _unknown("assignee", "7")),
    ("kanban_reassign", "assignee", '"worker"', lambda v: _unknown("assignee", v)),
    ("kanban_reassign", "assignee", {"name": "worker"}, lambda v: _unknown("assignee", str(v))),
    ("kanban_request_review", "reviewer", ["worker"], lambda v: _unknown("reviewer", str(v))),
    ("kanban_request_review", "reviewer", '["worker"]', lambda v: _unknown("reviewer", v)),
    ("kanban_archive", "reason", 7, lambda v: "reason must be a string, got int. Nothing changed."),
    ("kanban_archive", "reason", ["x"], lambda v: "reason must be a string, got list. Nothing changed."),
    ("kanban_archive", "reason", {"why": "x"}, lambda v: "reason must be a string, got dict. Nothing changed."),
    ("kanban_unlink", "parent_id", 7, lambda v: SELF_EDGE),
]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("tool,key,value,message", RAW_VALUES,
                         ids=[f"{t}-{k}-{type(v).__name__}-{i}" for i, (t, k, v, _) in enumerate(RAW_VALUES)])
def test_raw_model_arguments_cannot_skip_a_check(plugins, executor, tool, key, value, message):
    if tool == "kanban_create":
        args = {"title": "t"}
    elif tool == "kanban_archive":
        args = {"task_id": _blocked_card()}
    elif tool == "kanban_unlink":
        # The handler compares the ids as text, so a number and its text form are the same task.
        args, value = {"child_id": "7"}, 7
    else:
        args = {"task_id": _card(claim=tool == "kanban_request_review"), "summary": "done"}
        if tool == "kanban_reassign":
            del args["summary"]
    args[key] = value
    before = _snapshot()
    _refused(_agent_call(executor, tool, args), message(value), before)


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_number_naming_a_real_profile_is_passed_on_as_text(plugins, home, executor):
    _install_profile(home, "7")
    kb, kbc = _db()
    created = _agent_call(executor, "kanban_create", {"title": "numbered", "assignee": 7, "reviewer": 7})
    moved = _agent_call(executor, "kanban_reassign", {"task_id": _card(), "assignee": 7})
    assert created.get("ok") is True and moved.get("ok") is True, (created, moved)
    with kbc.connect() as conn:
        assert kb.get_task(conn, created["task_id"]).assignee == "7"


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_good_call_goes_through_the_agent_loop(plugins, executor):
    out = _agent_call(executor, "kanban_create", {"title": "ok", "assignee": "worker"})
    assert out.get("ok") is True, out
