"""Tests for the oh-my-hermes DAG port (tools/dag_core.py, dag_store.py,
dag_scope_guard.py, dag_tool.py).

Upstream: rlaope/oh-my-hermes @ 1a7c861182e8e377a1ce1b8a6e18afd08914682e (MIT).
dag_core is a verbatim port, so its invariants are pinned here directly; the
store/guard/tool are covered end-to-end against an isolated HERMES_HOME.
"""

from __future__ import annotations

import os

import pytest

from tools import dag_core, dag_store, dag_scope_guard
from tools.dag_tool import _handle_dag

DIAMOND = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    ws = tmp_path / "repo"
    (ws / "src" / "api").mkdir(parents=True)
    monkeypatch.chdir(ws)
    return ws


# --- dag_core (verbatim upstream port) ---

class TestCore:
    def test_edge_problem_kinds(self):
        assert dag_core.edge_problem("b", ["a"], {"a", "b"}) is None
        assert dag_core.edge_problem("b", ["x", "b"], {"a", "b"}) == (dag_core.UNKNOWN_DEPENDENCY, "x")
        assert dag_core.edge_problem("b", ["b", "x"], {"a", "b"}) == (dag_core.SELF_DEPENDENCY, "b")

    def test_layers_diamond_and_chain(self):
        assert dag_core.layers(list(DIAMOND), DIAMOND) == [["a"], ["b", "c"], ["d"]]
        chain = {"a": [], "b": ["a"], "c": ["b"], "x": ["a", "c"]}
        assert dag_core.layers(list(chain), chain) == [["a"], ["b"], ["c"], ["x"]]

    def test_cycle_returns_none(self):
        graph = {"a": [], "b": ["a", "c"], "c": ["b"], "d": ["c"]}
        assert dag_core.layers(list(graph), graph) is None
        assert dag_core.layers(["a"], {"a": ["a"]}) is None

    def test_ready_needs_all_parents(self):
        assert dag_core.ready(["b", "c", "d"], DIAMOND, {"a", "b"}) == ["b", "c"]
        assert dag_core.ready(["d"], DIAMOND, {"a", "b", "c"}) == ["d"]
        assert dag_core.ready(["d"], DIAMOND, {"a", "b"}) == []

    def test_critical_path_and_bottlenecks(self):
        assert dag_core.critical_path(list(DIAMOND), DIAMOND) == ["a", "b", "d"]
        assert dag_core.critical_path([], {}) == []
        assert dag_core.bottlenecks(list(DIAMOND), DIAMOND) == [("a", 3), ("b", 1), ("c", 1)]
        assert dag_core.bottlenecks(list(DIAMOND), DIAMOND, limit=1) == [("a", 3)]

    def test_shared_scope_pairs(self):
        scopes = [("a", ["x.py", "y.py"]), ("b", ["y.py"]), ("c", ["y.py"]), ("d", ["z.py"])]
        parents = {"b": ["a"], "c": ["b"]}
        assert dag_core.shared_scope_pairs(scopes, parents) == [
            ("a", "b", ["y.py"], True), ("a", "c", ["y.py"], False), ("b", "c", ["y.py"], True),
        ]

    def test_shared_scope_as_paths_globs(self):
        meeting = [("src/", "src/x.py"), ("src/*.py", "src/x.py"), ("src/*.py", "src/lib/y.py"),
                   ("*.md", "docs/a.md"), ("src/**/*.py", "src/x.py"), ("**/*.md", "README.md")]
        for first, second in meeting:
            assert dag_core.shared_scope_pairs([("a", [first]), ("b", [second])], {}, as_paths=True), (first, second)
        apart = [("src/a", "src/ab"), ("src/*.py", "lib/x.py"), ("*.md", "src/x.py")]
        for first, second in apart:
            assert dag_core.shared_scope_pairs([("a", [first]), ("b", [second])], {}, as_paths=True) == []


# --- dag_tool define/ready/settle + store + guard, end to end ---

NODES = [
    {"id": "api", "goal": "implement the api", "write_scope": ["src/api.py", "src/api/"]},
    {"id": "ui", "goal": "implement the ui", "write_scope": ["src/ui.py"]},
    {"id": "docs", "goal": "write docs", "parents": ["api"], "write_scope": ["docs/*.md"]},
    {"id": "verify", "goal": "review everything", "parents": ["api", "ui", "docs"], "read_only": True},
]


def _define(ws):
    out = _handle_dag({"action": "define", "run": "r1", "goal": "feature", "nodes": NODES,
                       "workspace_root": str(ws)}, session_id="parent")
    assert "r1" in out and "4 nodes" in out, out
    return out


def _ready():
    out = _handle_dag({"action": "ready", "run": "r1"}, session_id="parent")
    assert "handed out" in out, out
    return out


class TestRunLifecycle:
    def test_define_rejects_shared_scope_without_edge(self, workspace):
        bad = [{"id": "a", "goal": "x", "write_scope": ["src/x.py"]},
               {"id": "b", "goal": "y", "write_scope": ["src/x.py"]}]
        out = _handle_dag({"action": "define", "run": "bad", "goal": "g", "nodes": bad,
                           "workspace_root": str(workspace)}, session_id="parent")
        assert "share a write scope" in out, out

    def test_define_rejects_cycle_and_readonly_with_scope(self, workspace):
        cyc = [{"id": "a", "goal": "x", "parents": ["b"]}, {"id": "b", "goal": "y", "parents": ["a"]}]
        out = _handle_dag({"action": "define", "run": "c", "goal": "g", "nodes": cyc,
                           "workspace_root": str(workspace)}, session_id="parent")
        assert "cycle" in out or "unknown" in out, out
        ro = [{"id": "v", "goal": "x", "read_only": True, "write_scope": ["a.py"]}]
        out = _handle_dag({"action": "define", "run": "ro", "goal": "g", "nodes": ro,
                           "workspace_root": str(workspace)}, session_id="parent")
        assert "read_only" in out, out

    def test_ready_then_settle_then_status(self, workspace):
        _define(workspace)
        out = _ready()
        # first wave: api and ui only (docs waits on api, verify waits on all)
        assert "r1/api" in out and "r1/ui" in out and "r1/docs" not in out and "r1/verify" not in out, out
        out = _handle_dag({"action": "settle", "run": "r1", "node": "api", "outcome": "done"}, session_id="parent")
        assert "settled as done" in out, out
        out = _handle_dag({"action": "ready", "run": "r1"}, session_id="parent")
        assert "r1/docs" in out and "r1/ui" not in out, out  # ui still claimed; docs now ready
        st = _handle_dag({"action": "status", "run": "r1"}, session_id="parent")
        assert "state=" in st and "critical path" in st, st

    def test_cancel_lifts_everything(self, workspace):
        _define(workspace)
        out = _handle_dag({"action": "cancel", "run": "r1"}, session_id="parent")
        assert "cancelled" in out, out
        out = _handle_dag({"action": "ready", "run": "r1"}, session_id="parent")
        assert "cancelled" in out, out


class TestScopeGuard:
    def _bound(self, workspace, node, child="child-api"):
        _define(workspace)
        _ready()
        dag_store.bind_child(child, "r1", node, "parent", str(workspace))
        return child

    def test_write_inside_scope_allowed(self, workspace):
        child = self._bound(workspace, "api")
        assert dag_scope_guard.check_write_scope("write_file", ["src/api.py"], task_id=child, session_id=child) is None
        assert dag_scope_guard.check_write_scope("write_file", ["src/api/routes/v1.py"], task_id=child, session_id=child) is None
        assert dag_scope_guard.check_write_scope("write_file", [str(workspace / "src" / "api.py")], task_id=child, session_id=child) is None

    def test_write_outside_scope_blocked(self, workspace):
        child = self._bound(workspace, "api")
        msg = dag_scope_guard.check_write_scope("write_file", ["src/other.py"], task_id=child, session_id=child)
        assert msg and "outside the write scope" in msg and "r1" in msg and "api" in msg, msg
        # sibling's file is also outside
        msg = dag_scope_guard.check_write_scope("write_file", ["src/ui.py"], task_id=child, session_id=child)
        assert msg and "outside the write scope" in msg, msg
        # directory boundary: src/apix.py is NOT under src/api/
        msg = dag_scope_guard.check_write_scope("write_file", ["src/apix.py"], task_id=child, session_id=child)
        assert msg, msg

    def test_glob_scope(self, workspace):
        _define(workspace)
        _handle_dag({"action": "settle", "run": "r1", "node": "api", "outcome": "done"}, session_id="parent")
        _handle_dag({"action": "settle", "run": "r1", "node": "ui", "outcome": "done"}, session_id="parent")
        _handle_dag({"action": "ready", "run": "r1"}, session_id="parent")  # claims docs
        dag_store.bind_child("child-docs", "r1", "docs", "parent", str(workspace))
        assert dag_scope_guard.check_write_scope("write_file", ["docs/api.md"], task_id="child-docs", session_id="child-docs") is None
        msg = dag_scope_guard.check_write_scope("write_file", ["docs/api.py"], task_id="child-docs", session_id="child-docs")
        assert msg and "outside the write scope" in msg, msg

    def test_read_only_node_blocks_workspace_writes_but_allows_handoff(self, workspace):
        _define(workspace)
        _handle_dag({"action": "settle", "run": "r1", "node": "api", "outcome": "done"}, session_id="parent")
        _handle_dag({"action": "settle", "run": "r1", "node": "ui", "outcome": "done"}, session_id="parent")
        _handle_dag({"action": "ready", "run": "r1"}, session_id="parent")
        _handle_dag({"action": "settle", "run": "r1", "node": "docs", "outcome": "done"}, session_id="parent")
        _handle_dag({"action": "ready", "run": "r1"}, session_id="parent")  # claims verify
        dag_store.bind_child("child-verify", "r1", "verify", "parent", str(workspace))
        msg = dag_scope_guard.check_write_scope("write_file", ["src/parser.py"], task_id="child-verify", session_id="child-verify")
        assert msg and "read-only" in msg, msg
        handoff = str(dag_store.handoff_path("parent", "r1", "verify"))
        assert dag_scope_guard.check_write_scope("write_file", [handoff], task_id="child-verify", session_id="child-verify") is None

    def test_parent_and_unbound_sessions_are_not_judged(self, workspace):
        _define(workspace)
        _ready()
        assert dag_scope_guard.check_write_scope("write_file", ["src/ui.py"], task_id="parent", session_id="parent") is None
        assert dag_scope_guard.check_write_scope("write_file", ["src/ui.py"], task_id="plain", session_id="plain") is None

    def test_settled_node_lifts_the_guard(self, workspace):
        child = self._bound(workspace, "api")
        out = _handle_dag({"action": "settle", "run": "r1", "node": "api", "outcome": "done"}, session_id="parent")
        assert "settled as done" in out, out
        assert dag_scope_guard.check_write_scope("write_file", ["src/ui.py"], task_id=child, session_id=child) is None

    def test_patch_v4a_headers_are_all_judged(self, workspace):
        child = self._bound(workspace, "api")
        body = "*** Begin Patch\n*** Update File: src/api.py\n@@\n-a\n+b\n*** Update File: src/ui.py\n@@\n-a\n+b\n"
        msg = dag_scope_guard.check_write_scope("patch", ["src/api.py", "src/ui.py"], task_id=child, session_id=child)
        assert msg and "outside the write scope" in msg, msg
        # via the patch tool input shape
        block = dag_scope_guard.scope_block("patch", {"mode": "patch", "patch": body}, session_id=child, task_id=child)
        assert block and block["action"] == "block", block

    def test_reads_and_shell_are_not_judged(self, workspace):
        child = self._bound(workspace, "api")
        assert dag_scope_guard.scope_block("read_file", {"path": "src/ui.py"}, session_id=child, task_id=child) is None
        assert dag_scope_guard.scope_block("terminal", {"command": "echo x"}, session_id=child, task_id=child) is None
