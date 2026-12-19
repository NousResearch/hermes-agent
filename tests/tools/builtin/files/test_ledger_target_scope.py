"""Focused tests for FileLedger target_id scoping and remote path keying."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from agent.subagents.child_run import _ChildRun
from tools.builtin.files import state as file_state
from tools.builtin.files import tool as file_tool


@pytest.fixture(autouse=True)
def _reset_target_bindings():
    file_state.clear_task_target(None)
    yield
    file_state.clear_task_target(None)


def test_ledger_isolates_views_writers_and_locks_by_target_id():
    ledger = file_state.FileLedger()
    v1 = file_state.Version("1:1:10:1:1:" + "a" * 64)
    v2 = file_state.Version("1:1:10:2:2:" + "b" * 64)

    ledger.saw("t1", "/app/main.py", v1, complete=True, target_id="device:w1")
    ledger.wrote("t2", "/app/main.py", v2, target_id="device:w2")

    # Different target: t2's write on w2 must not trigger SIBLING_WROTE on w1.
    assert ledger.decide("t1", "/app/main.py", v1, whole_file=True, target_id="device:w1") is None
    assert ("", "device:w1", "t1") in ledger._views
    assert ("", "device:w2", "/app/main.py") in ledger._writers

    # Same target: t2's write on w1 must trigger SIBLING_WROTE for t1 on w1.
    ledger.wrote("t2", "/app/main.py", v2, target_id="device:w1")
    verdict = ledger.decide("t1", "/app/main.py", v2, whole_file=True, target_id="device:w1")
    assert verdict is not None and verdict[0] is file_state.Refusal.SIBLING_WROTE

    # Locks on different targets do not contend.
    w1_held = threading.Event()
    w2_acquired = threading.Event()
    release_w1 = threading.Event()

    def _hold_w1():
        with ledger.lock("/app/main.py", target_id="device:w1"):
            assert ("", "device:w1", "/app/main.py") in ledger._path_locks
            w1_held.set()
            release_w1.wait(timeout=5)

    def _take_w2():
        assert w1_held.wait(timeout=5)
        with ledger.lock("/app/main.py", target_id="device:w2"):
            assert ("", "device:w2", "/app/main.py") in ledger._path_locks
            w2_acquired.set()

    th1 = threading.Thread(target=_hold_w1)
    th2 = threading.Thread(target=_take_w2)
    th1.start()
    th2.start()
    assert w2_acquired.wait(timeout=5)
    release_w1.set()
    th1.join(timeout=5)
    th2.join(timeout=5)
    assert not ledger._path_locks
    assert not ledger._path_lock_users


def test_forget_task_scoped_vs_unbound_across_targets():
    ledger = file_state.FileLedger()
    ver = file_state.Version("1:1:1:1:1:" + "c" * 64)
    for tid in ("", "device:w1", "device:w2"):
        ledger.wrote("t1", "/app/x.py", ver, target_id=tid)
        ledger.wrote("other", "/app/x.py", ver, target_id=tid)

    # Scoped forget drops only device:w1 for t1.
    ledger.forget_task("t1", target_id="device:w1")
    assert ledger.view_of("t1", "/app/x.py", target_id="device:w1") is None
    assert ledger.view_of("t1", "/app/x.py", target_id="") is not None
    assert ledger.view_of("t1", "/app/x.py", target_id="device:w2") is not None
    assert ledger.view_of("other", "/app/x.py", target_id="device:w1") is not None

    # ContextVar-scoped forget drops only device:w2 for t1.
    with file_state.bind_target_id("device:w2"):
        ledger.forget_task("t1")
    assert ledger.view_of("t1", "/app/x.py", target_id="device:w2") is None
    assert ledger.view_of("t1", "/app/x.py", target_id="") is not None

    # Re-add and verify unbound forget sweeps every target for t1.
    ledger.wrote("t1", "/app/x.py", ver, target_id="ssh:mac")
    ledger.forget_task("t1")
    assert ledger.view_of("t1", "/app/x.py", target_id="") is None
    assert ledger.view_of("t1", "/app/x.py", target_id="ssh:mac") is None
    assert ledger.view_of("other", "/app/x.py", target_id="ssh:mac") is None


def test_resolve_target_uses_enrolled_id_never_task_id_or_descriptor(monkeypatch):
    from tools.user_device import binding as ud_binding

    fake_route_untrusted = SimpleNamespace(descriptor={"device_id": "spoofed", "os": "windows"})
    monkeypatch.setattr(ud_binding, "current_machine_id", lambda: None)
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: fake_route_untrusted)
    assert file_state.resolve_target_for_task("task-123") == ("", True)

    fake_route_enrolled = SimpleNamespace(
        descriptor={"device_id": "spoofed", "os": "linux"},
        enrolled_target_id="device:real-worker-9",
    )
    monkeypatch.setattr(ud_binding, "env_route_for_task", lambda _tid: fake_route_enrolled)
    assert file_state.resolve_target_for_task("task-123") == ("device:real-worker-9", False)

    # Task target map rejects invalid IDs and wins over route lookup.
    with pytest.raises(ValueError):
        file_state.set_task_target("task-123", "task-123")
    file_state.set_task_target("task-123", "ssh:studio-mac", windows=False)
    assert file_state.resolve_target_for_task("task-123") == ("ssh:studio-mac", False)


def test_remote_ledger_path_no_host_expansion_and_windows_casefold(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", "/home/controller-host")
    assert file_tool._remote_ledger_path("~/notes/./todo.md", windows=False) == "~/notes/todo.md"
    assert file_tool._remote_ledger_path("rel/file.py", windows=False) == "rel/file.py"
    # POSIX preserves leading and trailing whitespace so legal distinct names never collide.
    assert file_tool._remote_ledger_path("main", windows=False) != file_tool._remote_ledger_path("main ", windows=False)
    assert file_tool._remote_ledger_path("main ", windows=False) == "main "
    assert file_tool._remote_ledger_path(" main", windows=False) == " main"
    assert file_tool._remote_ledger_path("~/a", windows=False) != file_tool._remote_ledger_path("~/a ", windows=False)
    assert file_tool._remote_ledger_path("Main.py", windows=False) != file_tool._remote_ledger_path("main.py", windows=False)
    assert file_tool._remote_ledger_path(r"C:\Users\Dev\Main.PY", windows=True) == "/c/users/dev/main.py"
    assert file_tool._remote_ledger_path("/c/USERS/dev/main.py", windows=True) == "/c/users/dev/main.py"
    assert file_tool._ledger_path_for("~/a.py", str(tmp_path / "a.py"), "device:w1", False) == "~/a.py"
    assert file_tool._ledger_path_for("~/a.py", str(tmp_path / "a.py"), "", False) == str(tmp_path / "a.py")


def test_child_run_writes_since_scoped_to_one_target_and_default_omits_kwarg(monkeypatch):
    ledger = file_state.FileLedger()
    ver = file_state.Version("1:1:1:1:1:" + "d" * 64)
    start = time.time() - 1.0

    with file_state.use_ledger(ledger):
        ledger.wrote("child-remote", "/app/main.py", ver, target_id="device:w1")
        ledger.wrote("child-local", "/app/local.py", ver, target_id="")

        # Parent local, child remote -> no false reminder for /app/main.py.
        run_cross = _ChildRun(SimpleNamespace(), SimpleNamespace(), 0, "g", "sa-1", None)
        run_cross.parent_task_id = "parent"
        run_cross.child_task_id = "child-remote"
        run_cross.parent_target_id = ""
        run_cross.child_target_id = "device:w1"
        run_cross.wall_start = start
        run_cross.parent_reads_snapshot = ["/app/main.py", "/app/local.py"]
        entry_cross = {"summary": "done"}
        run_cross.append_sibling_write_reminder(entry_cross)
        assert entry_cross["summary"] == "done"

        # Same target (device:w1) -> reminder emitted for /app/main.py only.
        run_same = _ChildRun(SimpleNamespace(), SimpleNamespace(), 0, "g", "sa-2", None)
        run_same.parent_task_id = "parent"
        run_same.child_task_id = "child-remote"
        run_same.parent_target_id = "device:w1"
        run_same.child_target_id = "device:w1"
        run_same.wall_start = start
        run_same.parent_reads_snapshot = ["/app/main.py", "/app/local.py"]
        entry_same = {"summary": "done"}
        run_same.append_sibling_write_reminder(entry_same)
        assert "/app/main.py" in entry_same["summary"]
        assert "/app/local.py" not in entry_same["summary"]

    # Default local target must NOT pass target_id kwarg so zero-kwarg mocks keep working.
    seen_calls: list[tuple] = []
    monkeypatch.setattr(file_state, "writes_since", lambda exc, ts, paths: seen_calls.append((exc, ts, paths)) or {})
    run_local = _ChildRun(SimpleNamespace(), SimpleNamespace(), 0, "g", "sa-3", None)
    run_local.parent_task_id = "parent"
    run_local.child_task_id = "child-local"
    run_local.wall_start = start
    run_local.parent_reads_snapshot = ["/app/local.py"]
    run_local.append_sibling_write_reminder({"summary": "ok"})
    assert len(seen_calls) == 1


def test_file_tools_record_remote_path_without_host_expansion(monkeypatch, tmp_path):
    from tools.builtin.files import tracking as file_tracking
    from tools.builtin.files.models import ReadResult, WriteResult

    monkeypatch.setenv("HOME", str(tmp_path / "host-home"))
    ledger = file_state.FileLedger()

    class _FakeEnv:
        uses_host_filesystem = False
        uses_windows_native_paths = True

    class _FakeOps:
        env = _FakeEnv()

        def read_file(self, path, offset=1, limit=2000):
            return ReadResult(content="1|hello", total_lines=1, file_size=5, is_binary=False)

        def write_file(self, path, content):
            return WriteResult(bytes_written=len(content))

    monkeypatch.setattr(file_tool, "_get_file_ops", lambda _tid: _FakeOps())
    file_state.set_task_target("remote-win", "device:win-1", windows=True)
    try:
        with file_state.use_ledger(ledger):
            out = file_tool.read_file_tool(r"C:\Users\Dev\Notes.TXT", task_id="remote-win")
            assert '"error"' not in out
            assert ledger.known_reads("remote-win", target_id="device:win-1") == ["/c/users/dev/notes.txt"]
            assert ledger.known_reads("remote-win", target_id="") == []

            # reset_file_dedup must NOT drop remote views by host stat.
            v_remote = file_state.Version("1:1:5:1:1:" + "e" * 64)
            ledger.saw("remote-win", "/c/users/dev/notes.txt", v_remote, complete=True, target_id="device:win-1")
            file_tracking.reset_file_dedup("remote-win")
            assert ledger.view_of("remote-win", "/c/users/dev/notes.txt", target_id="device:win-1") is not None
    finally:
        file_state.clear_task_target("remote-win")
        file_tool.clear_file_ops_cache("remote-win")

    file_state.set_task_target("remote-nix", "ssh:box-1", windows=False)
    try:
        with file_state.use_ledger(ledger):
            out = file_tool.write_file_tool("~/proj/app.py", "print(1)\n", task_id="remote-nix")
            assert '"error"' not in out
            assert ("", "ssh:box-1", "~/proj/app.py") in ledger._writers
            assert all("host-home" not in k[2] for k in ledger._writers)
    finally:
        file_state.clear_task_target("remote-nix")
        file_tool.clear_file_ops_cache("remote-nix")


def test_remote_unknown_version_detects_sibling_wrote_after_view(monkeypatch):
    import json
    from tools.builtin.files.models import ReadResult, WriteResult

    ledger = file_state.FileLedger()
    ledger.saw("sa-1", "collide.txt", file_state.UNKNOWN, complete=True, target_id="device:w1")
    ledger.saw("sa-2", "collide.txt", file_state.UNKNOWN, complete=True, target_id="device:w1")
    ledger.wrote("sa-1", "collide.txt", file_state.UNKNOWN, target_id="device:w1")

    # Same remote target: sibling wrote after sa-2's read -> SIBLING_WROTE even on UNKNOWN.
    verdict = ledger.decide("sa-2", "collide.txt", file_state.UNKNOWN, whole_file=True, target_id="device:w1")
    assert verdict is not None and verdict[0] is file_state.Refusal.SIBLING_WROTE
    # Works through ContextVar-bound target_id too.
    with file_state.bind_target_id("device:w1"):
        verdict_ctx = ledger.decide("sa-2", "collide.txt", file_state.UNKNOWN, whole_file=True)
        assert verdict_ctx is not None and verdict_ctx[0] is file_state.Refusal.SIBLING_WROTE
    # Writer itself is allowed.
    assert ledger.decide("sa-1", "collide.txt", file_state.UNKNOWN, whole_file=True, target_id="device:w1") is None
    # Unseen task (view is None) stays None on UNKNOWN.
    assert ledger.decide("sa-unseen", "collide.txt", file_state.UNKNOWN, whole_file=True, target_id="device:w1") is None
    # Different remote target is isolated.
    ledger.saw("sa-other", "collide.txt", file_state.UNKNOWN, complete=True, target_id="device:w2")
    assert ledger.decide("sa-other", "collide.txt", file_state.UNKNOWN, whole_file=True, target_id="device:w2") is None
    # Re-reading after the sibling's write clears the refusal.
    ledger.saw("sa-2", "collide.txt", file_state.UNKNOWN, complete=True, target_id="device:w1")
    assert ledger.decide("sa-2", "collide.txt", file_state.UNKNOWN, whole_file=True, target_id="device:w1") is None
    # Local/unbound UNKNOWN remains None.
    ledger.saw("loc-1", "collide.txt", file_state.UNKNOWN, complete=True, target_id="")
    ledger.saw("loc-2", "collide.txt", file_state.UNKNOWN, complete=True, target_id="")
    ledger.wrote("loc-1", "collide.txt", file_state.UNKNOWN, target_id="")
    assert ledger.decide("loc-2", "collide.txt", file_state.UNKNOWN, whole_file=True, target_id="") is None

    # End-to-end through write_file_tool on a remote target.
    writes: list[tuple[str, str]] = []

    class _FakeEnv:
        uses_host_filesystem = False
        uses_windows_native_paths = False

    class _FakeOps:
        env = _FakeEnv()

        def read_file(self, path, offset=1, limit=2000):
            return ReadResult(content="1|initial", total_lines=1, file_size=7, is_binary=False)

        def write_file(self, path, content):
            writes.append((path, content))
            return WriteResult(bytes_written=len(content))

    tool_ledger = file_state.FileLedger()
    monkeypatch.setattr(file_tool, "_get_file_ops", lambda _tid: _FakeOps())
    file_state.set_task_target("rw-1", "device:w-alpha")
    file_state.set_task_target("rw-2", "device:w-alpha")
    try:
        with file_state.use_ledger(tool_ledger):
            assert '"error"' not in file_tool.read_file_tool("collide.txt", task_id="rw-1")
            assert '"error"' not in file_tool.read_file_tool("collide.txt", task_id="rw-2")
            assert '"error"' not in file_tool.write_file_tool("collide.txt", "child1\n", task_id="rw-1")
            blocked = json.loads(file_tool.write_file_tool("collide.txt", "child2\n", task_id="rw-2"))
            assert blocked.get("stale_write_blocked") is True
            assert len(writes) == 1
    finally:
        for tid in ("rw-1", "rw-2"):
            file_state.clear_task_target(tid)
            file_tool.clear_file_ops_cache(tid)


@pytest.mark.parametrize("kind", ["device", "ssh"])
def test_remote_ledger_keys_on_the_resolved_remote_path(monkeypatch, kind):
    """One key per remote file: a relative path under another cwd is another file, an alias is the same one."""
    import json

    from tools import terminal_tool
    from tools.builtin.files.models import PatchResult, ReadResult, WriteResult
    from tools.user_device import binding

    class _FakeOps:
        env = SimpleNamespace(uses_host_filesystem=False, uses_windows_native_paths=False,
                              _remote_home="/home/remote", _remote_home_detected=True)

        def read_file(self, path, offset=1, limit=2000):
            return ReadResult(content="1|initial", total_lines=1, file_size=7, is_binary=False)

        def write_file(self, path, content):
            return WriteResult(bytes_written=len(content))

        def patch_replace(self, path, old, new, replace_all=False):
            return PatchResult(success=True, diff="")

    route = SimpleNamespace(descriptor={"os": "linux", "home": "/home/remote", "cwd": "/work"})
    monkeypatch.setattr(file_tool, "_get_file_ops", lambda _tid: _FakeOps())
    target = f"{kind}:w1"
    cwds = {"a": "/work", "b": "/other", "c": "/work", "d": "/home/remote"}
    for tid, cwd in cwds.items():
        file_state.set_task_target(tid, target)
        terminal_tool.register_task_env_overrides(tid, {"env_type": kind})
        terminal_tool.record_session_cwd(tid, cwd)
        if kind == "device":
            binding.register_env_route(tid, route)
    ledger = file_state.FileLedger()

    def write(tid, path):
        return json.loads(file_tool.write_file_tool(path, "x\n", task_id=tid))

    try:
        with file_state.use_ledger(ledger):
            for tid in ("a", "b"):
                file_tool.read_file_tool("notes.txt", task_id=tid)
            file_tool.read_file_tool("/work/notes.txt", task_id="c")
            assert ledger.known_reads("b", target_id=target) == ["/other/notes.txt"]

            # /work/notes.txt and /other/notes.txt share a spelling, not a file.
            assert "error" not in write("a", "notes.txt")
            assert "error" not in write("b", "notes.txt")
            # The sibling that read the absolute alias is told, whichever spelling it writes or patches.
            assert write("c", "/work/notes.txt").get("stale_write_blocked") is True
            assert write("c", "notes.txt").get("stale_write_blocked") is True
            patched = json.loads(file_tool.patch_tool(
                path="notes.txt", old_string="initial", new_string="y", task_id="c"))
            assert "_warning" in patched

            # ``~`` is the remote home, not this host's.
            file_tool.read_file_tool("~/todo.md", task_id="a")
            assert "error" not in write("d", "todo.md")
            assert write("a", "/home/remote/todo.md").get("stale_write_blocked") is True
    finally:
        for tid in cwds:
            terminal_tool.clear_task_env_overrides(tid)
            terminal_tool.clear_session_cwd(tid)
            file_tool.clear_file_ops_cache(tid)


def test_lookup_task_target_prefers_qualified_over_raw_alias(monkeypatch):
    from tools import terminal_tool

    file_state.set_task_target("A:child", "device:one")
    file_state.set_task_target("B:child", "device:two")
    file_state.set_task_target("child", "device:two")  # ambiguous raw alias

    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda tid: f"A:{tid}")
    assert file_state.resolve_target_for_task("child") == ("device:one", False)

    monkeypatch.setattr(terminal_tool, "_qualify_task_key", lambda tid: f"B:{tid}")
    assert file_state.resolve_target_for_task("child") == ("device:two", False)
