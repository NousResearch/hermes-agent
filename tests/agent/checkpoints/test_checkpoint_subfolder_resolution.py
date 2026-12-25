"""Behaviour contracts for subfolder checkpoint resolution and scoping (#175964).

When a chat works in a subfolder of a project (e.g. ``demo/sub`` below ``demo/.git``),
file tools snapshot under the project root ``demo/``. ``/rollback``, ``/rollback diff``,
``/diff session``, and ``/undo`` from ``demo/sub`` must find those checkpoints and scope
diffs, restores, and undo hints to ``demo/sub`` without touching files outside it.
"""
from __future__ import annotations

import asyncio
import subprocess
import threading
import time
import types
from pathlib import Path

import pytest

from agent.checkpoints import manager as cm
from agent.checkpoints.manager import CheckpointManager
from agent.checkpoints.undo_hint import undo_changed_files
from tui_gateway.checkpoints import _resolve_checkpoint_hash


def _make_project(tmp_path: Path, *, marker: str = ".git") -> tuple[Path, Path]:
    demo = tmp_path / "demo"
    sub = demo / "sub"
    sub.mkdir(parents=True)
    if marker == ".git":
        subprocess.run(["git", "init", "-q"], cwd=demo, check=True)
    else:
        (demo / marker).write_text("[project]\n", encoding="utf-8")
    (sub / "memo.txt").write_text("first\n", encoding="utf-8")
    (sub / "mine.txt").write_text("sub original\n", encoding="utf-8")
    (demo / "notes.txt").write_text("root original\n", encoding="utf-8")
    return demo, sub


@pytest.mark.parametrize("marker", [".git", "pyproject.toml"])
def test_subfolder_lists_diffs_undo_hints_and_restores_project_checkpoints(
    tmp_path, monkeypatch, marker
):
    """Core #175964 round-trip: a file-tool checkpoint under demo/ is listed, diffed,
    reported by /undo, and restored from demo/sub/, while edits outside demo/sub/ stay out of scope."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path, marker=marker)
    mgr = CheckpointManager(enabled=True)
    start = time.time() - 1.0

    saved_dir = mgr.get_working_dir_for_path(str(sub / "memo.txt"))
    assert Path(saved_dir) == demo.resolve()
    assert mgr.ensure_checkpoint(saved_dir, "before patch") is True

    (sub / "memo.txt").write_text("second\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))
    (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

    # list_checkpoints + _resolve_checkpoint_hash("1")
    cps = mgr.list_checkpoints(str(sub))
    assert len(cps) == 1 and cps[0]["reason"] == "before patch"
    target = _resolve_checkpoint_hash(mgr, str(sub), "1")
    assert target == cps[0]["hash"]

    # diff and session_diff are scoped to demo/sub/ (omit demo/notes.txt)
    diff = mgr.diff(str(sub), target)
    assert diff["success"] is True
    assert "sub/memo.txt" in diff["stat"] and "second" in diff["diff"]
    assert "notes.txt" not in diff["stat"] and "USER ROOT EDIT" not in diff["diff"]

    sdiff = mgr.session_diff(str(sub))
    assert sdiff["success"] is True and not sdiff.get("empty")
    assert "sub/memo.txt" in sdiff["stat"]
    assert "notes.txt" not in sdiff["stat"]

    # undo_changed_files is scoped to demo/sub/ (omits demo/notes.txt, relative to cwd)
    undo_files = undo_changed_files(mgr, str(sub), start, task_id=None)
    assert undo_files == ["memo.txt"]

    # Plain /rollback 1 (safe=True) restores sub/memo.txt and keeps demo/notes.txt
    res = mgr.restore(str(sub), target, safe=True)
    assert res["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"


def test_subfolder_file_scoped_restore_rebases_accepts_diff_path_and_blocks_traversal(
    tmp_path, monkeypatch
):
    """File-scoped restore from demo/sub accepts subfolder-relative paths, copy-pasted diff paths
    inside sub/, and globs scoped to sub/, while rejecting traversal outside sub/."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    (sub / "extra.txt").write_text("extra orig\n", encoding="utf-8")
    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    target = mgr.list_checkpoints(str(sub))[0]["hash"]

    # Subfolder-relative path ("memo.txt")
    (sub / "memo.txt").write_text("edited\n", encoding="utf-8")
    (sub / "mine.txt").write_text("keep sub\n", encoding="utf-8")
    (demo / "notes.txt").write_text("keep root\n", encoding="utf-8")
    r1 = mgr.restore(str(sub), target, file_path="memo.txt")
    assert r1["success"] is True and r1["file"] == "memo.txt"
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (sub / "mine.txt").read_text(encoding="utf-8") == "keep sub\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "keep root\n"

    # Copy-pasted diff path ("sub/memo.txt")
    (sub / "memo.txt").write_text("edited again\n", encoding="utf-8")
    r2 = mgr.restore(str(sub), target, file_path="sub/memo.txt")
    assert r2["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"

    # Glob stays inside demo/sub/ (including nested sub/deep/) and never touches demo/notes.txt
    deep = sub / "deep"
    deep.mkdir()
    (deep / "nested.txt").write_text("deep orig\n", encoding="utf-8")
    mgr.new_turn()
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before glob")
    glob_target = mgr.list_checkpoints(str(sub))[0]["hash"]
    (sub / "memo.txt").write_text("g1\n", encoding="utf-8")
    (sub / "extra.txt").write_text("g2\n", encoding="utf-8")
    (deep / "nested.txt").write_text("g3\n", encoding="utf-8")
    r3 = mgr.restore(str(sub), glob_target, file_path="*.txt")
    assert r3["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (sub / "extra.txt").read_text(encoding="utf-8") == "extra orig\n"
    assert (deep / "nested.txt").read_text(encoding="utf-8") == "deep orig\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "keep root\n"

    # Traversal outside demo/sub/ is refused
    r4 = mgr.restore(str(sub), target, file_path="../notes.txt")
    assert r4["success"] is False and "traversal" in r4["error"].lower()
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "keep root\n"


def test_case_a_terminal_only_in_subfolder_preserves_hand_edit_outside_sub(tmp_path, monkeypatch):
    """Case A: destructive terminal checkpoint in demo/sub/ keeps its own store and plain
    /rollback 1 restores demo/sub/memo.txt without overwriting a user's hand-edit in demo/notes.txt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)

    assert mgr.ensure_checkpoint(str(sub), "before terminal: rm memo.txt") is True
    (sub / "memo.txt").unlink()
    (demo / "notes.txt").write_text("USER EDIT\n", encoding="utf-8")

    cps = mgr.list_checkpoints(str(sub))
    assert len(cps) == 1
    res = mgr.restore(str(sub), cps[0]["hash"], safe=True)
    assert res["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER EDIT\n"


def test_case_b_full_restore_all_from_subfolder_does_not_overwrite_outside_files(
    tmp_path, monkeypatch
):
    """Case B: /rollback 1 --all (safe=False) from demo/sub/ restores demo/sub/ files but never
    overwrites a user's hand-edit in demo/notes.txt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)

    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("second\n", encoding="utf-8")
    (sub / "mine.txt").write_text("sub hand edit\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))
    (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

    target = mgr.list_checkpoints(str(sub))[0]["hash"]
    res = mgr.restore(str(sub), target, safe=False)
    assert res["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (sub / "mine.txt").read_text(encoding="utf-8") == "sub original\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"


def test_case_c_safe_restore_from_subfolder_does_not_revert_other_chat_edit_outside_sub(
    tmp_path, monkeypatch
):
    """Case C: plain /rollback 1 (safe=True) from demo/sub/ reverts agent edits inside demo/sub/,
    preserves user hand-edits inside demo/sub/, and never reverts another chat's agent edit in
    demo/other/x.txt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    other_file = demo / "other" / "x.txt"
    other_file.parent.mkdir()
    other_file.write_text("x original\n", encoding="utf-8")

    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("second\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))
    (sub / "mine.txt").write_text("sub hand edit\n", encoding="utf-8")
    other_file.write_text("written by another chat\n", encoding="utf-8")
    mgr.record_agent_write(str(other_file))

    target = mgr.list_checkpoints(str(sub))[0]["hash"]
    res = mgr.restore(str(sub), target, safe=True)
    assert res["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (sub / "mine.txt").read_text(encoding="utf-8") == "sub hand edit\n"
    assert res["skipped_user_edits"] == ["sub/mine.txt"]
    assert other_file.read_text(encoding="utf-8") == "written by another chat\n"


def test_case_d_large_project_still_checkpoints_small_subfolder_on_terminal(tmp_path, monkeypatch):
    """Case D: a project over _MAX_FILES still takes a terminal checkpoint for a small subfolder."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    for i in range(25):
        (demo / f"f{i}.txt").write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(cm, "_MAX_FILES", 15)

    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(str(sub), "before terminal: rm memo.txt") is True
    assert len(mgr.list_checkpoints(str(sub))) == 1


def test_nonexistent_dir_and_glob_named_subfolder_and_empty_ledger(tmp_path, monkeypatch):
    """Nonexistent directories never step up to path.parent; bracket-named subfolders do not glob
    siblings; empty-ledger safe restore from a subfolder stays scoped to that subfolder."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    mgr = CheckpointManager(enabled=True)

    # Nonexistent directory without an ancestor marker stays itself (does not step up to parent)
    missing = tmp_path / "plain_parent" / "missing_dir"
    missing.parent.mkdir()
    assert mgr.resolve_working_dir(str(missing)) == str(missing.resolve())

    # Subfolder with glob metacharacters ("sub[1]") must not touch sibling "sub1"
    demo = tmp_path / "globproj"
    sub_bracket = demo / "sub[1]"
    sub_plain = demo / "sub1"
    sub_bracket.mkdir(parents=True)
    sub_plain.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=demo, check=True)
    (sub_bracket / "a.txt").write_text("orig bracket\n", encoding="utf-8")
    (sub_plain / "a.txt").write_text("orig plain\n", encoding="utf-8")
    (demo / "root.txt").write_text("orig root\n", encoding="utf-8")

    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub_bracket / "a.txt")), "before edit")
    (sub_bracket / "a.txt").write_text("changed bracket\n", encoding="utf-8")
    (sub_plain / "a.txt").write_text("changed plain\n", encoding="utf-8")
    (demo / "root.txt").write_text("changed root\n", encoding="utf-8")

    target = mgr.list_checkpoints(str(sub_bracket))[0]["hash"]
    diff = mgr.diff(str(sub_bracket), target)
    assert diff["success"] is True
    assert "sub[1]/a.txt" in diff["stat"]
    assert "sub1/a.txt" not in diff["stat"] and "root.txt" not in diff["stat"]

    # Empty ledger (no record_agent_write) falls back to full checkout scoped to sub[1] only
    res = mgr.restore(str(sub_bracket), target, safe=True)
    assert res["success"] is True
    assert (sub_bracket / "a.txt").read_text(encoding="utf-8") == "orig bracket\n"
    assert (sub_plain / "a.txt").read_text(encoding="utf-8") == "changed plain\n"
    assert (demo / "root.txt").read_text(encoding="utf-8") == "changed root\n"


def test_nested_repo_outside_subfolder_does_not_block_subfolder_rollback(tmp_path, monkeypatch):
    """A nested git repository outside demo/sub/ must not block /rollback from demo/sub/,
    while a nested repo inside demo/sub/ still blocks it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    vendor = demo / "vendor"
    vendor.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=vendor, check=True)
    (vendor / "lib.py").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "lib.py"], cwd=vendor, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"],
        cwd=vendor,
        check=True,
    )

    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("second\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))

    target = mgr.list_checkpoints(str(sub))[0]["hash"]
    # Whole-tree rollback from demo/ is still blocked by vendor
    blocked_root = mgr.restore(str(demo), target, safe=True)
    assert blocked_root["success"] is False and blocked_root.get("nested_repositories") == ["vendor"]

    # Subfolder rollback from demo/sub/ succeeds because vendor is outside sub/
    res = mgr.restore(str(sub), target, safe=True)
    assert res["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"


def test_subfolder_created_after_checkpoint_handles_full_and_safe_restore(tmp_path, monkeypatch):
    """When demo/sub/ did not exist at the checkpoint: safe=False returns a clean error without
    touching demo/notes.txt; safe=True deletes an agent-created file inside demo/sub/."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo = tmp_path / "demo_newsub"
    demo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=demo, check=True)
    (demo / "notes.txt").write_text("orig root\n", encoding="utf-8")

    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(str(demo), "initial") is True
    target = mgr.list_checkpoints(str(demo))[0]["hash"]

    new_sub = demo / "newsub"
    new_sub.mkdir()
    created = new_sub / "created.txt"
    created.write_text("agent new\n", encoding="utf-8")
    mgr.record_agent_write(str(created))
    (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

    full_res = mgr.restore(str(new_sub), target, safe=False)
    assert full_res["success"] is False and "newsub" in full_res["error"]
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"

    safe_res = mgr.restore(str(new_sub), target, safe=True)
    assert safe_res["success"] is True
    assert not created.exists()
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"


def test_tui_gateway_sidecar_rollback_rpcs_work_from_subfolder(tmp_path, monkeypatch):
    """Sidecar TUI gateway rollback.list / rollback.diff / rollback.restore work when session
    cwd is a project subfolder, without touching edits outside the subfolder."""
    from tui_gateway import server

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("second\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))
    (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

    sid = "subfolder-sid"
    server._sessions[sid] = {
        "agent": types.SimpleNamespace(_checkpoint_mgr=mgr),
        "session_key": "",
        "history": [
            {"role": "user", "content": "patch memo", "timestamp": time.time() + 1},
            {"role": "assistant", "content": "done", "timestamp": time.time() + 2},
        ],
        "history_lock": threading.Lock(),
        "history_version": 0,
        "running": False,
        "attached_images": [],
        "image_counter": 0,
        "cols": 80,
        "cwd": str(sub),
        "profile_home": str(home),
    }
    try:
        listed = server.handle_request({"id": "1", "method": "rollback.list", "params": {"session_id": sid}})
        assert listed["result"]["enabled"] is True
        assert len(listed["result"]["checkpoints"]) == 1

        diff = server.handle_request(
            {"id": "2", "method": "rollback.diff", "params": {"session_id": sid, "hash": "1"}}
        )
        assert "sub/memo.txt" in diff["result"]["stat"]
        assert "notes.txt" not in diff["result"]["stat"]

        restored = server.handle_request(
            {"id": "3", "method": "rollback.restore", "params": {"session_id": sid, "hash": "1"}}
        )
        assert restored["result"]["success"] is True
        assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
        assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"
    finally:
        server._sessions.pop(sid, None)


@pytest.mark.platforms("linux")
def test_shared_gateway_desktop_rollback_works_from_subfolder(tmp_path):
    """End-to-end Desktop / shared-gateway session_tui_ops rollback.list, rollback.diff,
    rollback.session_diff, and rollback.restore when a chat opens in demo/sub/."""
    from tests.gateway.fixtures.local_recovery_probe import rpc, websocket
    from tests.gateway.test_session_busy_controls import owner
    from tests.gateway.test_session_tui_ops import _agent_write, _checkpoint, _git_rpc

    with owner(tmp_path) as (home, _peer, desc):
        demo = tmp_path / "demo_gw"
        sub = demo / "sub"
        sub.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=demo, check=True)
        (sub / "memo.txt").write_text("first\n", encoding="utf-8")
        (demo / "notes.txt").write_text("root original\n", encoding="utf-8")

        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, "session.create", request_id="sub-rb", source="tui",
                                 toolsets=[], cwd=str(sub), checkpoints=True))["result"]["session_id"]
                # File tool saves under demo/
                await asyncio.to_thread(_checkpoint, home, demo, "before patch")
                await asyncio.to_thread(_agent_write, home, sub / "memo.txt", "second\n")
                (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

                listed = (await _git_rpc(ws, "rollback.list", session_id=sid))["result"]
                assert listed["enabled"] is True and len(listed["checkpoints"]) == 1, listed

                diff = (await _git_rpc(ws, "rollback.diff", session_id=sid, hash="1"))["result"]
                assert "sub/memo.txt" in diff["stat"] and "notes.txt" not in diff["stat"], diff

                sdiff = (await _git_rpc(ws, "rollback.session_diff", session_id=sid))["result"]
                assert sdiff["success"] is True and "sub/memo.txt" in sdiff["stat"], sdiff
                assert "notes.txt" not in sdiff["stat"], sdiff

                restored = (await _git_rpc(ws, "rollback.restore", session_id=sid, hash="1"))["result"]
                assert restored["success"] is True, restored
                assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
                assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"

        asyncio.run(probe())


def test_subfolder_rollback_when_only_outside_file_changed_refuses_and_keeps_chat_turn(
    tmp_path, monkeypatch
):
    """When a chat in demo/sub runs /rollback 1 and the agent only edited demo/notes.txt
    (outside demo/sub), restore() must fail cleanly across plain, --all, empty-ledger, and
    user-edited-in-sub variants, and surfaces must never rewind the chat turn."""
    from tui_gateway import server

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(demo / "notes.txt")), "before patch")
    (demo / "notes.txt").write_text("agent edited outside sub\n", encoding="utf-8")

    history = [
        {"role": "user", "content": "edit outside", "timestamp": time.time() + 1},
        {"role": "assistant", "content": "done", "timestamp": time.time() + 2},
    ]
    sid = "outside-only-sid"
    server._sessions[sid] = {
        "agent": types.SimpleNamespace(_checkpoint_mgr=mgr),
        "session_key": "",
        "history": list(history),
        "history_lock": threading.Lock(),
        "history_version": 0,
        "running": False,
        "attached_images": [],
        "image_counter": 0,
        "cols": 80,
        "cwd": str(sub),
        "profile_home": str(home),
    }
    try:
        # Variant (b): empty ledger (no record_agent_write yet)
        empty_ledger = server.handle_request(
            {"id": "0", "method": "rollback.restore", "params": {"session_id": sid, "hash": "1"}}
        )["result"]
        assert empty_ledger["success"] is False and "sub" in empty_ledger["error"]
        assert "history_removed" not in empty_ledger
        assert server._sessions[sid]["history"] == history

        # Record the outside agent write so ledger is non-empty
        mgr.record_agent_write(str(demo / "notes.txt"))

        # Variant (plain): safe=True, nothing changed in sub
        plain = server.handle_request(
            {"id": "1", "method": "rollback.restore", "params": {"session_id": sid, "hash": "1"}}
        )["result"]
        assert plain["success"] is False
        assert "user-edited" not in plain["error"].lower()
        assert "sub" in plain["error"]
        assert "history_removed" not in plain
        assert server._sessions[sid]["history"] == history

        # Variant (a): --all (safe=False) when nothing changed in sub
        forced = server.handle_request(
            {"id": "2", "method": "rollback.restore", "params": {"session_id": sid, "hash": "1", "all": True}}
        )["result"]
        assert forced["success"] is False and "sub" in forced["error"]
        assert "history_removed" not in forced
        assert server._sessions[sid]["history"] == history

        # Variant (c): user hand-edited sub/mine.txt while agent only edited demo/notes.txt
        (sub / "mine.txt").write_text("USER HAND EDIT\n", encoding="utf-8")
        user_only = server.handle_request(
            {"id": "3", "method": "rollback.restore", "params": {"session_id": sid, "hash": "1"}}
        )["result"]
        assert user_only["success"] is False
        assert user_only.get("skipped_user_edits") == ["sub/mine.txt"]
        assert "history_removed" not in user_only
        assert server._sessions[sid]["history"] == history
        assert (sub / "mine.txt").read_text(encoding="utf-8") == "USER HAND EDIT\n"
        assert (demo / "notes.txt").read_text(encoding="utf-8") == "agent edited outside sub\n"
    finally:
        server._sessions.pop(sid, None)


@pytest.mark.parametrize("magic_dir", [":!x", ":^x", ":(exclude)x", ":(top)"])
def test_subfolder_named_like_git_pathspec_magic_never_overwrites_outside_files(
    tmp_path, monkeypatch, magic_dir
):
    """A subfolder whose name starts with git pathspec magic (e.g. ':!x', ':^x', ':(exclude)x')
    must never be parsed as an exclude spec during file-scoped or glob restore."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo = tmp_path / "demo_magic"
    sub = demo / magic_dir
    sub.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=demo, check=True)
    (sub / "memo.txt").write_text("first\n", encoding="utf-8")
    (sub / "extra.txt").write_text("extra1\n", encoding="utf-8")
    (demo / "other.txt").write_text("root orig\n", encoding="utf-8")

    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    target = mgr.list_checkpoints(str(sub))[0]["hash"]

    # Literal file restore inside magic-named subfolder
    (sub / "memo.txt").write_text("edited\n", encoding="utf-8")
    (demo / "other.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")
    r1 = mgr.restore(str(sub), target, file_path="memo.txt")
    assert r1["success"] is True, r1
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (demo / "other.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"

    # Glob restore inside magic-named subfolder
    (sub / "memo.txt").write_text("edited2\n", encoding="utf-8")
    (sub / "extra.txt").write_text("extra2\n", encoding="utf-8")
    r2 = mgr.restore(str(sub), target, file_path="*.txt")
    assert r2["success"] is True, r2
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (sub / "extra.txt").read_text(encoding="utf-8") == "extra1\n"
    assert (demo / "other.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"


@pytest.mark.parametrize(
    "magic_spec", [":(top)notes.txt", ":/notes.txt", ":!memo.txt", ":(glob)*", ":(icase)MEMO.TXT"]
)
def test_subfolder_file_restore_refuses_git_pathspec_magic_clearly(
    tmp_path, monkeypatch, magic_spec
):
    """Git pathspec magic in file_path is refused with a clear message from a subfolder."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    target = mgr.list_checkpoints(str(sub))[0]["hash"]
    (sub / "memo.txt").write_text("edited\n", encoding="utf-8")
    (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

    res = mgr.restore(str(sub), target, file_path=magic_spec)
    assert res["success"] is False
    assert "pathspec magic" in res["error"].lower()
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "edited\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"


def test_bracket_subfolder_and_bracket_filename_restores_exact_file_only(tmp_path, monkeypatch):
    """T7: in folder s[1], restoring literal file a[1].txt must restore a[1].txt and never
    overwrite sibling a1.txt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo = tmp_path / "demo_bracket_file"
    sub = demo / "s[1]"
    sub.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=demo, check=True)
    (sub / "a[1].txt").write_text("bracket orig\n", encoding="utf-8")
    (sub / "a1.txt").write_text("plain orig\n", encoding="utf-8")

    mgr = CheckpointManager(enabled=True)
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "a[1].txt")), "before edit")
    target = mgr.list_checkpoints(str(sub))[0]["hash"]

    (sub / "a[1].txt").write_text("bracket changed\n", encoding="utf-8")
    (sub / "a1.txt").write_text("USER A1 EDIT\n", encoding="utf-8")
    res = mgr.restore(str(sub), target, file_path="a[1].txt")
    assert res["success"] is True, res
    assert (sub / "a[1].txt").read_text(encoding="utf-8") == "bracket orig\n"
    assert (sub / "a1.txt").read_text(encoding="utf-8") == "USER A1 EDIT\n"


def test_patch_then_destructive_terminal_in_subfolder_merges_both_stores_and_preserves_gitignore_protection(
    tmp_path, monkeypatch
):
    """Dual-store reader (T1/T2/T8 + Case A/D): destructive terminal checkpoints stay at cwd (so
    demo/.gitignore'd files and same-turn mid-turn states remain recoverable like main), while
    /rollback, diff, session_diff, and restore from demo/sub see both stores newest-first without
    duplicating entries in list_all_checkpoints()."""
    from agent.tool_executor import _ToolCallRef, _begin_tool_execution

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    (demo / ".gitignore").write_text("*.db\n", encoding="utf-8")
    (sub / "data.db").write_text("precious db\n", encoding="utf-8")
    mgr = CheckpointManager(enabled=True)
    agent = types.SimpleNamespace(
        quiet_mode=True,
        verbose_logging=False,
        tool_progress_callback=None,
        tool_start_callback=None,
        _checkpoint_mgr=mgr,
        _current_tool=None,
        _touch_activity=lambda *_: None,
        log_prefix_chars=100,
    )

    # Same turn (T8): file edit in demo/sub -> checkpoint under demo/, then destructive terminal rm
    # in demo/sub -> checkpoint under demo/sub (captures data.db despite demo/.gitignore!).
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("second\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))

    _begin_tool_execution(
        agent,
        _ToolCallRef("terminal", {"command": "rm memo.txt data.db", "workdir": str(sub)}, "t1", "c1", []),
        None,
    )
    (sub / "memo.txt").unlink()
    (sub / "data.db").unlink()
    (demo / "notes.txt").write_text("USER ROOT EDIT\n", encoding="utf-8")

    # /rollback from demo/sub sees BOTH checkpoints newest-first (terminal #1, patch #2)
    cps = mgr.list_checkpoints(str(sub))
    reasons = [c["reason"] for c in cps]
    assert len(cps) == 2
    assert reasons[0].startswith("before terminal: rm memo.txt data.db")
    assert reasons[1] == "before patch"

    # undo_changed_files deduplicates across both stores relative to cwd (no ["memo.txt", "sub/memo.txt"])
    assert undo_changed_files(mgr, str(sub), time.time() - 60.0, task_id=None) == ["data.db", "memo.txt"]

    # list_all_checkpoints() does not duplicate demo/'s checkpoint
    all_hashes = [c["hash"] for c in mgr.list_all_checkpoints()]
    assert len(all_hashes) == len(set(all_hashes)) == 2

    # Restoring checkpoint #1 (terminal store in sub) recovers both patched memo.txt and gitignored data.db
    r_term = mgr.restore(str(sub), cps[0]["hash"], safe=True)
    assert r_term["success"] is True, r_term
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "second\n"
    assert (sub / "data.db").read_text(encoding="utf-8") == "precious db\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"

    # Restoring checkpoint #2 (project store in demo) brings back pre-patch "first" and keeps demo/notes.txt
    r_patch = mgr.restore(str(sub), cps[1]["hash"], safe=True)
    assert r_patch["success"] is True, r_patch
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "USER ROOT EDIT\n"


def test_ancestor_checkpoints_never_evict_subfolder_own_checkpoint_from_merged_list(
    tmp_path, monkeypatch
):
    """U1/U10: newer ancestor checkpoints beyond max_snapshots must never push the subfolder's
    own terminal checkpoint off list_checkpoints(sub) or list_all_checkpoints(), and restoring
    that own-store checkpoint still treats an empty subfolder ledger as ledger_empty."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True, max_snapshots=3)

    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(sub), "before terminal: rm memo.txt") is True
    (sub / "memo.txt").unlink()

    for i in range(4):
        mgr.new_turn()
        assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(demo / "notes.txt")), f"edit {i}")
        (demo / "notes.txt").write_text(f"agent {i}\n", encoding="utf-8")
        mgr.record_agent_write(str(demo / "notes.txt"))

    sub_list = mgr.list_checkpoints(str(sub))
    term_entry = next((c for c in sub_list if c["reason"] == "before terminal: rm memo.txt"), None)
    assert term_entry is not None, [c["reason"] for c in sub_list]
    assert any(c["hash"] == term_entry["hash"] for c in mgr.list_all_checkpoints())

    # Restoring sub's own terminal checkpoint works even though demo/'s ledger is non-empty
    res = mgr.restore(str(sub), term_entry["hash"], safe=True)
    assert res["success"] is True, res
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "agent 3\n"


def test_safe_restore_merges_ledgers_across_subfolder_registration_boundary(tmp_path, monkeypatch):
    """U2: patch (demo ledger), terminal (registers sub), patch (sub ledger) — plain safe
    rollback from sub to the first demo checkpoint recognizes the later agent write while
    still preserving an actual user hand-edit."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)

    mgr.new_turn()
    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch 1")
    (sub / "memo.txt").write_text("v2\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))

    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(sub), "before terminal: rm tmp.txt") is True

    mgr.new_turn()
    mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch 2")
    (sub / "memo.txt").write_text("v3\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))

    oldest = mgr.list_checkpoints(str(sub))[-1]["hash"]
    res = mgr.restore(str(sub), oldest, safe=True)
    assert res["success"] is True, res
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"

    # A real user hand-edit after the agent's second write is still preserved
    (sub / "memo.txt").write_text("USER HAND EDIT\n", encoding="utf-8")
    res_user = mgr.restore(str(sub), oldest, safe=True)
    assert res_user["success"] is False
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "USER HAND EDIT\n"


def test_subfolder_full_restore_proceeds_when_preflight_staging_fails(tmp_path, monkeypatch):
    """U9: a transient git add -A failure during check_subfolder_full_restore must not
    falsely refuse a real --all restore from a subfolder as 'no changes'."""
    from agent.checkpoints import manager as cm

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)

    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("v2\n", encoding="utf-8")
    target = mgr.list_checkpoints(str(sub))[0]["hash"]

    real_run_git = cm._run_git
    monkeypatch.setattr(
        cm,
        "_run_git",
        lambda args, *a, **k: (False, "", "simulated timeout")
        if args and "add" in args
        else real_run_git(args, *a, **k),
    )
    res = mgr.restore(str(sub), target, safe=False)
    assert res["success"] is True, res
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"


def test_mixed_turn_subfolder_restore_reverts_sub_and_leaves_outside_edit_alone(
    tmp_path, monkeypatch
):
    """When one turn edits both inside demo/sub and outside in demo/, restoring from demo/sub
    reverts demo/sub/memo.txt and intentionally leaves demo/notes.txt untouched."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    mgr = CheckpointManager(enabled=True)

    assert mgr.ensure_checkpoint(mgr.get_working_dir_for_path(str(sub / "memo.txt")), "before patch")
    (sub / "memo.txt").write_text("sub agent edit\n", encoding="utf-8")
    mgr.record_agent_write(str(sub / "memo.txt"))
    (demo / "notes.txt").write_text("root agent edit\n", encoding="utf-8")
    mgr.record_agent_write(str(demo / "notes.txt"))

    target = mgr.list_checkpoints(str(sub))[0]["hash"]
    res = mgr.restore(str(sub), target, safe=True)
    assert res["success"] is True, res
    assert res.get("restored_files") == ["sub/memo.txt"]
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (demo / "notes.txt").read_text(encoding="utf-8") == "root agent edit\n"


def test_pruned_project_hash_refused_in_multi_scope_subfolder_never_writes_root_into_sub(
    tmp_path, monkeypatch
):
    """V2/V3: when a subfolder has both its own store and an ancestor project store, a stale
    commit hash pruned from the ancestor ref (or from an unrelated project) must be refused by
    both restore() and diff() rather than falling back to sub as the worktree and writing
    demo/'s files into demo/sub/."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    demo, sub = _make_project(tmp_path)
    (demo / "memo.txt").write_text("ROOT MEMO\n", encoding="utf-8")
    mgr = CheckpointManager(enabled=True, max_snapshots=2)

    # Register both sub and demo stores, and capture the oldest demo checkpoint hash
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(sub), "terminal t0") is True
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(demo), "patch p0") is True
    stale_hash = next(c["hash"] for c in mgr.list_checkpoints(str(sub)) if c["reason"] == "patch p0")

    # Two newer demo checkpoints prune patch p0 from demo's ref (max_snapshots=2)
    for i in range(1, 3):
        mgr.new_turn()
        (demo / "notes.txt").write_text(f"later {i}\n", encoding="utf-8")
        assert mgr.ensure_checkpoint(str(demo), f"patch p{i}") is True

    (sub / "memo.txt").write_text("current sub\n", encoding="utf-8")

    # Plain, --all, file-scoped restore, and diff all refuse without corrupting sub/
    for kwargs in ({"safe": True}, {"safe": False}, {"file_path": "memo.txt"}):
        res = mgr.restore(str(sub), stale_hash, **kwargs)
        assert res["success"] is False, (kwargs, res)
        assert "no longer in this folder" in res["error"].lower()
        assert (sub / "memo.txt").read_text(encoding="utf-8") == "current sub\n"
        assert not (sub / "notes.txt").exists()
        assert not (sub / "sub").exists()

    diff_res = mgr.diff(str(sub), stale_hash)
    assert diff_res["success"] is False
    assert "no longer in this folder" in diff_res["error"].lower()




