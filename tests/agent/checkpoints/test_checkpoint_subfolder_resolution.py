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

    # undo_changed_files is scoped to demo/sub/ (omits demo/notes.txt)
    undo_files = undo_changed_files(mgr, str(sub), start, task_id=None)
    assert undo_files == ["sub/memo.txt"]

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

    # Glob stays inside demo/sub/ and never touches demo/notes.txt
    (sub / "memo.txt").write_text("g1\n", encoding="utf-8")
    (sub / "extra.txt").write_text("g2\n", encoding="utf-8")
    r3 = mgr.restore(str(sub), target, file_path="*.txt")
    assert r3["success"] is True
    assert (sub / "memo.txt").read_text(encoding="utf-8") == "first\n"
    assert (sub / "extra.txt").read_text(encoding="utf-8") == "extra orig\n"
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
