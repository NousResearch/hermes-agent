"""A TUI/Desktop branch child sends the bytes its parent already sends.

Without a stored prompt the child's first turn rebuilds (a fresh workspace probe), so the warm
cache the copied transcript buys is lost at byte 0 whenever the repo moved since session start.
"""

from __future__ import annotations

from pathlib import Path


def test_persist_branch_copies_the_parent_system_prompt(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "parent", "desktop", model="test-model")
        db.sessions.update_system_prompt("parent", "PARENT PROMPT\n\nWorkspace snapshot: session start")
        server._persist_branch(db, "child", "parent", "Branch", [{"role": "user", "content": "hello"}],
                               source="desktop", cwd=str(tmp_path), profile_name="default",
                               model="test-model")
        # A parent with no stored prompt yields a child with none — never a phantom empty string.
        seed_session(db, "bare", "desktop", model="test-model")
        server._persist_branch(db, "bare-child", "bare", "Branch 2", [{"role": "user", "content": "hi"}],
                               source="desktop", cwd=str(tmp_path), profile_name="default",
                               model="test-model")

    with open_persistence(profile_scope(home=home)) as db:
        assert db.sessions.get("child").system_prompt == "PARENT PROMPT\n\nWorkspace snapshot: session start"
        assert db.sessions.get("bare-child").system_prompt is None


def test_branch_while_running_copies_through_the_last_completed_answer():
    """HADESK-1042: a live turn is not copied. The legacy sidecar branch rolls its history back to
    the last completed assistant reply, matching the canonical branch boundary."""
    from tui_gateway.methods_session_branch import _completed_turn_prefix

    history = [
        {"role": "user", "content": "question one"},
        {"role": "assistant", "content": "answer one"},
        {"role": "user", "content": "question while running"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "partial result", "tool_call_id": "c1"},
    ]
    assert [message["content"] for message in _completed_turn_prefix(history)] == [
        "question one", "answer one"]
    # A first turn still streaming has no completed reply to copy.
    assert _completed_turn_prefix([{"role": "user", "content": "question one"}]) == []
