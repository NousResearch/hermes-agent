"""projects.merge_preview / projects.merge / projects.unmerge through the real gateway handlers and
the real chat store: the preview writes nothing, the merged project's chats show under the target
in projects.tree, and undo puts every chat back where it was."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tui_gateway import server


def _call(method, params=None):
    resp = server._methods[method](1, params or {})
    assert "error" not in resp, resp.get("error")
    return resp["result"]


def _seed_chat(home: Path, session_id: str, cwd: Path, project_id: str | None) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli", cwd=str(cwd), title=session_id)
        seed_messages(db, session_id, {"role": "user", "content": "hello"})
    if project_id:  # what the sidebar's "Move to project" stores on the row
        with contextlib.closing(sqlite3.connect(home / "state.db")) as conn:
            conn.execute("UPDATE sessions SET project_id = ? WHERE id = ?", (project_id, session_id))
            conn.commit()


@contextlib.contextmanager
def _serving(home: Path):
    from persistence_assembly import open_persistence, profile_scope

    token = set_hermes_home_override(home)
    prev = server._db, server._db_error, server._hermes_home
    server._hermes_home = home
    server._db = open_persistence(profile_scope(home=home), eager=True)
    server._db_error = None
    try:
        yield
    finally:
        server._db.close()
        server._db, server._db_error, server._hermes_home = prev
        reset_hermes_home_override(token)


def _owner(tree: dict, session_id: str) -> str | None:
    for project in tree["projects"]:
        if any(s["id"] == session_id for s in project.get("previewSessions") or ()):
            return project["id"]
    return None


def test_merge_preview_merge_and_undo_through_the_gateway(tmp_path, monkeypatch):
    monkeypatch.setattr("tui_gateway.git_probe.resolve", lambda _path: None)
    home = tmp_path / "home"
    home.mkdir()
    shared, a_dir, b_dir, misc = (tmp_path / n for n in ("shared", "a", "b", "misc"))
    for d in (shared, a_dir, b_dir, misc):
        d.mkdir()
    with _serving(home):
        a = _call("projects.create", {"name": "Research", "folders": [str(a_dir), str(shared)],
                                      "description": "Cite every source."})["project"]["id"]
        b = _call("projects.create", {"name": "Agent", "folders": [str(b_dir), str(shared)],
                                      "description": "Ship small PRs."})["project"]["id"]
        _seed_chat(home, "filed-a", misc, a)
        _seed_chat(home, "filed-b", misc, b)
        listing = _call("projects.list")

        preview = _call("projects.merge_preview", {"source": a, "target": b})
        assert [c["field"] for c in preview["plan"]["conflicts"]] == ["description"]
        assert {(m["id"], m["before"], m["after"]) for m in preview["memberships"]} == {
            ("filed-a", a, b), ("filed-b", b, b)}
        assert _call("projects.list") == listing

        refused = server._methods["projects.merge"](1, {"source": a, "target": b})
        assert "description" in refused["error"]["message"]
        assert _call("projects.list") == listing

        _call("projects.merge", {"source": a, "target": b, "keep": {"description": "target"}})
        merged = _call("projects.tree", {"preview_limit": 10})
        assert (_owner(merged, "filed-a"), _owner(merged, "filed-b")) == (b, b)

        assert _call("projects.unmerge", {"id": a}) == listing
        restored = _call("projects.tree", {"preview_limit": 10})
        assert (_owner(restored, "filed-a"), _owner(restored, "filed-b")) == (a, b)
