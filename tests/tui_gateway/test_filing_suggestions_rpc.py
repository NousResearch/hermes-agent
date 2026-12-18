"""projects.filing_suggestions / projects.dismiss_filing_suggestion through the real gateway
handlers and chat store: suggestions come from titles only, a tie is flagged instead of picked,
filed and detached chats are left alone, dismissals persist, and nothing is moved."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import projects_db as pdb
from tests.tui_gateway.test_projects_merge_rpc import _call, _serving
from tui_gateway import server


def _seed(home: Path, session_id: str, title: str, cwd: Path, text: str, project_id: str | None = None) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli", cwd=str(cwd), title=title)
        seed_messages(db, session_id, {"role": "user", "content": text})
    if project_id is not None:
        with contextlib.closing(sqlite3.connect(home / "state.db")) as conn:
            conn.execute("UPDATE sessions SET project_id = ? WHERE id = ?", (project_id, session_id))
            conn.commit()


def _groups(tree: dict) -> dict[str, str]:
    return {s["id"]: p["id"] for p in tree["projects"] for s in p.get("previewSessions") or ()}


def test_filing_suggestions_are_title_only_flag_ties_and_remember_dismissals(tmp_path, monkeypatch):
    monkeypatch.setattr("tui_gateway.git_probe.resolve", lambda _path: None)
    home, misc = tmp_path / "home", tmp_path / "misc"
    home.mkdir()
    misc.mkdir()
    with _serving(home):
        agent = _call("projects.create", {"name": "Hermes Agent", "folders": [str(tmp_path / "hermes-agent")]})
        notes = _call("projects.create", {"name": "Research Notes", "folders": [str(tmp_path / "notes")]})
        agent_id, notes_id = agent["project"]["id"], notes["project"]["id"]
        _seed(home, "release", "Hermes release checklist", misc, "steps")
        _seed(home, "mixed", "Agent research reading list", misc, "links")
        # Confidential: its title names nothing, its transcript names both projects.
        _seed(home, "private", "Tax return 2026", misc, "Hermes Agent research notes, SSN 000-00-0000")
        _seed(home, "filed", "Hermes agent roadmap", misc, "plan", project_id=agent_id)
        _seed(home, "detached", "Hermes agent musings", misc, "x", project_id="")
        before = _groups(_call("projects.tree", {"preview_limit": 20}))

        rows = {r["id"]: r for r in _call("projects.filing_suggestions")["suggestions"]}
        assert set(rows) == {"release", "mixed"}
        assert [c["project_id"] for c in rows["release"]["candidates"]] == [agent_id]
        assert rows["release"]["ambiguous"] is False
        assert {c["project_id"] for c in rows["mixed"]["candidates"]} == {agent_id, notes_id}
        assert rows["mixed"]["ambiguous"] is True

        _call("projects.dismiss_filing_suggestion", {"session_id": "release", "project_id": agent_id})
        refused = server._methods["projects.dismiss_filing_suggestion"](
            1, {"session_id": "release", "project_id": "p_missing"})
        assert "error" in refused
        after = {r["id"] for r in _call("projects.filing_suggestions")["suggestions"]}
        assert after == {"mixed"}
        assert _groups(_call("projects.tree", {"preview_limit": 20})) == before

    # The dismissal lives in the profile's projects store, not in the serving process.
    with pdb.connect_closing(home / "projects.db") as conn:
        assert pdb.filing_dismissals(conn) == {("release", agent_id)}
        # Filing takes only what the user picked: a tie is settled by naming one of its candidates,
        # and one pick outside the review (the confidential chat) refuses the whole batch.
        from persistence_assembly import open_persistence_reader
        from tui_gateway.methods_projects import filing_choices
        with open_persistence_reader(home) as store:
            [choice] = filing_choices(pdb, conn, store, {"mixed": "research-notes"})
            assert (choice["session_id"], choice["project_id"]) == ("mixed", notes_id)
            assert choice["expected_revision"] == store.sessions.get("mixed").runtime_revision
            with pytest.raises(ValueError, match="private"):
                filing_choices(pdb, conn, store, {"mixed": notes_id, "private": agent_id})


def test_a_compressed_chat_is_filed_against_its_continuations_own_revision(tmp_path, monkeypatch):
    """The review lists a compressed chat under its continuation's id; the revision it pairs with
    that id must be the continuation's own, or filing it fails the mutation fence untouched."""
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tui_gateway.methods_projects import filing_choices

    monkeypatch.setattr("tui_gateway.git_probe.resolve", lambda _path: None)
    home, misc = tmp_path / "home", tmp_path / "misc"
    home.mkdir()
    misc.mkdir()
    with pdb.connect_closing(home / "projects.db") as conn:
        pdb.create_project(conn, name="Release Notes", folders=[str(tmp_path / "notes")])
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "root", "cli", cwd=str(misc), title="Release checklist")
        seed_messages(db, "root", {"role": "user", "content": "steps"})
        db.sessions.end("root", "compression")
        seed_session(db, "tip", "cli", cwd=str(misc), parent_session_id="root")
        seed_messages(db, "tip", {"role": "user", "content": "more"})
    with contextlib.closing(sqlite3.connect(home / "state.db")) as conn:  # publishing advanced the root
        conn.execute("UPDATE sessions SET runtime_revision = 3 WHERE id = 'root'")
        conn.commit()
    with pdb.connect_closing(home / "projects.db") as conn, open_persistence_reader(home) as store:
        [choice] = filing_choices(pdb, conn, store, {"tip": "release-notes"})
        assert choice["expected_revision"] == store.sessions.get("tip").runtime_revision == 0

        # A continuation imported later can have no membership even after a user
        # explicitly detached or filed the root. Neither choice is an invitation to file.
        for membership in ("", pdb.get_project(conn, "release-notes").id):
            with contextlib.closing(sqlite3.connect(home / "state.db")) as writer:
                writer.execute("UPDATE sessions SET project_id = ? WHERE id = 'root'", (membership,))
                writer.commit()
            assert store.sessions.get("tip").project_id is None
            with pytest.raises(ValueError, match="not an unfiled chat"):
                filing_choices(pdb, conn, store, {"tip": "release-notes"})
        with contextlib.closing(sqlite3.connect(home / "state.db")) as writer:
            writer.execute("UPDATE sessions SET project_id = NULL WHERE id = 'root'")
            writer.commit()

        # Interleave a real detach after the root SELECT but before the continuation SELECT.
        from persistence.sqlite.conversation._store import session_list
        project = session_list.project_compression_tips
        detached = []

        def detach_then_project(*args, **kwargs):
            with contextlib.closing(sqlite3.connect(home / "state.db")) as other:
                other.execute("UPDATE sessions SET project_id = '', runtime_revision = runtime_revision + 1 "
                              "WHERE id IN ('root', 'tip')")
                other.commit()
            detached.append(True)
            return project(*args, **kwargs)

        monkeypatch.setattr(session_list, "project_compression_tips", detach_then_project)
        with pytest.raises(ValueError):
            filing_choices(pdb, conn, store, {"tip": "release-notes"})
        assert detached and store.sessions.get("tip").project_id == ""


def test_suggestions_follow_the_conversation_and_compare_accents_by_meaning(tmp_path):
    from tui_gateway.project_tree import filing_suggestions

    cafe = {"id": "p_cafe", "name": "Caf\u00e9 menu", "slug": "cafe-menu", "folders": []}
    misc = str(tmp_path / "misc")
    sessions = [
        # Compressed after the dismissal: the listing names the continuation, the lineage keeps the old id.
        {"id": "chat-2", "_lineage_ids": ["chat-1", "chat-2"], "title": "Caf\u00e9 menu prices", "cwd": misc,
         "project_id": None, "started_at": 2},
        # Decomposed accent (as macOS file names spell it) still names the same word.
        {"id": "other", "title": "Cafe\u0301 opening hours", "cwd": misc, "project_id": None, "started_at": 1},
    ]
    rows = filing_suggestions([cafe], sessions, {("chat-1", "p_cafe")})
    assert [(r["id"], [c["project_id"] for c in r["candidates"]]) for r in rows] == [("other", ["p_cafe"])]


@pytest.mark.asyncio
async def test_filing_never_overwrites_a_move_made_after_the_review(tmp_path, monkeypatch):
    """The user detaches a chat right after the review listed it: filing the stale pick is refused by
    the mutation fence instead of overwriting the newer choice."""
    import asyncio
    import threading

    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session
    from persistence.core.errors import AuthorityRefusal
    from tests.fixtures.storage_seed import seed_messages
    from tests.gateway.test_session_project_membership import _authority_fixture
    from tui_gateway.methods_projects import filing_choices

    monkeypatch.setattr("tui_gateway.git_probe.resolve", lambda _path: None)
    store, runner = _authority_fixture(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    actor = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"}).actor
    persistence, home = authority.persistence, authority.persistence.scope.profile_dir
    (tmp_path / "misc").mkdir()
    with pdb.connect_closing(home / "projects.db") as conn:
        project = pdb.create_project(conn, name="Release Notes", folders=[str(tmp_path / "notes")])
    try:
        ref = create_local_session(
            authority, actor, {"request_id": "c1", "source": "gui", "cwd": str(tmp_path / "misc"), "model": "m",
                               "toolsets": []})
        sid = persistence.bindings.receipt(ref.session_id).entry["session_id"]
        persistence.sessions.set_title(sid, "Release checklist")
        seed_messages(persistence, sid, {"role": "user", "content": "steps"})

        listed, resume = threading.Event(), threading.Event()

        class _ListThenPause:
            def __getattr__(self, name):
                return getattr(persistence.sessions, name)

            def list_sessions(self, *args, **kwargs):
                rows = persistence.sessions.list_sessions(*args, **kwargs)
                listed.set()
                resume.wait(10)
                return rows

        class _Store:
            sessions = _ListThenPause()

        def pick():
            with pdb.connect_closing(home / "projects.db") as conn:
                return filing_choices(pdb, conn, _Store(), {sid: project})

        picking = asyncio.create_task(asyncio.to_thread(pick))
        assert await asyncio.to_thread(listed.wait, 10)
        await mutate_session(authority, actor, ref, {
            "session_id": ref.session_id, "request_id": "detach", "operation": "sidebar",
            "expected_revision": persistence.sessions.get(sid).runtime_revision,
            "payload": {"project_membership": {"state": "detached"}}})
        resume.set()
        [choice] = await picking

        with pytest.raises(AuthorityRefusal, match="revision_conflict"):
            await mutate_session(authority, actor, ref, {
                "session_id": ref.session_id, "request_id": "file", "operation": "sidebar",
                "expected_revision": choice["expected_revision"],
                "payload": {"project_membership": {"state": "assigned", "project_id": choice["project_id"]}}})
        assert persistence.sessions.get(sid).project_id == ""
    finally:
        store.close_all_db_handles()
