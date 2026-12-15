"""Project-only recall: a project opted into it is a two-way recall boundary for ``session_search``.

Two projects hold conflicting facts about the same client. A session filed in either one reads only
its own project's history, and every session outside both (no project, a chat filed in the project
before it opted in) reads neither, through every search shape: discovery, title match, read,
search-in-session, scroll and browse. A delegated child judges by the session that spawned it.
"""

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import projects_db
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search

FACTS = {"alpha": "the client codename is zephyr-alpha", "beta": "the client codename is zephyr-beta",
         "out": "the client codename is zephyr-outside", "early": "the client codename is zephyr-early"}


def _file(home: Path, sid: str, project_id: str | None, started_at: float) -> None:
    """Seed the row's project membership and start time (Desktop writes both at session create)."""
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("UPDATE sessions SET project_id = ?, started_at = ? WHERE id = ?", (project_id, started_at, sid))


@pytest.fixture
def recall_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with projects_db.connect_closing() as conn:
        pa = projects_db.create_project(conn, name="Alpha")
        pb = projects_db.create_project(conn, name="Beta")
        since = projects_db.set_recall_only(conn, pa, True)
        projects_db.set_recall_only(conn, pb, True)
    ids = {}
    with open_persistence(profile_scope(home=home)) as db:
        for name, fact in FACTS.items():
            sid = f"s_{name}"
            seed_session(db, sid, "cli", title=f"{name} zephyr")
            ids[name] = seed_messages(db, sid, {"role": "user", "content": fact},
                                      {"role": "assistant", "content": f"noted: {fact}"})
            db.sessions.end(sid, "user_exit")
        for sid in ("s_alpha_now", "s_beta_now", "s_out_now"):
            seed_session(db, sid, "cli")
        seed_session(db, "s_alpha_child", "subagent", parent_session_id="s_alpha_now")
    for sid, project, started in (("s_alpha", pa, since + 5), ("s_beta", pb, since + 5), ("s_out", None, since + 5),
                                  ("s_early", pa, since - 60), ("s_alpha_now", pa, since + 9),
                                  ("s_beta_now", pb, since + 9), ("s_out_now", None, since + 9)):
        _file(home, sid, project, started)
    return home, ids


def _call(home: Path, current: str, **kwargs) -> dict:
    with open_persistence(profile_scope(home=home)) as db:
        return json.loads(session_search(persistence=db, current_session_id=current, **kwargs))


def _seen(result: dict) -> set[str]:
    text = json.dumps(result)
    return {name for name, fact in FACTS.items() if fact in text}


@pytest.mark.parametrize("current,own", [("s_alpha_now", {"alpha"}), ("s_beta_now", {"beta"}),
                                         ("s_alpha_child", {"alpha"}), ("s_out_now", {"out", "early"})])
def test_every_recall_shape_stays_on_the_callers_side(recall_home, current, own):
    home, _ = recall_home
    discovered = _call(home, current, query="zephyr OR codename", limit=10)
    assert _seen(discovered) == own, discovered
    browse = _call(home, current, limit=10)
    browsed = {r["session_id"] for r in browse["results"]}
    assert {f"s_{n}" for n in own} <= browsed and not {f"s_{n}" for n in set(FACTS) - own} & browsed, browse
    for name in FACTS:
        read = _call(home, current, session_id=f"s_{name}")
        inside = _call(home, current, session_id=f"s_{name}", query="codename")
        if name in own:
            assert _seen(read) == {name} and _seen(inside) == {name}, (name, read, inside)
        else:
            assert read["success"] is False and _seen(read) == set() == _seen(inside), (name, read, inside)


def test_scroll_cannot_cross_the_boundary(recall_home):
    home, ids = recall_home
    crossed = _call(home, "s_alpha_now", session_id="s_beta", around_message_id=ids["beta"][0])
    assert crossed["success"] is False and _seen(crossed) == set()
    # Naming an own session with a foreign anchor must not rebind into the foreign transcript either.
    rebound = _call(home, "s_alpha_now", session_id="s_alpha", around_message_id=ids["out"][0])
    assert _seen(rebound) <= {"alpha"}
    assert _seen(_call(home, "s_beta_now", session_id="s_beta", around_message_id=ids["beta"][0])) == {"beta"}


def test_shared_project_keeps_profile_wide_recall(recall_home):
    home, _ = recall_home
    with projects_db.connect_closing() as conn:
        for proj in projects_db.list_projects(conn):
            projects_db.set_recall_only(conn, proj.id, False)
    assert _seen(_call(home, "s_out_now", query="zephyr OR codename", limit=10)) == set(FACTS)


def test_carried_and_delegated_sessions_keep_their_conversations_side(recall_home):
    """A protected chat's delegated transcript stays inside; a pre-opt-in chat's /branch or compression child
    stays outside even though it was published after the opt-in with the project copied."""
    home, _ = recall_home
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "s_alpha_deleg", "subagent", parent_session_id="s_alpha")
        seed_messages(db, "s_alpha_deleg", {"role": "assistant", "content": "delegated: client is zephyr-deleg"})
        seed_session(db, "s_early_branch", "cli", parent_session_id="s_early")
        seed_messages(db, "s_early_branch", {"role": "user", "content": "carried: client is zephyr-carried"})
    with sqlite3.connect(home / "state.db") as conn:
        since = conn.execute("SELECT started_at FROM sessions WHERE id = 's_alpha'").fetchone()[0] - 5
        project = conn.execute("SELECT project_id FROM sessions WHERE id = 's_early'").fetchone()[0]
    _file(home, "s_early_branch", project, since + 20)
    for current, deleg, carried in (("s_out_now", False, True), ("s_alpha_now", True, False)):
        for sid, word, allowed in (("s_alpha_deleg", "zephyr-deleg", deleg), ("s_early_branch", "zephyr-carried", carried)):
            read = _call(home, current, session_id=sid)
            assert (word in json.dumps(read)) is allowed, (current, sid, read)
        found = json.dumps(_call(home, current, query="carried", limit=10))
        assert ("zephyr-carried" in found) is carried, (current, found)


def test_browse_is_scoped_before_its_limit(recall_home):
    """Hundreds of newer chats on the other side of the boundary do not push an inside chat's older history off
    the browse page."""
    home, _ = recall_home
    with sqlite3.connect(home / "state.db") as conn:
        since = conn.execute("SELECT started_at FROM sessions WHERE id = 's_alpha'").fetchone()[0] - 5
    with open_persistence(profile_scope(home=home)) as db:
        for i in range(260):
            seed_session(db, f"s_crowd_{i}", "cli", title=f"crowd {i}")
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("UPDATE sessions SET started_at = ?, last_activity_at = ? WHERE id LIKE 's_crowd_%'",
                     (since + 1000, since + 1000))
    browsed = {r["session_id"] for r in _call(home, "s_alpha_now", limit=10)["results"]}
    assert "s_alpha" in browsed and not any(s.startswith("s_crowd_") for s in browsed), browsed


def test_unreadable_projects_store_fails_only_the_recall(recall_home, monkeypatch):
    """A worker naming a profile while its own projects store is unreadable gets a recall error back, not an
    exception that would end the turn."""
    home, _ = recall_home
    from tools import session_search_tool as sst
    monkeypatch.setattr(sst, "_resolve_profile_db", lambda profile, handles: handles.enter_context(
        open_persistence(profile_scope(home=home))))
    (home / "projects.db").write_bytes(b"this is not a database" * 64)
    worker_db = type("RuntimeStoreLike", (), {})()
    result = json.loads(session_search(db=worker_db, current_session_id="s_alpha_now", session_id="s_beta",
                                       profile="work"))
    assert result["success"] is False and _seen(result) == set(), result


def test_profile_selection_keeps_the_callers_boundary(recall_home, monkeypatch):
    """Naming the caller's own profile stays on the scoped path; a worker with no persistence handle that names
    another profile is still judged as inside its project and refused."""
    home, _ = recall_home
    from tools import session_search_tool as sst
    monkeypatch.setattr(sst.profiles_mod, "get_profile_dir", lambda name: home if name == "default" else home / "x" / name)
    monkeypatch.setattr(sst, "_resolve_profile_db", lambda profile, handles: handles.enter_context(
        open_persistence(profile_scope(home=sst.profiles_mod.get_profile_dir(profile)))))
    own = _call(home, "s_alpha_now", session_id="s_alpha", profile="default")
    assert _seen(own) == {"alpha"}, own
    (home / "x" / "work").mkdir(parents=True)
    with open_persistence(profile_scope(home=home / "x" / "work")) as other:
        seed_session(other, "w1", "cli")
        seed_messages(other, "w1", {"role": "user", "content": "work profile note"})
    worker_db = type("RuntimeStoreLike", (), {})()  # a managed worker's store: no db_path, no persistence handle
    refused = json.loads(session_search(db=worker_db, current_session_id="s_alpha_now", session_id="w1",
                                        profile="work"))
    assert refused["success"] is False and "work profile note" not in json.dumps(refused), refused
