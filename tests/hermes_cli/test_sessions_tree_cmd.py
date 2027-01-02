"""``hermes sessions tree [id]``: the non-python entry on a temp HERMES_HOME store, through the real command path
(``cmd_sessions`` opens the store exactly as the CLI does): a three-level tree with labels and summaries, the tree
reached from a grandchild, a session with no tree printing itself, and an unknown id."""

from argparse import Namespace
import re

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionOrder, SessionQuery, SessionWindow
from persistence_assembly import open_persistence, profile_scope

ROOT, LONE = "root-session", "lone-session"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.chdir(tmp_path)
    return root


def _seed(root) -> None:
    db = open_persistence(profile_scope(home=root))
    try:
        for name in (ROOT, LONE):
            db.sessions.create(NewSession(session_id=SessionId(name), source="cli", model="test-model", system_prompt="the prompt"))
            db.messages.append_batch(SessionId(name), [
                NewMessage(role="user", content=f"prompt {name}", timestamp=1.0),
                NewMessage(role="assistant", content="reply", timestamp=1.5),
            ])
    finally:
        db.close()


def _run(session_id=None):
    from hermes_cli.sessions_cmd import cmd_sessions
    return cmd_sessions(Namespace(sessions_action="tree", session_id=session_id)) or 0


def _fork(root, session_id, **flags):
    from hermes_cli.sessions_cmd import cmd_sessions
    opts = dict(sessions_action="fork", session_id=session_id, after_turn=None, through_row=None, title=None, label=None, summary=None)
    opts.update(flags)
    assert cmd_sessions(Namespace(**opts)) == 0


def _child_id(root, parent) -> str:
    db = open_persistence(profile_scope(home=root))
    try:
        rows = db.sessions.list_sessions(__import__("persistence.conversation.sessions", fromlist=["SessionQuery"]).SessionQuery(
            order=__import__("persistence.conversation.sessions", fromlist=["SessionOrder"]).SessionOrder.LAST_ACTIVE, include_children=True),
            __import__("persistence.conversation.sessions", fromlist=["SessionWindow"]).SessionWindow(limit=50))
        return str(next(e.session.session_id for e in rows if e.session.parent_session_id == SessionId(parent)))
    finally:
        db.close()


def test_three_level_tree_with_labels_and_summaries_from_the_grandchild(home, capsys):
    _seed(home)
    _fork(home, ROOT, label="config audit", summary="the config audit branch")
    child = _child_id(home, ROOT)
    _fork(home, child, label="retry", summary="")
    grandchild = _child_id(home, child)
    capsys.readouterr()                                    # the forks' own output is not the tree's
    assert _run(grandchild) == 0                          # the root is found by walking up from the grandchild
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].startswith(ROOT) and "[config audit]" not in lines[0]
    assert any(line.startswith("    " + child) and "[config audit]" in line for line in lines), out
    assert any(line.startswith("        " + grandchild) and "[retry]" in line for line in lines), out
    assert "summary: the config audit branch" in out
    assert ROOT in lines[0] and LONE not in out           # only the asked tree
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", lines[0])   # a timestamp per row


def test_a_session_with_no_tree_prints_itself(home, capsys):
    _seed(home)
    assert _run(LONE) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith(LONE) and "(2 messages)" in out


def test_unknown_id_exits_1_with_the_reason(home, capsys):
    _seed(home)
    assert _run("missing-session") == 1
    assert "No session" in capsys.readouterr().out


def test_an_archived_intermediate_child_appears_between_the_root_and_its_grandchild(home, capsys):
    _seed(home)
    _fork(home, ROOT, label="config audit")
    child = _child_id(home, ROOT)
    _fork(home, child, label="retry")
    grandchild = _child_id(home, child)
    db = open_persistence(profile_scope(home=home))
    db.sessions.set_archived(SessionId(child), True, notify=False)
    db.close()
    capsys.readouterr()
    assert _run(grandchild) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if not line.strip().startswith("summary:")]
    assert lines[0].startswith(ROOT)
    assert lines[1].startswith("    " + child) and lines[1].endswith(" (archived)")   # the archived middle, in place
    assert lines[2].startswith("        " + grandchild) and "(archived)" not in lines[2]


def test_a_named_tree_target_on_a_fresh_profile_exits_1(tmp_path, monkeypatch, capsys):
    root = tmp_path / "fresh"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.chdir(tmp_path)
    assert _run("missing-session") == 1                             # F11: a named target is not "the empty store"
    assert "No session" in capsys.readouterr().out


def test_a_target_less_tree_on_a_fresh_profile_prints_the_empty_store(tmp_path, monkeypatch, capsys):
    root = tmp_path / "fresh"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.chdir(tmp_path)
    assert _run() == 0                                              # no target: the empty store, exit 0
    capsys.readouterr()


def _seed_seven(home):
    """The root plus six children (seven sessions in the listing); the positions come from the listing itself."""
    _seed(home)
    db = open_persistence(profile_scope(home=home))
    for n in range(6):
        db.sessions.create(NewSession(session_id=SessionId(f"paged-{n}"), source="cli", model="m", system_prompt="p",
                                      parent_session_id=SessionId(ROOT)))
    db.close()
    db = open_persistence(profile_scope(home=home))
    rows = db.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True), SessionWindow(limit=50))
    db.close()
    return [str(e.session.session_id) for e in rows]


def _keys_and_id_column(home):
    import sqlite3
    conn = sqlite3.connect(next(home.glob("*.db")), timeout=30)
    id_column = next(r[1] for r in conn.execute("PRAGMA table_info(sessions)") if r[1] == "id")
    keys = [r[0] for r in conn.execute("SELECT COALESCE(last_activity_at, started_at) FROM sessions")]
    conn.close()
    return id_column, min(keys), max(keys)


def _rendered_ids(run):
    return [line.split()[0] for line in run.splitlines() if line.strip() and not line.strip().startswith("summary:")]


@pytest.mark.parametrize("path", ["cli", "writer"])
@pytest.mark.parametrize("shape", ["read-session-to-tail", "unread-session-to-top"])
def test_tree_renders_every_session_once_when_the_order_moves_between_pages(home, monkeypatch, capsys, path, shape):
    """F05 (d0025): with a two-row page, a second connection moving a session's activity key between page 1 and
    page 2, in the two skipping shapes (an already-read session to the tail; the first unread session to the top),
    on both the CLI path and the writer-handle path: every one of the seven ids renders exactly once."""
    import sqlite3
    import hermes_cli.sessions_cmd as cmd
    listed = _seed_seven(home)                                   # the lone session from _seed is the eighth row
    assert len(listed) == 8 and ROOT in listed and LONE in listed
    ids = [i for i in listed if i != LONE]                       # the root's tree: the root and its six children
    assert len(ids) == 7
    id_column, low, high = _keys_and_id_column(home)
    victim = listed[1] if shape == "read-session-to-tail" else listed[2]
    value = low - 1000 if shape == "read-session-to-tail" else high + 1000
    assert victim != ROOT
    monkeypatch.setattr(cmd, "_TREE_PAGE_SIZE", 2)
    repo_type = type(open_persistence(profile_scope(home=home)).sessions)
    original = repo_type.list_sessions
    pages = []

    def bumping(self, query, window):
        rows = original(self, query, window)
        pages.append([str(e.session.session_id) for e in rows])
        if len(pages) == 1:                                       # after page 1 (offset 0) returned
            other = sqlite3.connect(next(home.glob("*.db")), timeout=30)
            other.execute(f"UPDATE sessions SET last_activity_at=? WHERE {id_column}=?", (value, victim))
            other.commit()
            other.close()
        return rows
    monkeypatch.setattr(repo_type, "list_sessions", bumping)
    if path == "cli":
        rc = _run(ROOT)
    else:
        from argparse import Namespace
        db = open_persistence(profile_scope(home=home))
        with __import__("contextlib").redirect_stdout(__import__("io").StringIO()) as buffer:
            rc = cmd._cmd_tree(Namespace(sessions_action="tree", session_id=ROOT), persistence=db) or 0
        db.close()
        print(buffer.getvalue())
    out = capsys.readouterr().out
    rendered = _rendered_ids(out)
    assert rc == 0, out
    assert sorted(rendered) == sorted(ids), {"path": path, "shape": shape, "victim": victim, "pages": pages}
