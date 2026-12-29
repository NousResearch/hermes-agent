"""``hermes sessions`` lists the conversations you resume, not the automation around them.

A cron tick writes a ``local-<sha>`` row every run (most stay empty), and a compacted thread's
title can live on a middle segment of its lineage (and a root that rotated before its first flush is
empty while its tip is not). The list must show each human lineage once, as the tip you resume,
under its title, ranked by its last message; bare ``hermes sessions`` off a terminal prints that
same list.
"""

import io
import sqlite3
import time
from argparse import Namespace

import pytest

from hermes_cli import sessions_cmd


@pytest.fixture
def home(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    msg = {"role": "user", "content": "hi"}
    with open_persistence(profile_scope(home=tmp_path)) as store:
        for i in range(5):  # newest-started rows: empty cron ticks
            seed_session(store, f"local-cron{i}", "cron")
        seed_session(store, "local-root", "local")
        seed_messages(store, "local-root", msg)
        store.sessions.end("local-root", "compression")
        seed_session(store, "mid", "local", parent_session_id="local-root", title="Fix sessions UX")
        seed_messages(store, "mid", msg)
        store.sessions.end("mid", "compression")
        seed_session(store, "tip", "local", parent_session_id="mid")
        seed_messages(store, "tip", msg)
        seed_session(store, "sub", "subagent", parent_session_id="tip", title="Subagent: task")
        seed_messages(store, "sub", msg)
        seed_session(store, "old-cli", "cli", title="Old chat")
        seed_messages(store, "old-cli", msg)
        seed_session(store, "local-empty", "local", end_reason="compression")  # rotated before any flush
        seed_session(store, "saved-tip", "local", parent_session_id="local-empty", title="Saved thread")
        seed_messages(store, "saved-tip", msg)
        seed_session(store, "tool-run", "tool")
        seed_messages(store, "tool-run", msg)
        store.sessions.set_pinned("local-cron0", True)
    now = time.time()
    db = sqlite3.connect(tmp_path / "state.db")
    # started_at says the cron ticks are newest; the last message says the lineage tip is.
    for sid, started, last in [("local-root", now - 9000, now - 8900), ("mid", now - 8000, now - 7900),
                               ("tip", now - 7000, now - 60), ("sub", now - 50, now - 10),
                               ("old-cli", now - 6000, now - 5000), ("local-empty", now - 4500, None),
                               ("saved-tip", now - 4000, now - 3000), ("tool-run", now - 40, now - 20)]:
        db.execute("UPDATE sessions SET started_at=?, last_activity_at=NULL WHERE id=?", (started, sid))
        db.execute("UPDATE messages SET timestamp=? WHERE session_id=?", (last, sid))
    db.execute("UPDATE sessions SET started_at=? WHERE source='cron'", (now - 30,))
    db.commit()
    db.close()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _rows(out):
    return [line.split() for line in out.splitlines()[2:] if line.strip()]


def _parse_sessions(argv):
    import argparse
    from hermes_cli.subcommands.sessions import build_sessions_parser

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_sessions_parser(subparsers, cmd_sessions=sessions_cmd.cmd_sessions)
    return parser.parse_args(["sessions", *argv])


def test_list_shows_lineage_tips_with_inherited_titles_not_cron(home, capsys):
    from persistence_assembly import open_persistence_reader
    with open_persistence_reader(home / "state.db") as store:
        sessions_cmd._cmd_list(Namespace(limit=4, source=None, workspace=None), persistence=store)
        rows = _rows(capsys.readouterr().out)
        # No cron tick, tool run, subagent or closed segment; the empty root still lists as its tip.
        assert [r[-1] for r in rows] == ["tip", "saved-tip", "old-cli"]
        assert rows[0][:3] == ["Fix", "sessions", "UX"]  # the middle segment's title, on the tip
        sessions_cmd._cmd_list(Namespace(limit=50, source=None, workspace=None, all=True), persistence=store)
        listed = {r[-1] for r in _rows(capsys.readouterr().out)}
        assert {"tool-run", "local-cron1"} <= listed  # --all is every source, tool included
        sessions_cmd._cmd_pinned(Namespace(source=None, json=True), persistence=store)
        assert "local-cron0" in capsys.readouterr().out  # a pin outlives the automated-source filter


def test_exclude_source_respects_defaults_all_source_and_local_surfaces(home, capsys):
    """Real ``build_sessions_parser`` + persistence listing: repeated exclusions stack on
    the automated-source defaults, pair with ``--all`` and ``--source``, and exclude local rows
    by creating surface so ``--exclude-source cli`` cleanly inverts ``--source cli``."""
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    msg = {"role": "user", "content": "hi"}
    with open_persistence(profile_scope(home=home)) as store:
        for sid, src, title in [
            ("tg-chat", "telegram", "Telegram chat"),
            ("dc-chat", "discord", "Discord chat"),
            ("local-cli", "local", "Local CLI chat"),
            ("local-desk", "local", "Local Desktop chat"),
            ("webhook-run", "webhook", "Webhook run"),
        ]:
            seed_session(store, sid, src, title=title)
            seed_messages(store, sid, msg)
        raw_holder(store)._execute_write(lambda conn: (
            conn.execute("UPDATE sessions SET created_source='cli' WHERE id='local-cli'"),
            conn.execute("UPDATE sessions SET created_source='desktop' WHERE id='local-desk'"),
        ))

    with open_persistence_reader(home / "state.db") as store:
        def listed_ids(argv):
            sessions_cmd._cmd_list(_parse_sessions(["list", "--limit", "50", *argv]), persistence=store)
            out = capsys.readouterr().out
            if "No sessions found." in out:
                return set()
            return {r[-1] for r in _rows(out)}

        # Repeated --exclude-source hides named platforms + local-created cli while keeping defaults hidden.
        ids = listed_ids(["--exclude-source", "telegram", "--exclude-source", "cli"])
        assert {"dc-chat", "local-desk", "tip", "saved-tip"} <= ids
        assert not ({"tg-chat", "old-cli", "local-cli", "tool-run", "webhook-run", "local-cron1"} & ids)

        # --all brings back automated and empty rows except what --exclude-source hides.
        all_no_cron = listed_ids(["--all", "--exclude-source", "cron", "--exclude-source", "telegram"])
        assert {"tool-run", "webhook-run", "dc-chat", "old-cli", "local-cli"} <= all_no_cron
        assert not ({"local-cron1", "tg-chat"} & all_no_cron)

        # --exclude-source cli cleanly inverts --source cli (both direct and local-created).
        assert {"old-cli", "local-cli"} == listed_ids(["--source", "cli"])
        assert listed_ids(["--source", "cli", "--exclude-source", "cli"]) == set()
        # --source local with --exclude-source cli keeps other local surfaces and unlabelled local rows.
        local_non_cli = listed_ids(["--source", "local", "--exclude-source", "cli"])
        assert {"local-desk", "tip", "saved-tip"} <= local_non_cli
        assert "local-cli" not in local_non_cli


def test_bare_sessions_off_a_terminal_prints_the_list(home, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO())  # not a terminal
    sessions_cmd.cmd_sessions(Namespace(sessions_action=None))
    assert [r[-1] for r in _rows(capsys.readouterr().out)] == ["tip", "saved-tip", "old-cli"]


def test_deep_untitled_lineages_list_under_sqlite_variable_limit(home, capsys, monkeypatch):
    """Six 180-deep untitled chains put 1080 ancestors in the tip-title lookup; a build whose
    variable limit is the historical 999 must still list them (one IN per ``_id_chunks`` batch)."""
    from persistence.sqlite import _holder
    from persistence_assembly import open_persistence_reader
    db = sqlite3.connect(home / "state.db")
    now = time.time()
    for c in range(6):
        ids = [f"deep{c}-{i:03d}" for i in range(181)]
        for i, sid in enumerate(ids):
            db.execute("INSERT INTO sessions (id, source, parent_session_id, started_at, end_reason, message_count)"
                       " VALUES (?, 'local', ?, ?, ?, 1)",
                       (sid, ids[i - 1] if i else None, now - 2000 + i, None if i == 180 else "compression"))
    db.commit()
    db.close()
    connect = _holder._connect_tracked_db

    def low_limit(*a, **k):
        conn = connect(*a, **k)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        return conn
    monkeypatch.setattr(_holder, "_connect_tracked_db", low_limit)
    with open_persistence_reader(home / "state.db") as store:
        sessions_cmd._cmd_list(Namespace(limit=20, source=None, workspace=None), persistence=store)
    assert {f"deep{c}-180" for c in range(6)} <= {r[-1] for r in _rows(capsys.readouterr().out)}
