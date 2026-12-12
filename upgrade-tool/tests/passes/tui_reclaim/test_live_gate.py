"""A durable lineage is not a request from a live TUI session."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.engine.runner import run
from hermes_upgrade.engine.txn import Context
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.tui_reclaim import NARROWING
from hermes_upgrade.passes.tui_reclaim_memory import chain_sql, descendants


@pytest.mark.parametrize("target", ["0.23.1", "0.23.6", "1.0.2"])
def test_offline_collision_preserves_both_cursors_twice(tmp_path, target):
    # v0.23.1:session_notifications.py:462-525 requires the actual live session.
    state, board = tmp_path / "state.db", tmp_path / "kanban.db"
    with closing(sqlite3.connect(state, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT,
                created_source TEXT, model_config TEXT, end_reason TEXT, ended_at REAL,
                last_activity_at REAL, started_at REAL, session_key TEXT);
            CREATE TABLE messages(session_id TEXT, timestamp REAL);
            CREATE INDEX idx_messages_session ON messages(session_id);
            INSERT INTO sessions VALUES('parent',NULL,'tui','tui','{}',NULL,NULL,1,1,'r'),
                ('child','parent','subagent','subagent','{"_delegate_from":"parent"}',NULL,NULL,2,2,'r');
        """)
    with closing(sqlite3.connect(board, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE kanban_notify_subs(task_id TEXT, platform TEXT, chat_id TEXT,
                thread_id TEXT, last_event_id INTEGER, PRIMARY KEY(task_id,platform,chat_id,thread_id));
            INSERT INTO kanban_notify_subs VALUES('card','tui','parent','',21),('card','tui','child','',3);
        """)
    before = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in (state, board)]
    installation = discover(tmp_path)
    step = next(s for s in registry.steps(target) if s.id == "tui-reclaim")
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, (step,))
    for _ in range(2):
        reporter = Mock(spec=api.Reporter)
        assert not run(installation, [migration], reporter=reporter, evidence=detect(installation)).owed
        assert [(p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in (state, board)] == before
        assert reporter.step_finished.call_args.kwargs["skipped"]


@pytest.mark.parametrize("case", [
    "lost", "old-tag", "worker-parent", "adopted-child", "outside", "local-pin", "ignored-pin",
    "activity", "not-compression", "board-wal", "state-wal", "cycle-ancestor", "cycle-child",
    "missing-parent", "old-only-broken-chain", "unreadable-registry",
])
def test_narrowing_notice_requires_positive_loss_of_tagged_reachability(tmp_path, monkeypatch, case):
    root = tmp_path / "installation"
    root.mkdir()
    state, board = root / "state.db", root / "kanban.db"
    if case == "outside":
        board = tmp_path / "external.db"
        (root / ".env").write_text(f"HERMES_KANBAN_DB={board}\n")
    if case in {"local-pin", "ignored-pin"}:
        (root / ".env").write_text(f"HERMES_KANBAN_DB={root / 'other.db'}\n")
        if case == "local-pin":
            board = root / 'other.db'
    with closing(sqlite3.connect(state, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT,
                created_source TEXT, model_config TEXT, end_reason TEXT, ended_at REAL,
                last_activity_at REAL, started_at REAL, session_key TEXT);
            CREATE TABLE messages(session_id TEXT, timestamp REAL);
            CREATE INDEX idx_messages_session ON messages(session_id);
            INSERT INTO sessions VALUES('root',NULL,'tui','tui','{}',NULL,NULL,1,1,'r'),
                ('adopted','root','tui','subagent',
                 '{"_delegate_from":"root","_chat_adopted":true}','compression',2,2,2,'r'),
                ('child','adopted','subagent','subagent','{}',NULL,NULL,3,3,'r');
        """)
        if case == "worker-parent":
            db.execute(
                "UPDATE sessions SET model_config=? WHERE id='adopted'", ('{"_delegate_from":"root"}',),
            )
        if case == "adopted-child":
            db.execute("UPDATE sessions SET model_config = '{\"_chat_adopted\":true}' WHERE id='child'")
        if case == "not-compression":
            db.execute("UPDATE sessions SET end_reason='reset' WHERE id='adopted'")
        if case == "activity":
            db.execute("INSERT INTO sessions VALUES('newer','adopted','tui','tui','{}',NULL,NULL,4,4,'r')")
            db.execute("INSERT INTO messages VALUES('child',10)")
        if case == "cycle-ancestor":
            db.execute("UPDATE sessions SET parent_session_id='child' WHERE id='root'")
            # The tagged walk visits a compression result even if it is also an original seed.
            assert descendants(db, "root", chain_sql()) == {"adopted", "child"}
        if case == "cycle-child":
            db.execute("UPDATE sessions SET end_reason='compression', ended_at=3 WHERE id='child'")
            db.execute("UPDATE sessions SET parent_session_id='child' WHERE id='adopted'")
        if case == "missing-parent":
            db.execute("UPDATE sessions SET parent_session_id='missing' WHERE id='root'")
        if case == "old-only-broken-chain":
            db.execute("""INSERT INTO sessions VALUES('stray','missing','subagent','subagent',
                '{"_delegate_from":"child"}',NULL,NULL,4,4,'r')""")
    with closing(sqlite3.connect(board, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE kanban_notify_subs(platform TEXT, chat_id TEXT);
            INSERT INTO kanban_notify_subs VALUES('TUI','child');
        """)
    installation = discover(root)
    evidence = detect(installation)
    if case in {"state-wal", "board-wal"}:
        unavailable = state if case == "state-wal" else board
        external = tmp_path / 'outside-wal'
        external.write_bytes(b'not safe to open')
        try:
            unavailable.with_name(unavailable.name + '-wal').symlink_to(external)
        except (OSError, NotImplementedError):
            pytest.skip('requires symlinks')
        read = View.store_reader

        def fenced(view, key):
            assert view.location(key) != str(unavailable)
            return read(view, key)

        monkeypatch.setattr(View, 'store_reader', fenced)
    before = board.read_bytes(), board.stat().st_ino, board.stat().st_mtime_ns
    target = "0.23.5" if case == "old-tag" else "1.0.2"
    if case != "unreadable-registry":
        with readonly_views(installation) as views:
            ctx = Context(views[0], views, "0.23.4", target, evidence, lambda *args: None, None)
            assert NARROWING.entries is not None
            expected = ["kanban.db"] if case in {"lost", "ignored-pin", "activity"} else []
            assert list(NARROWING.entries(ctx)) == expected
    if case in {"lost", "missing-parent", "old-only-broken-chain", "unreadable-registry"}:
        steps = tuple(s for s in registry.steps(target) if s.id == "tui-reclaim")
        notices = tuple(n for n in registry.notices(target) if n.id == "kanban-tui-reclaim-narrowed")
        migration = api.Migration("1.0.1", target, steps, notices=notices)
        report = Mock(spec=api.Reporter)
        if case == "unreadable-registry":
            from hermes_upgrade.passes.machine import Machine

            if not Machine.current().platform.posix_modes:
                pytest.skip("requires mode bits")
            directory = root / "kanban/boards"
            directory.mkdir(parents=True)
            read = View.info

            def info(view, key="", **kwargs):
                if key.startswith("kanban/boards/"):
                    raise PermissionError("registry is not searchable")
                return read(view, key, **kwargs)

            monkeypatch.setattr(View, "info", info)
            directory.chmod(0)
            try:
                owed = run(installation, [migration], reporter=report, evidence=evidence).owed
            finally:
                directory.chmod(0o700)
        else:
            owed = run(installation, [migration], reporter=report, evidence=evidence).owed
        assert report.step_finished.call_args.kwargs["skipped"]
        assert [o.message for o in owed] == ([
            "Some Kanban notifications may remain tied to an older TUI session. "
            "This release no longer reclaims those subscriptions when you resume the former chat. "
            "The upgrade left the subscriptions and their cursors unchanged."
        ] if case in {"lost", "unreadable-registry"} else [])
    assert (board.read_bytes(), board.stat().st_ino, board.stat().st_mtime_ns) == before
