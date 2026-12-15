"""A carried native frontier is owed only where the target still uses it."""

from contextlib import closing
from pathlib import Path
from sqlite3 import connect
from unittest.mock import Mock

import harness
import pytest
from test_0_22_6 import _files, _previous, migration

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan

NATIVE_NOTICE = plan.NOTICES["state-fts-retired-tokenizer"][-1]


def _with_claim(root: Path, *, native: bool, high: str | None, progress: str | None = "4") -> None:
    with closing(connect(root / "state.db", autocommit=True)) as db:
        db.execute("INSERT INTO state_meta VALUES ('fts_cjk_rebuild_high_water',?)", (high,))
        if progress is not None:
            db.execute("INSERT INTO state_meta VALUES ('fts_cjk_rebuild_progress',?)", (progress,))
        if native:
            # Tagged native catalog (v0.23.0:hermes_state_fts.py:41-55) without loading it.
            db.executescript("""
                CREATE VIEW messages_fts_cjk_src AS SELECT * FROM messages WHERE role <> 'tool';
                CREATE VIRTUAL TABLE messages_fts_cjk USING fts5(
                    content,tool_name,tool_calls,content='messages_fts_cjk_src',content_rowid='id');
                PRAGMA writable_schema=ON;
                UPDATE sqlite_schema SET sql='CREATE VIRTUAL TABLE messages_fts_cjk USING fts5('
                    || 'content,tool_name,tool_calls,content=''messages_fts_cjk_src'',content_rowid=''id'','
                    || 'tokenize=''cjk_unicode61'')' WHERE name='messages_fts_cjk';
                PRAGMA writable_schema=RESET;
            """)


@pytest.mark.parametrize("native,high,owed", [
    (True, "8", True), (False, "8", False),
])
def test_carried_claim_notice_when_open_skips(
    tmp_path: Path, native: bool, high: str | None, owed: bool
) -> None:
    target = "0.23.0"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _with_claim(root, native=native, high=high)
    files = _files(root)
    install = discover(root)
    reporter = Mock(spec=Reporter)
    report = run(install, [migration(_previous(target), target)], reporter=reporter, evidence=detect(install))
    assert reporter.step_finished.call_args.kwargs["skipped"]
    assert _files(root) == files
    assert [entry.message for entry in report.owed] == ([NATIVE_NOTICE] if owed else [])


@pytest.mark.parametrize("target", ("0.22.6", "0.22.7", "0.23.0"))
@pytest.mark.parametrize(("high", "progress"), (("4", "bad"), ("bad", "0"), ("4", None), ("0", "0")))
def test_native_unfinishable_claim_reports_f06(tmp_path, target, high, progress):
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _with_claim(root, native=True, high=high, progress=progress)
    files = _files(root)
    install = discover(root)
    reporter = Mock(spec=Reporter)
    report = run(install, [migration(_previous(target), target)], reporter=reporter, evidence=detect(install))
    # state-fts.md:212,218: an unfinishable claim is damage, not advice to resume a viable claim.
    assert [(entry.kind, entry.message.split(":")[0]) for entry in report.owed] == [("damaged", "F06")]
    with closing(connect(root / "state.db")) as db:
        keys = dict(db.execute("SELECT key,value FROM state_meta WHERE key LIKE 'fts_cjk_%'"))
    expect = {"fts_cjk_rebuild_high_water": high}
    if progress is not None:
        expect["fts_cjk_rebuild_progress"] = progress
    assert keys == expect
    assert _files(root) == files


@pytest.mark.parametrize("target", ("0.22.6", "0.22.7", "0.23.0"))
def test_negative_native_progress_is_a_runnable_claim(tmp_path, target):
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _with_claim(root, native=True, high="4", progress="-1")
    before = _files(root)
    install = discover(root)
    report = run(install, [migration(_previous(target), target)], reporter=Mock(spec=Reporter),
                 evidence=detect(install))
    # v0.23.0:hermes_state_search.py:425-430,436-475 binds a signed lower
    # bound. Without the native tokenizer, preserve that runnable claim as F05.
    assert [entry.message for entry in report.owed] == [NATIVE_NOTICE]
    assert _files(root) == before


@pytest.mark.parametrize("stock_trigger", (False, True))
def test_foreign_cjk_table_is_not_a_viable_native_claim(tmp_path, stock_trigger):
    target = "0.23.0"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    _with_claim(root, native=False, high="4", progress="0")
    with closing(connect(root / "state.db", autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE messages_fts_cjk(payload TEXT);
            INSERT INTO messages_fts_cjk VALUES('foreign');
        """)
        if stock_trigger:
            db.execute("""CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages
                          BEGIN INSERT INTO messages_fts_cjk VALUES(new.content); END""")
    install = discover(root)
    report = run(install, [migration(_previous(target), target)], reporter=Mock(spec=Reporter),
                 evidence=detect(install))
    assert not report.owed
    with closing(connect(root / "state.db")) as db:
        assert db.execute("SELECT payload FROM messages_fts_cjk").fetchall() == [("foreign",)]
        trigger = db.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_fts_cjk_insert'").fetchone()
        assert trigger is None
        assert db.execute("SELECT value FROM state_meta WHERE key='fts_cjk_stale'").fetchall() == (
            [("1",)] if stock_trigger else []
        )


@pytest.mark.parametrize("inline", (True, False))
def test_scope_of_native_detachment_notice(tmp_path, inline):
    target = "0.23.0"
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    with closing(connect(root / "state.db", autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE messages_fts_cjk(content);
            CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages
            BEGIN INSERT INTO messages_fts_cjk VALUES (new.content); END;
        """)
        if inline:
            db.executescript("""
                DROP TABLE messages_fts;
                CREATE VIRTUAL TABLE messages_fts USING fts5(content);
                INSERT INTO state_meta VALUES
                    ('fts_cjk_rebuild_high_water','8'),('fts_cjk_rebuild_progress','4');
            """)
    install = discover(root)
    report = run(install, [migration(_previous(target), target)], reporter=Mock(spec=Reporter),
                 evidence=detect(install))
    assert [entry.message for entry in report.owed] == ([] if inline else [NATIVE_NOTICE])
    with closing(connect(root / "state.db")) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_fts_cjk_insert'").fetchall() == (
            [(1,)] if inline else []
        )
        assert db.execute("SELECT value FROM state_meta WHERE key='fts_cjk_stale'").fetchall() == (
            [] if inline else [("1",)]
        )


@pytest.mark.parametrize("target", ["0.23.1", "0.23.2", "0.23.3", "0.23.4", "0.23.5"])
def test_clean_native_retirement_does_not_report_old_claim(tmp_path: Path, target: str) -> None:
    before = _previous(target)
    root = harness.stage("fresh-0.23.0", before, tmp_path)
    _with_claim(root, native=False, high="8")
    with closing(connect(root / "state.db", autocommit=True)) as db:
        # A recoverable native shadow is readable without a registered tokenizer.
        db.execute("CREATE TABLE messages_fts_cjk_data(id INTEGER PRIMARY KEY, block BLOB)")
        db.execute("INSERT INTO messages_fts_cjk_data VALUES (1,x'1234')")
    install = discover(root)
    move = migration(before, target)
    assert all(notice.id != "state-fts-retired-tokenizer" for notice in move.notices)
    report = run(install, [move], reporter=Mock(spec=Reporter), evidence=detect(install))
    assert not report.owed
    with closing(connect(root / "state.db")) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_fts_cjk_data'").fetchone() is None
        # v0.23.1:hermes_state_fts.py:218-221,426 preserves the exact shadow name suffix and payload.
        assert db.execute("SELECT id,block FROM fts_v22_trash_messages_fts_cjk_data").fetchall() == [
            (1, b"\x12\x34"),
        ]
        assert db.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_cjk_%'").fetchall() == []
