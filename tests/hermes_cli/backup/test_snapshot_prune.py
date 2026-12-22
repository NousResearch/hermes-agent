"""Quick-snapshot retention when a database is over the size cap."""
import sqlite3

import pytest

from hermes_cli.backup import create_quick_snapshot


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model: test\n")
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("CREATE TABLE t (x)")
    return home


def _snapshot(home, label, cap=None):
    return create_quick_snapshot(label=label, hermes_home=home, keep=1, max_file_size=cap)


def test_oversized_db_keeps_only_newest_snapshot_and_newest_db_copy(home):
    cap = (home / "state.db").stat().st_size - 1
    _snapshot(home, "a")
    with_db = _snapshot(home, "b")
    _snapshot(home, "c", cap)
    newest = _snapshot(home, "d", cap)

    left = sorted(p.name for p in (home / "state-snapshots").iterdir())
    assert left == sorted([with_db, newest])
    assert (home / "state-snapshots" / with_db / "state.db").is_file()


def test_failed_db_copy_prunes_but_keeps_last_good_copy(home, monkeypatch):
    with_db = _snapshot(home, "a")
    monkeypatch.setattr("hermes_cli.backup._snapshot_db", lambda src, dst: False)
    _snapshot(home, "b")
    newest = _snapshot(home, "c")

    assert sorted(p.name for p in (home / "state-snapshots").iterdir()) == sorted([with_db, newest])


def test_db_never_captured_still_prunes_to_keep(home):
    cap = (home / "state.db").stat().st_size - 1
    _snapshot(home, "a", cap)
    newest = _snapshot(home, "b", cap)

    assert [p.name for p in (home / "state-snapshots").iterdir()] == [newest]


def test_configured_cap(monkeypatch):
    from hermes_cli import update_cmd_maint as maint

    for raw, expected in ((None, 1 << 30), (4096, 4 << 30), (0, None), ("junk", 1 << 30), (-1, 1 << 30)):
        cfg = {} if raw is None else {"snapshot_max_file_size_mb": raw}
        monkeypatch.setattr(maint, "_load_updates_cfg", lambda cfg=cfg: cfg)
        assert maint._snapshot_max_file_size() == expected, raw
