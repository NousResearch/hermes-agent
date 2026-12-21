"""One invocation includes later ordinary opens; inspection is bounded per open."""

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from test_0_23_2 import migration as later_migration
from test_damage import apply
from test_state_open import execute

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes import registry


def test_stale_inline(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    assert execute(root) == [False]
    with closing(sqlite3.connect(root / "state.db")) as db:
        db.executescript("""DROP TABLE messages_fts; DROP TABLE messages_fts_trigram;
        DROP VIEW messages_fts_src; DROP VIEW messages_fts_trigram_src;
        INSERT INTO state_meta VALUES('fts_stale','1');
        CREATE VIRTUAL TABLE messages_fts USING fts5(content);""")
    assert execute(root) == [False]
    with closing(sqlite3.connect(root / "state.db")) as db:
        assert db.execute("select count(*) from messages_fts_trigram").fetchone() == (0,)
        assert not db.execute("select 1 from state_meta where key='fts_stale'").fetchone()
    assert execute(root) == [True]


def test_unstamped_and_base_failure(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    with closing(sqlite3.connect(root / "state.db")) as db:
        db.execute("create table other(x)")
    assert all(o.message.startswith("Q04:") for o in apply(root).owed)
    with closing(sqlite3.connect(root / "state.db")) as db:
        assert db.execute("select version from schema_version").fetchone() == (33,)
        assert db.execute("select * from other").fetchall() == []
    other = tmp_path / "bad"
    other.mkdir()
    with closing(sqlite3.connect(other / "state.db")) as db:
        db.execute("create table sessions(id primary key,source,started_at,title)")
    assert [o.kind for o in apply(other).owed if not o.message.startswith("Q04:")] == ["damaged"]
    with closing(sqlite3.connect(other / "state.db")) as db:
        assert "parent_session_id" not in {r[1] for r in db.execute("pragma table_info(sessions)")}


# Tightening a sidecar's mode is work only where the filesystem has POSIX modes.
posix_modes = pytest.mark.skipif(not harness.compare_modes(), reason="no POSIX modes on this filesystem")


@posix_modes
@pytest.mark.parametrize("also_schema", [False, True])
@pytest.mark.parametrize("suffix", ["-wal", "-shm"])
def test_sidecar_only(tmp_path: Path, suffix: str, also_schema: bool) -> None:
    root = tmp_path / "home"
    root.mkdir()
    assert execute(root) == [False]
    sidecar = root / ("state.db" + suffix)
    if also_schema:
        with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
            db.execute("update schema_version set version=32")
    sidecar.touch(mode=0o644)
    sidecar.chmod(0o644)
    assert execute(root) == [False]
    assert not sidecar.exists() or sidecar.stat().st_mode & 0o777 == 0o600
    assert execute(root) == [True]


@posix_modes
@pytest.mark.parametrize("bad", ["-wal", "-shm"])
@pytest.mark.parametrize("target", ["0.23.1", "0.23.2"])
def test_one_inspection(tmp_path: Path, bad: str, target: str) -> None:
    root = tmp_path / "home"
    root.mkdir()
    if target == "0.23.1":
        assert execute(root) == [False]
    else:
        assert execute(root, later_migration()) == [False]
    ctx = Mock(spec=StepContext, target=target)
    ctx.held = frozenset()
    ctx.evidence.later_than.return_value = False
    home = ctx.home = Mock(spec=HomeView)
    home.id = "root"
    home.location.return_value = str(root / "state.db")
    home.read_prefix.return_value = b"SQLite format 3\0xx\x02\x02"
    home.info.side_effect = lambda key, **kwargs: Mock(
        kind="file", mode=0o644 if key.endswith(bad) else 0o600
    )
    home.is_file.side_effect = lambda key: key == "cache/schema_columns.json"

    def read(key):
        assert key == "cache/schema_columns.json"
        return (root / key).read_bytes()

    home.read_bytes.side_effect = read
    step = next(s for s in registry.steps(target) if s.id == "state-open")
    with closing(sqlite3.connect(root / "state.db")) as db:
        home.store_reader.return_value = db
        assert step.needed(ctx)
        home.store_reader.assert_called_once_with("state.db")
        # v0.23.1:hermes_state_dbfile.py:619-631,636-652 probes 100 bytes, not just the
        # magic or the journal-mode bytes. One read supplies all three checks.
        home.read_prefix.assert_called_once_with("state.db", 100)
        # Each family member is inspected without following its leaf link; order and repetition
        # of these metadata reads are not part of the contract.
        family = [c for c in home.info.call_args_list if c.args[0].startswith("state.db")]
        assert {c.args[0] for c in family} == {"state.db" + s for s in ("", "-wal", "-shm")}
        assert all(c.kwargs == {"follow_symlinks": False} for c in family)
