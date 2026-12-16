import sqlite3
from contextlib import closing
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.notepad_open import BINDING, VARIANTS
from hermes_upgrade.passes.notepad_open_memory import KEY

PASS = "notepad-open"


def apply(root: Path, before: str, after: str, *, expected_owed=()):
    machine = replace(Machine.current(), sqlite_version=(3, 54, 1), managed_file=lambda _: None)
    binding = replace(BINDING, machine=machine)
    registry = Registry(plan.PLANS, plan.PASSES, {PASS: binding}, VARIANTS)
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(
        installation,
        [Migration(before, after, registry.steps(after))],
        reporter=reporter,
        evidence=detect(installation),
    )
    assert tuple((o.kind, o.message) for o in result.owed) == expected_owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


@pytest.mark.parametrize("before,after", list(pairwise(RELEASES)))
def test_absent(tmp_path, before, after):
    assert apply(tmp_path, before, after) == [True]
    assert not (tmp_path / "cron").exists()


@pytest.mark.parametrize(
    "lineage,before,after",
    [p for t in RELEASES[1:] for p in harness.pass_pairs(PASS, t)],
)
def test_golden(tmp_path, lineage, before, after):
    root = harness.stage(lineage, before, tmp_path)
    assert all(apply(root, before, after))
    # All carried reference notepads already have the declaration; a new reference store
    # reflects note traffic, not this pass.
    owned = []
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(
        root, lineage, before, owned=[*owned, harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
    )
    stores = list(root.rglob("notepad.db"))
    images = [image(p) for p in stores]
    assert all(apply(root, before, after))
    assert images == [image(p) for p in stores]


def test_existing_blank_is_initialized(tmp_path, monkeypatch):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o640)

    connect = sqlite3.connect
    trace = []

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(trace.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    assert apply(tmp_path, "0.20.0", "0.20.1") == [False]
    assert "PRAGMA busy_timeout=5000" in trace  # v2026.8.13:cron/notepad.py:50
    assert path.stat().st_mode & 0o777 == 0o640
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert list(db.iterdump()) == oracle_dump()
        db.execute("INSERT INTO cron_notepad VALUES ('job','key','value','yesterday')")
    saved = image(path)
    assert apply(tmp_path, "0.20.0", "0.20.1") == [True]
    assert image(path) == saved


# v2026.8.13:cron/notepad.py:53-59 and v1.0.2:cron/notepad.py:50-56.
DDL = """CREATE TABLE IF NOT EXISTS cron_notepad (
             job_id TEXT NOT NULL,
             key TEXT NOT NULL,
             value TEXT NOT NULL,
             updated_at TEXT NOT NULL,
             PRIMARY KEY (job_id, key)
           )"""


def oracle_dump():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(DDL)
        return list(db.iterdump())


def image(path):
    st = path.stat()
    return path.read_bytes(), st.st_ino, st.st_mode, st.st_mtime_ns


@pytest.mark.parametrize("mode", [0o400, 0o444])
def test_readonly_notepad_uses_declared_private_copy(tmp_path, mode):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(mode)
    assert any(d.id == "J23" for variant in VARIANTS for d in variant.deviations)
    assert apply(tmp_path, "0.20.0", "0.20.1") == [False]
    with closing(sqlite3.connect(path)) as db:
        assert list(db.iterdump()) == oracle_dump()
    assert path.stat().st_mode & 0o777 == mode


@pytest.mark.parametrize("corrupt", [False, True])
def test_notepad_input_failure_keeps_store(tmp_path, corrupt):
    path = tmp_path / KEY
    path.parent.mkdir()
    if corrupt:
        path.write_bytes(b"not a SQLite store")
    else:
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE foreign_notes(x)")
            db.execute("CREATE INDEX cron_notepad ON foreign_notes(x)")
    before = image(path)
    with closing(sqlite3.connect(path)) as db, pytest.raises(sqlite3.DatabaseError):
        db.execute(DDL)
    action = "read" if corrupt else "declare"
    owed = (("damaged", f"notepad-open: {KEY}: SQLite could not {action} the notepad schema"),)
    assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=owed) == [False]
    assert image(path) == before


def test_notepad_stage_failure_is_fatal_with_cause(tmp_path, monkeypatch):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    before = image(path)
    cause = OSError("private stage failed")

    def fail_stage(*_):
        raise cause

    monkeypatch.setattr(View, "store", fail_stage)
    with pytest.raises(MigrationRolledBackError) as error:
        apply(tmp_path, "1.0.1", "1.0.2")
    assert error.value.__cause__ is cause
    assert image(path) == before


@pytest.mark.xfail(
    strict=True, raises=MigrationRolledBackError, reason="await engine foreign-key verification rework",
)
def test_notepad_declaration_with_dangling_fk_child_matches_tag(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE child(j TEXT REFERENCES cron_notepad(job_id))")
        db.execute("INSERT INTO child VALUES ('j')")
    before = image(path)
    with closing(sqlite3.connect(":memory:", autocommit=True)) as oracle:
        oracle.deserialize(before[0])
        oracle.execute(DDL)
        expected = fk_case_image(oracle)
    try:
        assert apply(tmp_path, "1.0.1", "1.0.2") == [False]
    except MigrationRolledBackError as exc:
        assert "foreign key mismatch" in str(exc.__cause__)
        assert image(path) == before
        raise
    with closing(sqlite3.connect(path)) as db:
        assert fk_case_image(db) == expected


def fk_case_image(db):
    return (
        db.execute("SELECT name,sql FROM sqlite_schema ORDER BY name").fetchall(),
        db.execute("SELECT * FROM child").fetchall(),
        db.execute("SELECT * FROM cron_notepad").fetchall(),
    )
