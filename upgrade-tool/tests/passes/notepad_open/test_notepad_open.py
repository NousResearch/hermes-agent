import os
import sqlite3
import subprocess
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


def test_existing_blank_is_initialized(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o640)
    # The tagged busy_timeout (v2026.8.13:cron/notepad.py:50) is a connection setting with no
    # effect on the published image; only the image is the contract here.
    assert apply(tmp_path, "0.20.0", "0.20.1") == [False]
    if os.name != "nt":  # Windows keeps only the read-only attribute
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


REFUSED = ("damaged", f"notepad-open: {KEY}: stored permissions prevent opening for write")


def opener_refuses(path: Path) -> bool:
    # The tagged opener runs the CREATE on the actual path (v1.0.2:cron/notepad.py:36-57).
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute(DDL)
            db.execute("DROP TABLE cron_notepad")
    except sqlite3.OperationalError:
        return True
    return False


# J23 is retired (one rule for every store): no private-copy upgrade of a store the opener cannot write.
# On Windows the mode is the read-only attribute, refused through HomeView.opener_writable.
@pytest.mark.parametrize(("before", "after"), [("0.20.0", "0.20.1"), ("1.0.1", "1.0.2")])
@pytest.mark.parametrize("mode", [0o400, 0o444])
def test_unwritable_notepad_is_left_untouched_and_reported_once(tmp_path, mode, before, after):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(mode)
    assert not any(d.id == "J23" for variant in VARIANTS for d in variant.deviations)
    if not opener_refuses(path):
        pytest.skip("process can write a read-only file")
    original = image(path)
    assert apply(tmp_path, before, after, expected_owed=(REFUSED,)) == [False]
    assert image(path) == original
    assert sorted(p.name for p in path.parent.iterdir()) == ["notepad.db"]
    # Nothing was published, so a rerun reports the same store again and still leaves it alone.
    assert apply(tmp_path, before, after, expected_owed=(REFUSED,)) == [False]
    assert image(path) == original


def test_unwritable_notepad_with_declaration_is_not_reported(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.execute(DDL)
    path.chmod(0o400)
    original = image(path)
    assert apply(tmp_path, "1.0.1", "1.0.2") == [True]
    assert image(path) == original


def test_unwritable_damaged_notepad_keeps_q07_report(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.write_bytes(b"not a SQLite store")
    path.chmod(0o400)
    original = image(path)
    owed = (("damaged", f"notepad-open: {KEY}: SQLite could not read the notepad schema"),)
    assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=owed) == [False]
    assert image(path) == original


def test_unwritable_notepad_is_refused_without_entry_info_mode(tmp_path, monkeypatch):
    # Windows reports EntryInfo.mode=None. That must never read as writable (RM4).
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.chmod(0o444)
    if not opener_refuses(path):
        pytest.skip("process can write a read-only file")
    original_info = View.info

    def windows_shaped(view, rel="", **kwargs):
        info = original_info(view, rel, **kwargs)
        return info and replace(info, mode=None, uid=None, gid=None, owned_by_effective_user=None)

    monkeypatch.setattr(View, "info", windows_shaped)
    original = image(path)
    assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=(REFUSED,)) == [False]
    assert image(path) == original


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL")
@pytest.mark.parametrize("target", ["file", "directory"])
def test_acl_denied_notepad_is_left_untouched_and_reported(tmp_path, target):
    # No read-only attribute: only the account's effective ACL refuses the tagged opener.
    from hermes_upgrade.passes.machine import _sid

    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    denied = path if target == "file" else path.parent
    account = f"*{_sid()}"
    # Data rights only: icacls' generic (W) also denies SYNCHRONIZE and READ_CONTROL (blocks reads).
    rights = "(WD,AD,WEA,WA)" if target == "file" else "(WD,AD)"
    subprocess.run(["icacls", str(denied), "/deny", f"{account}:{rights}"], check=True, capture_output=True)
    try:
        assert opener_refuses(path)
        original = image(path)
        assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=(REFUSED,)) == [False]
        assert image(path) == original
        assert sorted(p.name for p in path.parent.iterdir()) == ["notepad.db"]
    finally:
        subprocess.run(["icacls", str(denied), "/remove:d", account], check=True, capture_output=True)


@pytest.mark.skipif(os.name == "nt", reason="directory mode bits do not gate file creation on Windows")
def test_unwritable_cron_directory_is_left_untouched_and_reported(tmp_path):
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    path.parent.chmod(0o555)
    try:
        if not opener_refuses(path):
            pytest.skip("process can write in a read-only directory")
        original = image(path)
        assert apply(tmp_path, "1.0.1", "1.0.2", expected_owed=(REFUSED,)) == [False]
        assert image(path) == original
        assert sorted(p.name for p in path.parent.iterdir()) == ["notepad.db"]
    finally:
        path.parent.chmod(0o755)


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
