"""Fixes in ``migrate/`` and their acceptance tests.

F1: no refusal of ``migrate-store`` leaves the home changed (a finished run's ``MIGRATION.json``, which names the backup a
later ``--rollback restore`` needs, is moved aside only once every refusal has had its chance), and the version
refusal's third way out, followed as printed on a migrated home at another schema version, ends in a store this Hermes
opens holding the kept legacy backup's sessions. F2: a run interrupted before the switch whose staged files are at
another schema version is restaged from the unchanged legacy store on resume, never refused on every run.

The "other version" files here are files this Hermes wrote, restamped ``user_version = 100``; no file written by
version 100 code is used.
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
import shutil
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from persistence.sqlite_v2 import _ddl
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.migrate import _backup, _engine, _ledger, _preflight
from persistence.sqlite_v2.migrate._fwd_families import UNSUPPORTED_KEY_FAMILIES
from persistence.sqlite_v2.migrate._layout import V2_FILES, Layout
from persistence.sqlite_v2.migrate.errors import MigrationRefused
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw
from tests.persistence_sqlite_v2.migrate.conftest import legacy_home

OTHER = 100
BACKUP = "state.db.pre-v2-20260101T000000Z"


def _restamp(path: Path, version: int = OTHER) -> None:
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.execute(f"PRAGMA user_version = {int(version)}")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _listing(root: Path) -> dict[str, object]:
    """Every path under ``root`` with its size and sha256 (directories as such); ``-shm`` files are left out, as a
    read-only open of a WAL store may create or touch them, and so is a zero-length ``-wal`` file, which the same open
    creates where none was (an empty WAL holds nothing: the store's content is the same with it or without it). A
    ``-wal`` file with any byte in it is listed."""
    out: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        if path.name.endswith("-shm") or (path.name.endswith("-wal") and path.stat().st_size == 0):
            continue
        rel = path.relative_to(root).as_posix()
        out[rel] = "dir" if path.is_dir() else (path.stat().st_size, kw.sha(path))
    return out


# ---------------------------------------------------------------- F1, the published tests (fixture given a real backup)


def _finished_home_at_v100(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    lay = Layout(home)
    lay.work.mkdir()
    # A real verified backup (state.db and MANIFEST.json, as P1's _backup.take writes them), not an empty directory:
    # once the ledger is kept, the restore reaches _backup.verify, which refuses an empty one for its own reason.
    legacy = legacy_home(tmp_path / "legacy")
    _backup.take(legacy / "state.db", home / BACKUP, _preflight.identity(legacy / "state.db"))
    _ledger.write(lay.migration_json, {"phase": "done", "backup": {"dir": BACKUP}})
    st = _ddl.STAMPS["state.db"]
    c = sqlite3.connect(lay.state_db)
    c.execute(f"PRAGMA application_id = {st.application_id}")
    c.execute("PRAGMA user_version = 100")
    c.execute("create table t(x)")
    c.commit()
    c.close()
    return home, lay


def _kw(provider):
    return dict(write_provider=lambda p: None, reserve=lambda h: contextlib.nullcontext(),
                provider_of=lambda h: provider)


def test_following_the_refusal_text_keeps_the_ledger_that_names_the_backup(tmp_path):
    home, lay = _finished_home_at_v100(tmp_path)
    with pytest.raises(MigrationRefused) as first:
        _engine.migrate(home, **_kw("sqlite-v2"))
    assert "Only if those sessions are not wanted, run `hermes sessions migrate-store --rollback restore`" \
        in str(first.value)
    # the operator moves the sqlite-v2 file aside, as the old text said, and runs migrate-store again
    aside = tmp_path / "aside"
    aside.mkdir()
    shutil.move(str(lay.state_db), aside / "state.db")
    with pytest.raises(MigrationRefused) as second:
        _engine.migrate(home, **_kw("sqlite-v2"))
    print("second refusal:", second.value.args[0] if second.value.args else "", "|", str(second.value)[:200])
    assert lay.migration_json.exists(), (
        "a refused migrate-store moved the finished run's ledger aside; home now: "
        + repr(sorted(p.name for p in home.iterdir())))


def test_restore_still_finds_the_backup_after_following_the_refusal_text(tmp_path):
    home, lay = _finished_home_at_v100(tmp_path)
    aside = tmp_path / "aside"
    aside.mkdir()
    shutil.move(str(lay.state_db), aside / "state.db")
    with pytest.raises(MigrationRefused):
        _engine.migrate(home, **_kw("sqlite-v2"))
    shutil.move(str(aside / "state.db"), lay.state_db)
    try:
        _engine.rollback_restore(home, **_kw("sqlite-v2"))
    except MigrationRefused as e:
        assert "no_backup" not in repr(e.args) and "no backup is recorded" not in str(e), str(e)


# ---------------------------------------------------------------- F1 (a): no refusal changes the home


@pytest.fixture(scope="module")
def legacy_template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("x7-refusals") / "template" / "home")


def _home_after_a_finished_run(template: Path, tmp_path: Path) -> Path:
    """A legacy home holding a finished run's work area (as after a ``--rollback restore``, whose ledger stays at
    ``done``): its ``MIGRATION.json`` naming a verified backup, ``SWITCH.json`` and ``CHECKS.json``. A new
    ``migrate-store`` there moves that work area aside before it starts over."""
    home = kw.copy_home(template, tmp_path / "case" / "home")
    layout = Layout(home)
    backup = layout.backup_dir(1_760_000_000.0)
    manifest = _backup.take(layout.state_db, backup, _preflight.identity(layout.state_db))
    _ledger.write(layout.migration_json, {"run_id": "finished", "phase": "done", "started_at": 1_760_000_000.0,
                                          "backup": {"dir": backup.name, "sha256": manifest["sha256"]},
                                          "phases": {}, "previous_backups": [],
                                          "rolled_back": {"mode": "restore", "at": 1_760_000_100.0}})
    _ledger.write(layout.switch_json, {"state": "configured", "fingerprint": {}})
    _ledger.write(layout.checks_json, {"all_pass": True, "checks": [], "staged_fingerprint": {}})
    return home


def _held(_home):
    raise MigrationRefused("held", "another process holds this profile (test reservation)")


def _no_disk(monkeypatch):
    usage = shutil.disk_usage("/")
    monkeypatch.setattr(_preflight.shutil, "disk_usage", lambda _p: type(usage)(usage.total, usage.total, 0))


def _setup_not_legacy(home, _mp):
    (home / "state.db").write_bytes(b"this is not a SQLite database" * 8)


def _setup_no_store(home, _mp):
    for suffix in ("", "-wal", "-shm"):
        Path(f"{home / 'state.db'}{suffix}").unlink(missing_ok=True)


def _setup_legacy_too_new(home, _mp):
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        conn.execute("INSERT INTO schema_version (version) VALUES (1000000)")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _setup_v2_other_version(home, _mp):
    _setup_no_store(home, _mp)
    StoreHolder(home / "state.db").close()
    for name in V2_FILES:
        _restamp(home / name)


def _setup_unsupported(home, mp):
    prefix = "gateway.test_family.v1."
    mp.setitem(UNSUPPORTED_KEY_FAMILIES, prefix, "test_family")
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        conn.execute("INSERT INTO state_meta (key, value) VALUES (?, 'x')", (prefix + "k",))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _setup_invalid_payload(home, _mp):
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        [admission] = conn.execute(
            "SELECT admission_id FROM session_admissions a WHERE EXISTS (SELECT 1 FROM sessions s"
            " WHERE s.id = a.target_session_id) ORDER BY seq LIMIT 1").fetchone()
        conn.execute("UPDATE session_admissions SET payload_json = '{not json' WHERE admission_id = ?", (admission,))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _setup_holders(_home, mp):
    def refuse(_paths, **_k):
        raise MigrationRefused("held", "another process holds the store (test holder scan)")

    mp.setattr(_preflight, "check_holders", refuse)


def _setup_wal(_home, mp):
    mp.setattr(_preflight, "wal_empty", lambda _path: False)


# (case, the refusal reason or "cancelled", setup, engine keyword overrides)
REFUSALS = [
    ("wrong_provider", "wrong_provider", None, {"provider_of": lambda _h: "sqlite-v2"}),
    ("wrong_provider_files_moved_aside", "wrong_provider", _setup_no_store, {"provider_of": lambda _h: "sqlite-v2"}),
    ("no_store", "no_store", _setup_no_store, {}),
    ("not_legacy", "not_legacy", _setup_not_legacy, {}),
    ("schema_legacy_too_new", "schema", _setup_legacy_too_new, {}),
    ("schema_v2_other_version", "schema", _setup_v2_other_version, {"provider_of": lambda _h: "sqlite-v2"}),
    ("unsupported", "unsupported", _setup_unsupported, {}),
    ("invalid_payload", "unsupported", _setup_invalid_payload, {}),
    ("disk", "disk", lambda _h, mp: _no_disk(mp), {}),
    ("held_reservation", "held", None, {"reserve": _held}),
    ("held_holders", "held", _setup_holders, {}),
    ("held_wal", "held", _setup_wal, {}),
    ("cancelled", "cancelled", None, {"confirm": lambda _t: False}),
]


@pytest.mark.parametrize("case,reason,setup,overrides", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_no_refusal_changes_the_home(legacy_template, tmp_path, monkeypatch, case, reason, setup, overrides):
    home = _home_after_a_finished_run(legacy_template, tmp_path)
    if setup is not None:
        setup(home, monkeypatch)
    before = _listing(home)
    kwargs = {"write_provider": lambda _name: None, "reserve": lambda _home: nullcontext(),
              "provider_of": lambda _home: "sqlite", **overrides}
    if reason == "cancelled":
        assert _engine.migrate(home, **kwargs) == {"status": "cancelled"}
    else:
        with pytest.raises(MigrationRefused) as refused:
            _engine.migrate(home, **kwargs)
        assert refused.value.reason == reason, refused.value
    assert _listing(home) == before
    assert Layout(home).migration_json.exists()


def test_a_migration_after_a_finished_run_still_moves_its_work_aside_and_keeps_its_backup(legacy_template, tmp_path):
    """The move is not dropped, only ordered: a run that passes every refusal moves the finished run's work aside and
    records its backup among the previous ones."""
    home = _home_after_a_finished_run(legacy_template, tmp_path)
    old_backup = json.loads(Layout(home).migration_json.read_text())["backup"]["dir"]
    done = _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                           reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    assert done["status"] == "migrated"
    assert done["previous_backups"] == [str(home / old_backup)] and (home / old_backup / "state.db").exists()
    [stale] = list(Layout(home).work.glob("work.stale-*"))
    assert json.loads((stale / "MIGRATION.json").read_text())["run_id"] == "finished"


def test_a_finished_runs_unreadable_switch_record_does_not_stop_a_new_migration(legacy_template, tmp_path):
    """A finished run's ``SWITCH.json`` is moved aside with its work area, not parsed first: a malformed
    one does not stop the new run (as at STACKSHA, where it was moved aside unread)."""
    home = _home_after_a_finished_run(legacy_template, tmp_path)
    Layout(home).switch_json.write_text("{not json", encoding="utf-8")
    done = _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                           reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    assert done["status"] == "migrated"
    [stale] = list(Layout(home).work.glob("work.stale-*"))
    assert (stale / "SWITCH.json").read_text(encoding="utf-8") == "{not json"


# ---------------------------------------------------------------- F1 (b): the third way out, end to end


@pytest.fixture(scope="module")
def migrated(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("x7-way-out")
    template = kw.build_template(root / "template" / "home")
    home = kw.copy_home(template, root / "migrated" / "home")
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    return home


def _ids(path: Path) -> list[str]:
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        return [row[0] for row in conn.execute("SELECT id FROM sessions ORDER BY id")]


def test_the_printed_way_out_ends_in_a_store_holding_the_backups_sessions(migrated, tmp_path):
    """A migrated home (config sqlite-v2) whose three files are at another schema version: the refusal is printed, the
    commands of its third part are run as printed, in order, through the real CLI and its real config; the home ends
    with a store this Hermes opens, holding the kept legacy backup's sessions, the three set-aside files present and
    byte-unchanged, and the backup directory present and unchanged."""
    home = kw.copy_home(migrated, tmp_path / "case" / "home")
    assert kw.provider(home) == "sqlite-v2"
    backup = home / json.loads(Layout(home).migration_json.read_text())["backup"]["dir"]
    backup_before = _listing(backup)
    backup_ids = _ids(backup / "state.db")
    backup_counts = _preflight.legacy_row_counts(backup / "state.db")
    for name in V2_FILES:
        _restamp(home / name)
    stamped = {name: kw.sha(home / name) for name in V2_FILES}

    refused = kw.run(home, {})
    assert refused.returncode == 1 and "(schema)" in refused.stdout, refused.stdout + refused.stderr
    third = refused.stdout[refused.stdout.index("Only if those sessions are not wanted"):]
    commands = re.findall(r"`(hermes [^`]+)`", third)
    assert commands, third
    for command in commands:
        argv = shlex.split(command)[1:]
        # The command asks before it changes anything; --yes answers it, as an operator at the prompt would.
        done = kw.run(home, {"argv": [*argv, "--yes"]})
        assert done.returncode == 0, (command, done.stdout + done.stderr)

    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    seen = json.loads(kw.run(home, {"kind": "inspect"}).stdout.strip().splitlines()[-1])
    assert seen["opened"] is True and seen["kind"] == "v2", seen
    _preflight.v2_files_current({name: home / name for name in V2_FILES})
    assert _ids(home / "state.db") == backup_ids
    assert _preflight.v2_row_counts(home / "state.db") == backup_counts
    [retired] = list(home.glob("state.db.v2-retired-*"))
    assert {name: kw.sha(retired / name) for name in V2_FILES} == stamped
    assert _listing(backup) == backup_before
    assert kw.invariant(home) == []


# ---------------------------------------------------------------- F2, the published test


class Killed(BaseException):
    pass


def test_a_resume_over_staged_files_of_another_version_restages(tmp_path, monkeypatch):
    home = legacy_home(tmp_path)
    lay = Layout(home)
    kw_ = dict(write_provider=lambda p: None, reserve=lambda h: contextlib.nullcontext(),
               provider_of=lambda h: "sqlite")
    real = _engine.point

    def kill(name):
        if name == "P4:done":
            raise Killed(name)

    monkeypatch.setattr(_engine, "point", kill)
    with pytest.raises(Killed):
        _engine.migrate(home, **kw_)
    monkeypatch.setattr(_engine, "point", real)
    for name in V2_FILES:
        c = sqlite3.connect(lay.staged(name), isolation_level=None)
        c.execute("PRAGMA user_version = 100")
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.close()
    outcomes = []
    for _ in range(2):
        try:
            outcomes.append(("ok", _engine.migrate(home, **kw_).get("status")))
        except MigrationRefused as e:
            outcomes.append(("refused", str(e)[:300]))
    print("outcomes:", outcomes)
    assert not any(kind == "refused" and "checks_failed" in text for kind, text in outcomes), outcomes


# ---------------------------------------------------------------- F2, further cases


def _stop_at(home: Path, monkeypatch, at: str) -> None:
    def kill(name):
        if name == at:
            raise Killed(name)

    monkeypatch.setattr(_engine, "point", kill)
    with pytest.raises(Killed):
        _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                        reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    monkeypatch.setattr(_engine, "point", lambda _name: None)


@pytest.mark.parametrize("stop", ["P4:done", "P6:done", "P7:planned"])
def test_a_resume_before_the_switch_discards_staged_files_of_another_version_and_loses_nothing(
        legacy_template, tmp_path, monkeypatch, stop):
    """Stopped before any file was switched (no SWITCH.json, or at ``planned``), the staged files restamped to another
    version: the resume moves them aside and stages again from the unchanged legacy store; the legacy store and the
    backup are byte-unchanged up to the switch, and the run then completes."""
    home = kw.copy_home(legacy_template, tmp_path / "case" / "home")
    layout = Layout(home)
    _stop_at(home, monkeypatch, stop)
    assert ((_ledger.read(layout.switch_json) or {}).get("state")) == ("planned" if stop == "P7:planned" else None)
    for name in V2_FILES:
        _restamp(layout.staged(name))
    old_staged = {name: kw.sha(layout.staged(name)) for name in V2_FILES}
    live = kw.sha(layout.state_db)
    backup = home / json.loads(layout.migration_json.read_text())["backup"]["dir"]
    backup_before = _listing(backup)

    # Up to the point before the switch: the old staged files are kept aside, new ones are at this version.
    _stop_at(home, monkeypatch, "P6:done")
    assert kw.sha(layout.state_db) == live and _listing(backup) == backup_before
    _preflight.v2_files_current({name: layout.staged(name) for name in V2_FILES})
    kept = [d for d in layout.work.glob("work.stale-*") if (d / "staged").exists()]
    assert len(kept) == 1 and {name: kw.sha(kept[0] / "staged" / name) for name in V2_FILES} == old_staged
    assert json.loads(layout.checks_json.read_text())["all_pass"] is True

    done = _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                           reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    assert done["status"] == "migrated" and kw.provider(home) == "sqlite-v2"
    assert _listing(backup) == backup_before and kw.invariant(home) == []
    again = _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                            reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    assert again["status"] == "already_migrated"


def test_a_resume_over_staged_files_at_this_version_does_not_restage(legacy_template, tmp_path, monkeypatch):
    """The version read does not discard staged files this Hermes wrote: a resume at P4 goes on from P5."""
    home = kw.copy_home(legacy_template, tmp_path / "case" / "home")
    _stop_at(home, monkeypatch, "P4:done")
    phases: list[str] = []
    done = _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                           reserve=lambda _home: nullcontext(), provider_of=kw.provider,
                           progress=lambda info: phases.append(info.get("phase")))
    assert done["status"] == "migrated"
    assert "P2" not in phases and "P3" not in phases and "P4" not in phases, phases
    assert not list(Layout(home).work.glob("work.stale-*"))


def _resume(home: Path) -> dict:
    return _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                           reserve=lambda _home: nullcontext(), provider_of=kw.provider)


def test_a_resume_after_a_kill_inside_p2_over_staged_files_of_another_version_restages(
        legacy_template, tmp_path, monkeypatch):
    """Killed after ``create_files`` recorded its ``init`` step but before P2 was marked done, the staged
    files at another version are still restaged (not trusted through the ``init`` step)."""
    home = kw.copy_home(legacy_template, tmp_path / "case" / "home")
    layout = Layout(home)
    real_mark = _engine._mark

    def mark(lay, led, phase, *a, **k):
        if phase == "P2":
            raise Killed("P2 mark")
        return real_mark(lay, led, phase, *a, **k)

    monkeypatch.setattr(_engine, "_mark", mark)
    with pytest.raises(Killed):
        _resume(home)
    monkeypatch.setattr(_engine, "_mark", real_mark)
    assert "P2" not in json.loads(layout.migration_json.read_text())["phases"]
    for name in V2_FILES:
        _restamp(layout.staged(name))
    old_staged = {name: kw.sha(layout.staged(name)) for name in V2_FILES}
    assert _resume(home)["status"] == "migrated"
    kept = [d for d in layout.work.glob("work.stale-*") if (d / "staged").exists()]
    assert len(kept) == 1 and {name: kw.sha(kept[0] / "staged" / name) for name in V2_FILES} == old_staged
    assert kw.invariant(home) == []


def test_a_kill_while_discarding_staged_files_is_finished_on_the_next_resume(legacy_template, tmp_path, monkeypatch):
    """Killed after the staged files were moved aside but before the ledger forgot P2 to P6, the next
    resume finishes the discard and stages again instead of running P5 on missing files."""
    home = kw.copy_home(legacy_template, tmp_path / "case" / "home")
    layout = Layout(home)
    _stop_at(home, monkeypatch, "P4:done")
    for name in V2_FILES:
        _restamp(layout.staged(name))
    real_write = _ledger.write

    def write(path, data, *a, **k):
        if Path(path) == layout.migration_json and "P2" not in data.get("phases", {}):
            raise Killed("discard ledger write")
        return real_write(path, data, *a, **k)

    monkeypatch.setattr(_ledger, "write", write)
    with pytest.raises(Killed):
        _resume(home)
    monkeypatch.setattr(_ledger, "write", real_write)
    assert not layout.staged_dir.exists() and "P2" in json.loads(layout.migration_json.read_text())["phases"]
    assert _resume(home)["status"] == "migrated"
    assert kw.invariant(home) == []
