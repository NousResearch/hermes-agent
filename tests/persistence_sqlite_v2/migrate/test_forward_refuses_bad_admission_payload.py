"""The forward migration refuses, before any write, a carried legacy admission whose payload is
not valid JSON, by admission id with the payload's length and sha256, and never tells the operator to run the same
command again (guide R6); a store whose payloads are valid migrates as before.
"""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate import _engine, _preflight, _stage, _switch
from persistence.sqlite_v2.migrate._layout import V2_FILES, Layout
from persistence.sqlite_v2.migrate.errors import MigrationRefused
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw

PLANTED = "{not json at all"


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("f2forward") / "template" / "home")


def _files(home: Path) -> dict[str, str]:
    """sha256 of the legacy state.db and config.yaml, the -wal's size (a read-only open may create an empty -wal and
    an -shm; no frame may be written) and whether any migration work or backup exists."""
    out = {name: kw.sha(home / name) for name in ("state.db", "config.yaml") if (home / name).exists()}
    wal = home / "state.db-wal"
    out["state.db-wal:size"] = str(wal.stat().st_size if wal.exists() else 0)
    out["work"] = str(Layout(home).work.exists() or bool(Layout(home).backups()))
    return out


def _plant(home: Path, *, orphan: bool = False, raw: str = "?") -> str:
    """Set one carried admission's payload (one whose target is a legacy session; with ``orphan`` one whose target is
    no session) to text that is not JSON, writing the change into the main file; return its admission id."""
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        if orphan:
            [admission] = conn.execute("SELECT admission_id FROM session_admissions ORDER BY seq LIMIT 1").fetchone()
            conn.execute("UPDATE session_admissions SET target_session_id = 'no-such-session' WHERE admission_id = ?",
                         (admission,))
        else:
            [admission] = conn.execute(
                "SELECT admission_id FROM session_admissions a WHERE EXISTS (SELECT 1 FROM sessions s"
                " WHERE s.id = a.target_session_id) ORDER BY seq LIMIT 1").fetchone()
        assert conn.execute(f"UPDATE session_admissions SET payload_json = {raw} WHERE admission_id = ?",
                            ((PLANTED, admission) if raw == "?" else (admission,))).rowcount == 1
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return admission


def _migrate(home: Path) -> dict:
    return _engine.migrate(home, write_provider=lambda name: kw.write_config(home, name),
                           reserve=lambda _home: nullcontext(), provider_of=kw.provider)


def test_a_carried_admission_payload_that_is_not_json_is_refused_by_key_before_any_write(template, tmp_path):
    home = kw.copy_home(template, tmp_path / "case" / "home")
    admission = _plant(home)
    before = _files(home)
    with pytest.raises(MigrationRefused) as refused:
        _migrate(home)
    detail = refused.value.detail
    data = PLANTED.encode()
    assert refused.value.reason == "unsupported"
    assert str(home / "state.db") in detail and repr(admission) in detail
    assert f"{len(data)} bytes" in detail and hashlib.sha256(data).hexdigest() in detail
    assert PLANTED not in detail and "not valid JSON" in detail and "was not changed" in detail
    assert "again" not in detail and "re-run" not in detail and "rerun" not in detail
    assert _files(home) == before
    assert kw.provider(home) == "sqlite" and not Layout(home).staged_dir.exists() and not Layout(home).work.exists()


def test_the_cli_refusal_exits_1_and_leaves_the_legacy_file_and_no_staged_output(template, tmp_path):
    home = kw.copy_home(template, tmp_path / "case" / "home")
    admission = _plant(home)
    before = _files(home)
    done = kw.run(home, {})
    out = done.stdout + done.stderr
    assert done.returncode == 1, out
    assert admission in out and "again" not in out.split("not valid JSON", 1)[1]
    assert _files(home) == before and not Layout(home).staged_dir.exists() and not Layout(home).work.exists()


def test_an_orphan_admission_the_turns_step_does_not_carry_is_not_refused(template, tmp_path):
    """The check covers exactly the rows the turns step inserts (its target a legacy session): an admission whose
    target is no session is counted as an orphan and never reaches the CHECK, as before."""
    home = kw.copy_home(template, tmp_path / "case" / "home")
    _plant(home, orphan=True)
    with closing(sqlite3.connect(f"{(home / 'state.db').as_uri()}?mode=ro", uri=True)) as conn:
        _stage.refuse_invalid_payloads(home / "state.db")
        assert conn.execute("SELECT COUNT(*) FROM session_admissions WHERE NOT json_valid(payload_json)").fetchone()[0]


def test_a_store_with_valid_payloads_migrates_to_the_same_files_with_and_without_the_check(template, tmp_path,
                                                                                           monkeypatch):
    """The check only reads: the migration of the healthy fixture at a fixed clock writes byte-identical sqlite-v2
    files whether the check runs or is stubbed out."""
    monkeypatch.setattr(_engine, "_clock", lambda: 1_790_000_000.0)
    # Setup, not the subject (as kill_wrapper.make_switched): the holder scan of a pytest process fails closed when any
    # host process holds a file under the real Hermes home.
    monkeypatch.setattr(_preflight, "check_holders", lambda _paths, **_kw: None)
    monkeypatch.setattr(_switch, "check_holders", lambda _paths, **_kw: None)
    monkeypatch.setattr(_switch, "check_v2_holders", lambda _path, **_kw: None)
    outputs = []
    for stub in (False, True):
        home = kw.copy_home(template, tmp_path / f"stub{int(stub)}" / "home")
        if stub:
            monkeypatch.setattr(_stage, "refuse_invalid_payloads", lambda _source: None)
        done = _migrate(home)
        assert done["status"] != "cancelled" and kw.provider(home) == "sqlite-v2"
        outputs.append({name: kw.sha(home / name) for name in V2_FILES})
    assert outputs[0] == outputs[1]


def test_a_payload_whose_text_is_not_utf8_is_refused_by_length_and_sha256_without_decoding_it(template, tmp_path):
    """A TEXT cell holding bytes that are not UTF-8 is hashed as stored, never decoded into an error
    that would carry it."""
    home = kw.copy_home(template, tmp_path / "case" / "home")
    admission = _plant(home, raw="CAST(X'7b6e6f74ff' AS TEXT)")
    with pytest.raises(MigrationRefused) as refused:
        _migrate(home)
    detail = refused.value.detail
    assert repr(admission) in detail and "5 bytes" in detail
    assert hashlib.sha256(bytes.fromhex("7b6e6f74ff")).hexdigest() in detail and "{not" not in detail
