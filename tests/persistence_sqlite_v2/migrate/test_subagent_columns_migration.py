"""The forward step fills ``subagents.owed`` and ``subagents.unit_id`` from each legacy record, and M16 compares both
with the record for every migrated row (schema P2 row B1). A record that holds a key twice, or a unit id the column
cannot hold as today's read returns it, fails M16 on the forward and on the reverse checks, so ``migrate-store``
refuses the store either way.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from persistence.sqlite_v2.migrate import _checks, _reverse

from . import conftest
from .conftest import NOW

# Legacy record bodies by id: what each holds and the columns it must migrate to.
_RECORDS = {
    "sa-owed": ('{"goal": "g", "auto_promised": true, "unit_id": "u-1"}', 1, "u-1"),
    "sa-owed-int": ('{"auto_promised": 1, "unit_id": 7}', 1, 7),
    "sa-owed-word": ('{"auto_promised": "1x", "unit_id": -5}', 1, -5),
    "sa-owed-real": ('{"auto_promised": 0.5}', 1, None),
    "sa-owed-wide": ('{"auto_promised": 99999999999999999999}', 1, None),
    "sa-real-zero": ('{"auto_promised": 0.0, "unit_id": "u-2"}', 0, "u-2"),
    "sa-gave": ('{"auto_promised": true, "auto_gave_up": "r", "unit_id": "u-1"}', 0, "u-1"),
    "sa-gave-null": ('{"auto_promised": true, "auto_gave_up": null}', 1, None),
    "sa-word": ('{"auto_promised": "yes", "unit_id": true}', 0, 1),
    "sa-list": ('{"auto_promised": [1], "unit_id": ""}', 0, ""),
    "sa-text-escape": ('{"auto_promised": true, "unit_id": "u-\\u00e9"}', 1, "u-\u00e9"),
    "sa-nested": ('{"auto_promised": false, "worktree": {"path": "a"}}', 0, None),
}


def _legacy(tmp_path: Path, extra: dict[str, str]) -> Path:
    home = conftest.legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.executemany("INSERT INTO resumable_subagents (subagent_id, state, record_json, created_at, updated_at)"
                         " VALUES (?, 'resumable', ?, ?, ?)",
                         [(sid, text, NOW, NOW) for sid, text in {
                             **{sid: body for sid, (body, _owed, _unit) in _RECORDS.items()}, **extra}.items()])
        conn.commit()
    return home


def _columns(state_db: Path) -> dict[str, tuple]:
    with closing(sqlite3.connect(state_db)) as conn:
        return {sid: (owed, unit, kind) for sid, owed, unit, kind in conn.execute(
            "SELECT id, owed, unit_id, typeof(unit_id) FROM subagents")}


def _m16(report: dict) -> dict:
    return {c["name"]: c for c in report["checks"]}["M16"]


def test_the_forward_step_fills_both_columns_and_m16_compares_every_row(tmp_path: Path) -> None:
    # beside the records of known columns, a number at the edge of the double range: M16 holds it to SQL's own reading
    backup, layout = conftest.stage(_legacy(tmp_path, {"sa-tiny": '{"auto_promised": 5e-324}'}))
    got = _columns(layout.staged("state.db"))
    for sid, (_body, owed, unit) in _RECORDS.items():
        assert got[sid][:2] == (owed, unit) and type(got[sid][1]) is type(unit), sid
    assert got["sa-owed-word"][2] == "integer" and got["sa-owed-int"][2] == "integer"
    report = _checks.run_checks(backup, layout.staged_dir)
    assert report["all_pass"], json.dumps([c for c in report["checks"] if not c["pass"]], default=str)
    # a column put out of step after the migration fails M16 by name
    with closing(sqlite3.connect(layout.staged("state.db"))) as conn:
        conn.execute("UPDATE subagents SET owed = 0 WHERE id = 'sa-owed'")
        conn.execute("UPDATE subagents SET unit_id = '7' WHERE id = 'sa-owed-int'")
        conn.commit()
    examples = _m16(_checks.run_checks(backup, layout.staged_dir))["examples"]
    assert sorted(e.split(":")[2] for e in examples) == ["sa-owed", "sa-owed-int"]
    assert all(e.startswith("subagents:columns:") and "run migrate-store again" in e for e in examples)


def test_a_record_holding_a_key_twice_is_refused(tmp_path: Path) -> None:
    backup, layout = conftest.stage(_legacy(tmp_path, {
        "sa-dup": '{"auto_promised": true, "auto_promised": false, "unit_id": "u-1"}',
        "sa-dup-deep": '{"worktree": {"path": "a", "path": "b"}}'}))
    m16 = _m16(_checks.run_checks(backup, layout.staged_dir))
    assert not m16["pass"]
    assert sorted(e.split(":")[2] for e in m16["examples"]) == ["sa-dup", "sa-dup-deep"]
    assert all(e.startswith("subagents:duplicate_key:") and "twice" in e for e in m16["examples"])


def test_a_unit_id_the_column_cannot_hold_is_refused(tmp_path: Path) -> None:
    backup, layout = conftest.stage(_legacy(tmp_path, {
        "sa-object": '{"auto_promised": true, "unit_id": {"a": 1}}', "sa-array": '{"unit_id": [1]}',
        "sa-wide": '{"unit_id": 9223372036854775808}', "sa-real": '{"unit_id": 7.5}'}))
    got = _columns(layout.staged("state.db"))
    assert [got[sid][1] for sid in ("sa-object", "sa-array", "sa-wide", "sa-real")] == [None] * 4
    m16 = _m16(_checks.run_checks(backup, layout.staged_dir))
    assert sorted(e.split(":")[2] for e in m16["examples"]) == ["sa-array", "sa-object", "sa-real", "sa-wide"]


def test_a_value_sqlite_cannot_hold_names_its_row_and_the_rest_are_still_checked(tmp_path: Path) -> None:
    """A lone surrogate escape decodes to a string SQLite cannot bind: the forward fill leaves its row's defaults and
    M16 names each such row; every other row is still compared (one of them put out of step is named too)."""
    backup, layout = conftest.stage(_legacy(tmp_path, {
        "sa-sur-promise": '{"auto_promised": "\\ud800"}', "sa-sur-unit": '{"unit_id": "\\udc00"}'}))
    with closing(sqlite3.connect(layout.staged("state.db"))) as conn:
        conn.execute("UPDATE subagents SET owed = 0 WHERE id = 'sa-owed'")
        conn.commit()
    m16 = _m16(_checks.run_checks(backup, layout.staged_dir))
    assert sorted(e.split(":")[1:3] for e in m16["examples"]) == [
        ["columns", "sa-owed"], ["columns", "sa-sur-unit"], ["undecodable", "sa-sur-promise"]]


def test_the_reverse_checks_refuse_a_record_holding_a_key_twice(tmp_path: Path) -> None:
    _backup, layout = conftest.stage(_legacy(tmp_path, {}))
    v2_dir = tmp_path / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    with closing(sqlite3.connect(v2_dir / "state.db")) as conn:
        conn.execute("UPDATE subagents SET record_text = '{\"unit_id\": \"u-1\", \"unit_id\": \"u-2\"}'"
                     " WHERE id = 'sa-owed'")
        conn.commit()
    target = tmp_path / "rollback" / "state.db"
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=NOW, chunk=3)
    m16 = _m16(_checks.run_reverse_checks(v2_dir, target))
    assert not m16["pass"] and [e.split(":")[1:3] for e in m16["examples"]] == [["duplicate_key", "sa-owed"]]


def test_an_escaped_key_migrates_only_where_the_library_reads_it_by_path(tmp_path: Path) -> None:
    """A key stored with an escape: the fill decodes it; SQLite 3.44.6's path lookup misses it, so there the column
    would differ from today's read and M16 refuses the store; a library whose path lookup finds it passes."""
    body = '{"auto_promised": true, "unit_\\u0069d": "u-1"}'
    backup, layout = conftest.stage(_legacy(tmp_path, {"sa-escaped": body}))
    with closing(sqlite3.connect(":memory:")) as conn:
        found = conn.execute("SELECT json_extract(?1, '$.unit_id')", (body,)).fetchone()[0] == "u-1"
    m16 = _m16(_checks.run_checks(backup, layout.staged_dir))
    assert m16["pass"] is found
    assert [e.split(":")[1:3] for e in m16["examples"]] == ([] if found else [["columns", "sa-escaped"]])
