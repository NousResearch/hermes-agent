"""A switch started by another Hermes is not finished with files this Hermes cannot open.

A migration stopped inside P7 by a Hermes at another sqlite-v2 schema version leaves checked files (staged before
``linked`` is done, live after ``replaced``) whose stamp this Hermes refuses. The rerun must refuse them before it moves
a file, writes the config or cleans up, not report ``migrated``. The files are restamped after the stop and CHECKS.json
is given their new fingerprint, which is what the other Hermes's checks would have recorded for them.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2 import _ddl
from persistence.sqlite_v2.migrate import _switch
from persistence.sqlite_v2.migrate._layout import V2_FILES, Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw

OLD = _ddl.SCHEMA_VERSION - 1


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("switch-version") / "template" / "home")


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def _restamp_as_another_hermes(layout: Layout, state: str) -> dict[str, Path]:
    where = _switch.locations(layout, state)
    for path in where.values():
        with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
            conn.execute(f"PRAGMA user_version = {OLD}")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    checks = json.loads(layout.checks_json.read_text())
    checks["staged_fingerprint"] = _switch.fingerprint(where)
    layout.checks_json.write_text(json.dumps(checks))
    return where


@pytest.mark.parametrize("point,state", [("P7:linked", "linked"), ("P7:replaced", "replaced")])
def test_a_switch_stopped_under_another_version_is_refused_on_resume(home, point, state):
    stopped = kw.run(home, {"kind": "point", "target": point, "marker": str(home.parent / "m.json")})
    assert stopped.returncode == -9, stopped.stdout + stopped.stderr
    layout = Layout(home)
    assert json.loads(layout.switch_json.read_text())["state"] == state
    where = _restamp_as_another_hermes(layout, state)
    kind_before = kw.store_kind(home / "state.db")
    again = kw.run(home, {})
    assert again.returncode == 1, again.stdout + again.stderr
    assert "(schema)" in again.stdout and f"schema version {OLD}" in again.stdout, again.stdout
    assert kw.provider(home) == "sqlite"                              # the config was not switched
    assert json.loads(layout.switch_json.read_text())["state"] == state  # no further switch step
    assert json.loads(layout.migration_json.read_text())["phase"] != "done"
    assert all(path.exists() for path in where.values())             # nothing moved or cleaned up
    assert kw.store_kind(home / "state.db") == kind_before
    assert set(where) == set(V2_FILES)
