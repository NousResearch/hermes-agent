"""Schema 102's turn clocks (main 6e15c2a9328, 54b59aca045, bf36de2f71f) carried both ways: legacy
``session_admissions.started_at`` as ``turns.started_at``, legacy ``sessions.turn_started_at`` as
``session_runtime.turn_started_at``, and back.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite_v2.migrate import _reverse

from .conftest import NOW


def _legacy_clocks(path) -> tuple[dict, dict]:
    with closing(sqlite3.connect(path)) as conn:
        return (dict(conn.execute("SELECT admission_id, started_at FROM session_admissions")),
                dict(conn.execute("SELECT id, turn_started_at FROM sessions WHERE turn_started_at IS NOT NULL")))


@pytest.fixture(scope="module")
def rebuilt(migrated, tmp_path_factory):
    _backup, layout = migrated
    root = tmp_path_factory.mktemp("clock-reverse")
    v2_dir = root / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    target = root / "legacy" / "state.db"
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=NOW, chunk=3)
    return target


def test_the_forward_carries_both_clocks(migrated):
    backup, layout = migrated
    admissions, sessions = _legacy_clocks(backup)
    assert any(v is not None for v in admissions.values()) and sessions    # the fixture holds both, so this can fail
    with closing(sqlite3.connect(layout.staged("state.db"))) as v2:
        assert dict(v2.execute("SELECT id, started_at FROM turns")) == admissions
        assert dict(v2.execute("SELECT session_id, turn_started_at FROM session_runtime"
                               " WHERE turn_started_at IS NOT NULL")) == sessions


def test_the_reverse_carries_both_clocks_back(migrated, rebuilt):
    backup, _layout = migrated
    assert _legacy_clocks(rebuilt) == _legacy_clocks(backup)
