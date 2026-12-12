import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from test_room_open import execute

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover
from hermes_upgrade.passes.plan import PLANS

TARGETS = [t for t, passes in PLANS.items() if "room-open" in passes]
PAIRS = [p for t in TARGETS for p in harness.pass_pairs("room-open", t)]

# Core declarations only (v1.0.2:_hosted_rooms_schema.py:25-126,219-233). Work, policy,
# attachments, driver and replicas are separate opens (DRIVER.md:1652-1659). The golden
# forward import already has each parent id, so only its receipt changes (DRIVER.md:645).
CORE = {
    "hosted_rooms", "hosted_room_events", "hosted_room_retired_ids", "hosted_room_links",
    "hosted_room_remote_runs", "hosted_room_revoked_grants", "hosted_room_peer_reservations",
    "hosted_room_owed_revokes",
}
AUTHORITY = harness.Owned(
    "state.db",
    objects=CORE | {f"sqlite_autoindex_{table}_*" for table in CORE}
    | {"idx_hosted_room_events_cursor", "idx_hosted_room_events_kind"},
    tables=CORE,
)
SHARED = harness.Owned(
    "shared-state.db", objects=set(AUTHORITY.objects) | {
        "hosted_room_legacy_imports", "sqlite_autoindex_hosted_room_legacy_imports_1",
    }, tables=CORE | {"hosted_room_legacy_imports"},
)
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
OWED_REVOCATIONS = [
    harness.Owned(path, objects={"hosted_room_owed_revokes", "sqlite_autoindex_hosted_room_owed_revokes_1"},
                  tables={"hosted_room_owed_revokes"})
    for path in ("state.db", "shared-state.db")
]


class RootAuthority(harness.Owned):
    def includes(self, diff, column=""):
        return diff.home == "root" and super().includes(diff, column)


INITIAL_STATE = RootAuthority("state.db", objects=AUTHORITY.objects, tables=AUTHORITY.tables)
HEARTBEATS = RootAuthority(
    "state.db", objects={"gateway_heartbeats", "sqlite_autoindex_gateway_heartbeats_1"},
    tables={"gateway_heartbeats"},
)


def opener_input(lineage, source, target, scratch):
    # This is the target's SessionDB state immediately before opening the rooms. Reset
    # the room-open objects to their source absence by starting with the predecessor image
    # and adding the only intervening state-open write on the root file. Check both partitions.
    if (lineage, target) == ("0.21.4", "0.23.1"):
        # SessionDB's refusal/FTS work (v0.23.1:hermes_state_schema.py:986-994)
        # changes page allocation on this lineage. Restore only the room-open
        # delta to source absence; preserve the target's prior SQLite page state.
        root = harness.stage(lineage, target, scratch)
        for path in root.rglob("*.db"):
            if path.name in ("state.db", "shared-state.db"):
                with closing(sqlite3.connect(path)) as db:
                    db.execute("DROP TABLE hosted_room_owed_revokes")
        harness.assert_owned_matches(root, lineage, source, owned=OWED_REVOCATIONS)
        harness.assert_rest_untouched(root, lineage, target, owned=OWED_REVOCATIONS)
        return root
    root = harness.stage(lineage, source, scratch)
    if target == "0.21.0":
        # v2026.8.31:hermes_state_common.py:531-538; allocation order precedes DRIVER.md:381.
        with closing(sqlite3.connect(root / "state.db")) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS gateway_heartbeats (
    backend_id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    started_at REAL NOT NULL,
    last_heartbeat REAL NOT NULL,
    profile TEXT NOT NULL DEFAULT '',
    host TEXT NOT NULL DEFAULT ''
)""")
        harness.assert_owned_matches(root, lineage, target, owned=[HEARTBEATS])
        harness.assert_rest_untouched(root, lineage, source, owned=[HEARTBEATS])
    return root


def compare(root: Path, lineage: str, source: str, target: str) -> None:
    # Before isolation, only the root state is a startup placement. The driver also opens
    # fixture paths explicitly; do not make those extra calls part of the production gate.
    owned = [INITIAL_STATE] if target == "0.21.0" else [AUTHORITY, SHARED]
    prerequisites = [HEARTBEATS] if target == "0.21.0" else []
    harness.assert_owned_matches(root, lineage, target, owned=owned + prerequisites)
    before = target if (lineage, target) == ("0.21.4", "0.23.1") else source
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *prerequisites, *ENGINE])


@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden(tmp_path, lineage, source, target):
    root = opener_input(lineage, source, target, tmp_path)
    _, result = execute(root, target)
    assert not result.owed
    compare(root, lineage, source, target)


@pytest.mark.parametrize("lineage", ["0.20.0", "0.20.5", "0.20.6"])
@pytest.mark.parametrize("later", RELEASES[RELEASES.index("0.23.1"):])
def test_later(tmp_path, lineage, later):
    root = harness.stage(lineage, later, tmp_path)
    paths = [*root.rglob("state.db"), *root.rglob("shared-state.db")]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    reporter, result = execute(root, "0.23.1")
    assert not result.owed
    assert [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list] == [True]
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_crash_recover(tmp_path):
    lineage, source, target = "0.21.3", "0.21.3", "0.21.4"
    root = harness.stage(lineage, source, tmp_path)
    child = subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; from test_room_open import execute; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
        check=False,
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    compare(root, lineage, source, target)
