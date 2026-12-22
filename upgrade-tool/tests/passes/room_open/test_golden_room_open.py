import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from test_room_open import CLAIMS_SQL, execute, query

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import registry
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
CLAIMS = [
    harness.Owned(path, objects={"hosted_room_router_claims", "sqlite_autoindex_hosted_room_router_claims_1"},
                  tables={"hosted_room_router_claims"})
    for path in ("state.db", "shared-state.db")
]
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
    root = harness.stage(lineage, source, scratch)
    if target in {"0.22.7", "0.23.1"}:
        # DRIVER starts this named home explicitly. Select a deterministic equivalent
        # local startup for this isolated test, without requiring the live host preflight.
        config = root / "config.yaml"
        original = config.read_bytes()
        config.write_bytes(b"multiplex_profiles: true\n" + original)
    if (lineage, target) == ("0.21.4", "0.23.1"):
        # DRIVER.md:1630,1652: state-open ran first and altered SQLite's next free page.
        # Exercise that implemented predecessor pass instead of loading any target pages.
        installation = discover(root)
        steps = tuple(step for step in registry.steps(target) if step.id == "state-open")
        assert len(steps) == 1
        migration = Migration(source, target, steps, holds=registry.holds(target))
        result = run(installation, [migration], reporter=Mock(spec=Reporter), evidence=detect(installation))
        assert not result.owed
        harness.assert_owned_matches(root, lineage, source, owned=[AUTHORITY, SHARED])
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


CLAIMS_CATALOG = (
    "SELECT type,name,sql FROM sqlite_master WHERE tbl_name='hosted_room_router_claims' ORDER BY name"
)
CLAIMS_ROWS = "SELECT * FROM hosted_room_router_claims ORDER BY room_id, discussion_event_id"


def check_claims(root, oracle, old_rows, configured):
    # The driver never invokes router claims. Use its input rows and the tagged
    # declaration independently; page allocation depends on unrelated driver actions.
    candidates = {root / "shared-state.db"}
    if configured or (root / "gateway_state.json").is_file():
        candidates.add(root / "state.db")
    if configured:
        candidates.add(root / "profiles/fixture/state.db")
    for path in [*root.rglob("state.db"), *root.rglob("shared-state.db")]:
        expected = old_rows.get(path)
        if expected is not None or path in candidates:
            assert query(path, CLAIMS_CATALOG) == oracle, path
            assert query(path, CLAIMS_ROWS) == (expected or []), path
        else:
            assert query(path, CLAIMS_CATALOG) == [], path


def compare(root: Path, lineage: str, source: str, target: str) -> None:
    # Before isolation, only the root state is a startup placement. The driver also opens
    # fixture paths explicitly; do not make those extra calls part of the production gate.
    owned = [INITIAL_STATE] if target == "0.21.0" else [AUTHORITY, SHARED]
    prerequisites = [HEARTBEATS] if target == "0.21.0" else []
    harness.assert_owned_matches(root, lineage, target, owned=owned + prerequisites)
    if (lineage, target) != ("0.21.4", "0.23.1"):
        fixture = [harness.Owned("config.yaml")] if target in {"0.22.7", "0.23.1"} else []
        claims = CLAIMS if RELEASES.index(target) >= RELEASES.index("0.23.0") else []
        harness.assert_rest_untouched(
            root, lineage, source, owned=[*owned, *prerequisites, *ENGINE, *fixture, *claims]
        )




@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden(tmp_path, lineage, source, target):
    root = opener_input(lineage, source, target, tmp_path)
    reconstructed = (lineage, target) == ("0.21.4", "0.23.1")
    before = harness.snapshot(root) if reconstructed else None
    configured = target in {"0.22.7", "0.23.1"}
    config_before = (root / "config.yaml").read_bytes() if configured else None
    claims_active = RELEASES.index(target) >= RELEASES.index("0.23.0")
    old_claims = {}
    if claims_active:
        for path in [*root.rglob("state.db"), *root.rglob("shared-state.db")]:
            if query(path, CLAIMS_CATALOG):
                old_claims[path] = query(path, CLAIMS_ROWS)
        with closing(sqlite3.connect(":memory:")) as oracle:
            oracle.execute(CLAIMS_SQL)
            claims_catalog = oracle.execute(CLAIMS_CATALOG).fetchall()
    _, result = execute(root, target)
    assert not result.owed
    if claims_active:
        check_claims(root, claims_catalog, old_claims, configured)
    if config_before is not None:
        assert (root / "config.yaml").read_bytes() == config_before
    compare(root, lineage, source, target)
    if before is not None:
        after = harness.snapshot(root)
        owned = [*OWED_REVOCATIONS, *CLAIMS, *ENGINE]
        outside = [rest.format() for path in sorted(before.keys() | after.keys())
                   for change in harness.changes(path, after.get(path), before.get(path), target, expand=True)
                   if (rest := change.partition(owned)[1])]
        assert not outside, "\n".join(outside)


@pytest.mark.parametrize("lineage", ["0.20.0", "0.20.5", "0.20.6"])
@pytest.mark.parametrize("later", RELEASES[RELEASES.index("0.23.1"):])
def test_later(tmp_path, lineage, later):
    root = harness.stage(lineage, later, tmp_path)
    paths = [*root.rglob("state.db"), *root.rglob("shared-state.db")]
    # The driver didn't exercise the router verb. Settle its one lazy declaration
    # before checking that already-current later images aren't rewritten.
    for path in (root / "state.db", root / "shared-state.db"):
        if path.is_file():
            with closing(sqlite3.connect(path)) as db:
                db.execute(CLAIMS_SQL)
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    reporter, result = execute(root, "0.23.1")
    assert not result.owed
    assert [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list] == [True]
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_later_fresh_has_no_shared_startup_placement(tmp_path):
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    reporter, result = execute(root, "0.23.1")
    assert not result.owed
    # The fresh image has a delivery ledger but no gateway mirror: from 0.21.1 a ledger has non-gateway
    # writers, so it does not establish a boot (gateway.md:299); nothing is opened or created.
    assert [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list] == [True]
    assert query(root / "state.db", "SELECT name FROM sqlite_master WHERE name='hosted_rooms'") == []
    assert not (root / "shared-state.db").exists()


def test_later_sessiondb_does_not_veto_dormant_room_ddl(tmp_path):
    root = harness.stage("0.22.1", "1.0.2", tmp_path)
    (root / "config.yaml").write_text("multiplex_profiles: true\n", encoding="utf-8")
    root.joinpath("profiles/fixture/config.yaml").unlink(missing_ok=True)
    db_path = root / "profiles/fixture/state.db"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("DROP TABLE hosted_room_owed_revokes")
    _, result = execute(root, "0.23.1")
    assert not result.owed
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT 1 FROM hosted_room_owed_revokes").fetchall() == []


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
