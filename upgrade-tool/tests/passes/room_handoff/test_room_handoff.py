import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_handoff import BINDING, VARIANTS

IDENTITY = "a" * 32
LOCAL = f"install:{IDENTITY}"
FENCE = f"{LOCAL}:gateway-store"
TARGETS = [target for target, passes in plan.PLANS.items() if "room-handoff" in passes]




def sql(path, statement, params=()):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        return db.execute(statement, params).fetchall()


def fixture(root):
    (root / "install_id").write_text(IDENTITY.upper() + "\n", encoding="utf-8-sig")
    (root / "gateway_state.json").write_text("{}", encoding="utf-8")
    source, dest = root / "shared-state.db", root / "state.db"
    for path in (source, dest):
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE hosted_rooms(room_id TEXT PRIMARY KEY, name TEXT, members_json TEXT,
                    authority_gateway_id TEXT, authority_epoch INTEGER, next_seq INTEGER, event_bytes INTEGER,
                    revision INTEGER, created_at REAL, updated_at REAL, disbanded_at REAL);
                CREATE TABLE hosted_room_events(room_id TEXT REFERENCES hosted_rooms(room_id), seq INTEGER,
                    event_id TEXT, kind TEXT, actor_json TEXT, authority_epoch INTEGER, payload_json TEXT,
                    created_at REAL, PRIMARY KEY(room_id,seq));
                CREATE TABLE hosted_room_retired_ids(room_id TEXT PRIMARY KEY, retired_at REAL);
            """)
    sql(dest, "CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)")
    mirror(root)
    sql(
        source,
        "CREATE TABLE hosted_room_legacy_imports(source TEXT PRIMARY KEY, imported_at REAL, rooms INT)",
    )
    sql(source, "INSERT INTO hosted_room_legacy_imports VALUES('state.db', 4, 0)")
    return source, dest


def mirror(root, text=None):
    """The gateway's own routing mirror: the launch evidence of gateway.md:299 (round 15)."""
    (root / "sessions").mkdir(exist_ok=True)
    (root / "sessions/sessions.json").write_text(text or (
        '{"k":{"session_key":"k","session_id":"s","created_at":"2026-01-01T00:00:00",'
        '"updated_at":"2026-01-01T00:00:00"}}'), encoding="utf-8")


def add(path, room, gateway=LOCAL, *, epoch=1, disbanded=None):
    sql(
        path,
        "INSERT INTO hosted_rooms VALUES (?,?,'[]',?,?,1,0,1,1,1,?)",
        (room, room, gateway, epoch, disbanded),
    )


def execute(root, target, *, family="linux", user=57, ticks=None):
    def now():
        assert ticks is not None, "no clock read is expected"
        return datetime.fromtimestamp(next(ticks), UTC)

    registry = Registry(
        plan.PLANS,
        plan.PASSES,
        {
            "room-handoff": replace(
                BINDING,
                machine=replace(Machine.current(), family=family, user_id=user, now=now),
            )
        },
        VARIANTS,
    )
    steps = registry.steps(target)
    assert [s.id for s in steps] == ["room-handoff"]
    reporter = Mock(spec=Reporter)
    installation = discover(root)
    previous = RELEASES[RELEASES.index(target) - 1]
    result = run(
        installation, [Migration(previous, target, steps)], reporter=reporter, evidence=detect(installation)
    )
    return [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list], result.owed


@pytest.mark.parametrize("target", TARGETS)
def test_source_fence_target_claim_and_common_receipt(tmp_path, target):
    source, dest = fixture(tmp_path)
    add(source, "a")
    add(source, "b", FENCE, epoch=2)  # interrupted after source commit
    add(source, "c", "foreign")
    add(source, "retired", FENCE, epoch=2)
    add(source, "gone", disbanded=1)
    sql(dest, "INSERT INTO hosted_room_retired_ids VALUES ('retired',10)")
    sql(source, "CREATE TABLE hosted_room_router_claims(room_id TEXT PRIMARY KEY)")
    sql(source, "INSERT INTO hosted_room_router_claims VALUES ('a')")
    ticks = iter([15, 25])
    assert execute(tmp_path, target, ticks=ticks) == ([False], ())
    assert next(ticks, None) is None
    assert sql(
        source,
        "SELECT authority_gateway_id,authority_epoch,next_seq,event_bytes FROM hosted_rooms"
        " WHERE room_id='a'",
    ) == [(FENCE, 2, 2, 0)]
    assert sql(
        dest, "SELECT room_id,authority_gateway_id,authority_epoch,next_seq FROM hosted_rooms ORDER BY 1"
    ) == [
        ("a", LOCAL, 3, 3),
        ("b", LOCAL, 3, 2),
    ]
    assert sql(source, "SELECT room_id,handed_at FROM hosted_room_gateway_handoffs ORDER BY 1") == [
        ("a", 25),
        ("b", 25),
        ("retired", 25),
    ]
    assert sql(dest, "SELECT key,value FROM state_meta ORDER BY 1") == [
        ("gateway.hosted.owner.v1:a", "uid:57"),
        ("gateway.hosted.owner.v1:b", "uid:57"),
    ]
    contents = sql(
        dest,
        "SELECT seq,event_id,kind,actor_json,payload_json,created_at FROM hosted_room_events"
        " WHERE room_id='a' ORDER BY seq",
    )
    assert [(seq, kind, event_at) for seq, _, kind, _, _, event_at in contents] == [
        (1, "authority.lost", 15),
        (2, "authority.claimed", 25),
    ]
    for seq, event, kind, actor, payload, _ in contents:
        assert event == f"system:authority-{kind.split('.')[-1]}:{seq + 1}"
        assert json.loads(actor) == {"kind": "system", "id": "authority-control"}
        assert json.loads(payload) == {
            "authority_epoch": seq + 1,
            "previous_gateway_id": LOCAL if seq == 1 else FENCE,
            "authority_gateway_id": FENCE if seq == 1 else LOCAL,
        }
    claims = sql(dest, "SELECT name FROM sqlite_master WHERE name='hosted_room_router_claims'")
    assert bool(claims) == (target in {"0.22.6", "0.22.7"})
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in (source, dest)]
    assert execute(tmp_path, target) == ([True], ())
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in (source, dest)] == before


def test_desired_state_alone_does_not_fence_source(tmp_path):
    source, dest = fixture(tmp_path)
    add(source, "untouched")
    (tmp_path / "sessions/sessions.json").unlink()
    (tmp_path / "gateway_state.json").write_text('{"desired_state":"running"}', encoding="utf-8")
    before = source.read_bytes(), dest.read_bytes()
    execute(tmp_path, "1.0.2")  # The test clock must not be read.
    assert (source.read_bytes(), dest.read_bytes()) == before


def test_empty_scan_writes_only_source_ddl_and_never_asks_clock(tmp_path):
    source, dest = fixture(tmp_path)
    before = dest.read_bytes(), dest.stat().st_mtime_ns
    assert execute(tmp_path, "0.22.6") == ([False], ())
    assert sql(source, "SELECT * FROM hosted_room_gateway_handoffs") == []
    assert (dest.read_bytes(), dest.stat().st_mtime_ns) == before
    assert execute(tmp_path, "0.22.6") == ([True], ())


def test_missing_or_unreadable_identity_does_not_guess(tmp_path):
    source, _ = fixture(tmp_path)
    add(source, "a")
    (tmp_path / "install_id").write_bytes(b"\xff")
    before = source.read_bytes()
    _, owed = execute(tmp_path, "1.0.2")
    assert any("G13" in item.message for item in owed)
    assert source.read_bytes() == before


def test_unsettled_forward_import_cannot_fence(tmp_path):
    source, dest = fixture(tmp_path)
    add(source, "a")
    sql(source, "DELETE FROM hosted_room_legacy_imports")
    before = [p.read_bytes() for p in (source, dest)]
    _, owed = execute(tmp_path, "1.0.2")
    assert any("G11" in item.message for item in owed)
    assert [p.read_bytes() for p in (source, dest)] == before


def test_known_target_is_receipted_without_claim_or_rebinding(tmp_path):
    source, dest = fixture(tmp_path)
    add(source, "known", FENCE, epoch=2)
    add(source, "new", FENCE, epoch=2)
    add(dest, "known", "foreign", epoch=7)
    assert execute(tmp_path, "1.0.2", family="win32", user="S-1-5-21-99", ticks=iter([10])) == ([False], ())
    assert sql(
        dest, "SELECT authority_gateway_id,authority_epoch FROM hosted_rooms WHERE room_id='known'"
    ) == [
        ("foreign", 7),
    ]
    assert sql(dest, "SELECT key,value FROM state_meta") == [
        ("gateway.hosted.owner.v1:new", "sid:S-1-5-21-99")
    ]
    assert sql(source, "SELECT room_id FROM hosted_room_gateway_handoffs ORDER BY 1") == [
        ("known",),
        ("new",),
    ]


def test_destination_failure_preserves_fence_and_retries_without_reappending(tmp_path):
    source, dest = fixture(tmp_path)
    add(source, "a")
    sql(
        dest,
        """CREATE TRIGGER trg_hosted_room_work_records_refuse BEFORE INSERT ON hosted_rooms
                 BEGIN SELECT RAISE(ABORT, 'fixture refusal'); END""",
    )
    ticks = iter([15, 25])
    _, owed = execute(tmp_path, "0.23.0", ticks=ticks)
    assert next(ticks, None) is None
    # v1.0.2:gateway/hosted_rooms_gateway_import.py:103-121,127-144: failed copy, no receipt.
    assert len(owed) == 1 and owed[0].kind == "damaged"
    assert owed[0].message.startswith("G11:")
    assert "shared-state.db" in owed[0].message and " state.db" in owed[0].message
    assert sql(source, "SELECT * FROM hosted_rooms") == [("a", "a", "[]", FENCE, 2, 2, 0, 2, 1, 15, None)]
    assert sql(source, "SELECT room_id,seq,kind,authority_epoch,created_at FROM hosted_room_events") == [
        ("a", 1, "authority.lost", 2, 15),
    ]
    assert sql(source, "SELECT * FROM hosted_room_gateway_handoffs") == []
    for table in ("hosted_rooms", "hosted_room_events", "state_meta"):
        assert sql(dest, f"SELECT * FROM {table}") == []
    sql(dest, "DROP TRIGGER trg_hosted_room_work_records_refuse")
    assert execute(tmp_path, "0.23.0", ticks=iter([80])) == ([False], ())
    assert sql(dest, "SELECT kind,created_at FROM hosted_room_events ORDER BY seq") == [
        ("authority.lost", 15),
        ("authority.claimed", 80),
    ]


def test_later_source_component_vetoes_handoff(tmp_path):
    source, dest = fixture(tmp_path)
    add(source, "a")
    sql(source, "CREATE INDEX idx_hosted_room_events_cursor ON hosted_room_events(room_id,seq)")
    sql(source, "CREATE INDEX idx_hosted_room_events_kind ON hosted_room_events(room_id,kind,seq)")
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in (source, dest)]
    assert execute(tmp_path, "0.22.6") == ([True], ())
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in (source, dest)] == before


def test_crash_recovers_both_placements(tmp_path):
    source, dest = fixture(tmp_path)
    add(source, "a")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from test_room_handoff import execute; "
            "execute(Path(sys.argv[1]), '0.22.6', ticks=iter([15, 25]))",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        check=False,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    assert sql(source, "SELECT handed_at FROM hosted_room_gateway_handoffs") == [(25,)]
    assert sql(dest, "SELECT authority_epoch FROM hosted_rooms") == [(3,)]
    assert execute(tmp_path, "0.22.6") == ([True], ())


@pytest.mark.parametrize(("target", "receipted"), [("0.23.2", False), ("0.23.3", True)])
def test_claim_of_missing_copy_follows_persistence_split(tmp_path, target, receipted):
    source, dest = fixture(tmp_path)
    add(source, "a", FENCE, epoch=2)
    sql(
        dest,
        """CREATE TRIGGER trg_hosted_room_work_records_skip BEFORE INSERT ON hosted_rooms
                 BEGIN SELECT RAISE(IGNORE); END""",
    )
    _, owed = execute(tmp_path, target, ticks=iter([10]))
    assert bool(owed) is not receipted
    assert sql(source, "SELECT room_id FROM hosted_room_gateway_handoffs") == ([("a",)] if receipted else [])
    assert sql(dest, "SELECT * FROM state_meta") == []


@pytest.mark.parametrize("target", ["0.22.6", "1.0.2"])
@pytest.mark.parametrize(
    "evidence", ["ledger", "routing-rows", "metadata-only-mirror", "unsafe-mirror", "bom-ok"])
def test_launch_premise_evidence(tmp_path, target, evidence):
    """gateway.md:299 (round 15): a ledger (from 0.21.1) or routing rows that repair-profiles can move
    (from 0.22.1) do not establish a gateway boot alone; only a recognized mirror entry does."""
    source, dest = fixture(tmp_path)
    (tmp_path / "sessions/sessions.json").unlink()
    add(source, "live")
    if evidence == "ledger":
        sql(dest, "CREATE TABLE delivery_obligations(id INTEGER)")
        sql(dest, "INSERT INTO delivery_obligations VALUES (1)")
    elif evidence == "routing-rows":
        sql(dest, "CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT,"
                  " updated_at REAL)")
        sql(dest, "INSERT INTO gateway_routing VALUES ('', 'agent:main:x:dm:1', '{}', 1)")
    elif evidence == "metadata-only-mirror":
        mirror(tmp_path, '{"_README":{"session_key":"k","session_id":"s","created_at":"2026-01-01T00:00:00",'
                         '"updated_at":"2026-01-01T00:00:00"}}')
    elif evidence == "unsafe-mirror":
        mirror(tmp_path, '{"k":{"session_key":"k","session_id":"../s","created_at":"2026-01-01T00:00:00",'
                         '"updated_at":"2026-01-01T00:00:00"}}')
    else:
        mirror(tmp_path, "\ufeff" + '{"k":{"session_key":"k","session_id":"s",'
                         '"created_at":"2026-01-01T00:00:00","updated_at":"2026-01-01T00:00:00"}}')
    before = source.read_bytes(), dest.read_bytes()
    execute(tmp_path, target, ticks=iter(range(100, 200)) if evidence == "bom-ok" else None)
    fenced = sql(source, "SELECT authority_gateway_id FROM hosted_rooms WHERE room_id='live'") == [(FENCE,)]
    assert fenced == (evidence == "bom-ok")
    if evidence != "bom-ok":
        assert (source.read_bytes(), dest.read_bytes()) == before

# v1.0.2:gateway/run_bootstrap.py:693-705,959; gateway/session_persistence.py:827-855.
@pytest.mark.parametrize("case", ["blocked-root", "linked-parent", "broken-gateway-json"])
def test_root_launch_selection(tmp_path, case):
    root = tmp_path / "root"
    root.mkdir()
    source, dest = fixture(root)
    add(source, "a")
    if case == "blocked-root":
        (root / "profiles_run_elsewhere").mkdir()
        (root / "profiles_run_elsewhere/default.json").write_bytes(b"{}")
    elif case == "linked-parent":
        peer = tmp_path / "peer"
        (root / "sessions").rename(peer)
        try:
            (root / "sessions").symlink_to(peer, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {exc}")
    else:
        # v1.0.2:gateway/config_loader.py:27-39 falls back to empty legacy config.
        (root / "gateway.json").write_bytes(b"{")
    before = source.read_bytes(), dest.read_bytes()
    _, owed = execute(root, "1.0.2", ticks=iter([10, 20]))
    assert not owed
    if case == "broken-gateway-json":
        assert sql(source, "SELECT authority_epoch FROM hosted_rooms") == [(2,)]
        assert sql(dest, "SELECT authority_epoch FROM hosted_rooms") == [(3,)]
    else:
        assert (source.read_bytes(), dest.read_bytes()) == before

def test_unknown_listener_does_not_authorize_handoff(tmp_path):
    # v1.0.2:gateway/run_runtime_listener.py:52-88. No injected environment proof here.
    source, dest = fixture(tmp_path)
    add(source, "a")
    (tmp_path / "config.yaml").write_bytes(b"gateway: {api_port: '${UNRESOLVED_PORT}'}")
    before = source.read_bytes(), dest.read_bytes()
    assert execute(tmp_path, "1.0.2") == ([True], ())
    assert (source.read_bytes(), dest.read_bytes()) == before

@pytest.mark.parametrize("key", ["shared-state.db", "state.db"])
def test_staging_failure_rolls_back_both_stores(tmp_path, monkeypatch, key):
    # v1.0.2:gateway/hosted_rooms_gateway_import.py:103-121 catches DB errors, not tool staging.
    source, dest = fixture(tmp_path)
    add(source, "a")
    before = source.read_bytes(), dest.read_bytes()
    failure = OSError("staging medium failed")
    store = View.store

    def stage(home, path):
        if path == key:
            raise failure
        return store(home, path)

    monkeypatch.setattr(View, "store", stage)
    with pytest.raises(MigrationRolledBackError) as caught:
        execute(tmp_path, "1.0.2", ticks=iter([10, 20]))
    assert caught.value.__cause__ is failure
    assert (source.read_bytes(), dest.read_bytes()) == before


# v1.0.2:gateway/hosted_rooms_gateway_import.py:127-144: ready retries start's failed copy.
def test_ready_repairs_first_copy_without_debt(tmp_path, monkeypatch):
    source, dest = fixture(tmp_path)
    add(source, "a")
    sql(dest, """CREATE TRIGGER refuse_once BEFORE INSERT ON hosted_rooms WHEN first_attempt()
                 BEGIN SELECT RAISE(ABORT, 'first copy'); END""")
    attempts = iter([True, False])
    store = View.store

    def stage(home, path):
        db = store(home, path)
        if path == "state.db":
            db.create_function("first_attempt", 0, lambda: next(attempts))
        return db

    monkeypatch.setattr(View, "store", stage)
    assert execute(tmp_path, "1.0.2", ticks=iter([10, 20])) == ([False], ())
    assert sql(source, "SELECT * FROM hosted_room_gateway_handoffs") == [("a", 20)]
    assert sql(dest, "SELECT kind,authority_epoch FROM hosted_room_events ORDER BY seq") == [
        ("authority.lost", 2), ("authority.claimed", 3),
    ]
