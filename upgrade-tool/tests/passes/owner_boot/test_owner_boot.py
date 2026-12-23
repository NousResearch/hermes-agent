import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib import rowid
from hermes_upgrade.passes import launch, owner_boot, owner_boot_desktop, plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot import BINDING, NOTICES, VARIANTS
from hermes_upgrade.passes.owner_boot_desktop import ecmascript_trim
from hermes_upgrade.routines.sessions_compression_source import stamp

PASS = "owner-boot"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
PAIRS = [pair for target in TARGETS for pair in harness.pass_pairs(PASS, target)]
GATEWAY = TARGETS[TARGETS.index("0.22.1"):]  # data order: 0.22.2 precedes 0.22.1 and has no gateway caller
DESKTOP = TARGETS[: TARGETS.index("0.22.1")]
SEEDLESS = ("0.20.6", "0.21.0")  # before Electron scores the profiles' stores
# The cells the five routines write, and nothing else of the store: schema, pragmas and every other
# table are state-open's and the other passes' (a pair whose target has a newer schema still has the
# source's here, because only this pass runs). A column grant never owns a row's existence.
_RECEIPT_KEYS = ("gateway.local_policy.v1:", "gateway.local_legacy.v1:", "gateway.viewer_close.v1:")
_COLUMNS = {
    "sessions": (
        "profile_name", "created_source", "title", "title_source", "hidden", "runtime_revision",
        "session_key", "source", "user_id", "chat_id", "chat_type", "thread_id", "display_name",
        "origin_json", "transport_profile",
    ),
    "gateway_routing": ("entry_json",),
}


def _owned(root: Path, target: str) -> list[harness.Owned]:
    # A column the staged source schema lacks is not a cell of this pass: state-open adds it. The
    # Desktop start owns the profile_name of the one store it serves: the seed has no active_profile, so
    # the root before 0.21.1 and, beside the seed's named profile, no store after it (deviation S02).
    # An Owned path is relative to its home, so the seed's row ids tell the named store's rows apart.
    desktop = target in DESKTOP
    owned = []
    for path in sorted(root.glob("state.db")) + sorted(root.glob("profiles/*/state.db")):
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            have = {t: {r[1] for r in db.execute(f"PRAGMA table_info({t})")} for t in _COLUMNS}
        cells = {t: [c for c in cols if c in have[t] and not (desktop and c == "profile_name")]
                 for t, cols in _COLUMNS.items()}
        owned.append(harness.Owned(
            path.relative_to(root).as_posix(), columns=cells,
            rows={"state_meta": lambda r: str(r["key"]).startswith(_RECEIPT_KEYS)},
        ))
    if target in SEEDLESS:
        owned.append(harness.Owned(
            "state.db", columns={"sessions": ["profile_name"]},
            rows={"sessions": lambda r: not str(r["id"]).startswith("profile-")},
        ))
    return owned


ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]
# A proved root gateway start (tests/passes/test_launch.py ROUTE; gateway/session.py mirror).
ROUTE = {
    "session_key": "agent:main:google_chat:spaces/room", "session_id": "session-1",
    "created_at": "2026-08-13T12:00:00+00:00", "updated_at": "2026-08-13T12:00:00+00:00",
}
SCHEMA = """
    CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, created_source TEXT, end_reason TEXT,
        parent_session_id TEXT, model_config TEXT, session_key TEXT, ended_at REAL, last_activity_at REAL,
        started_at REAL, profile_name TEXT, title TEXT);
    CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, timestamp REAL);
    CREATE INDEX idx_messages_session ON messages(session_id, timestamp);
    CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT);
    INSERT INTO sessions(id, end_reason, ended_at, started_at) VALUES ('root', 'compression', 2, 1);
    INSERT INTO sessions(id, parent_session_id, created_source, started_at, profile_name)
        VALUES ('tip', 'root', 'cli', 3, 'other');
"""


@pytest.fixture(autouse=True)
def _stock_environment(monkeypatch):
    # The tests model the stock launch environment (LAUNCH-ENV=A), as tests/passes/test_launch.py does.
    monkeypatch.setattr(launch, "_authored_env", lambda home, target, machine: {})


def _image(root: Path) -> dict:
    return {k: v for k, v in harness.snapshot(root).items() if k.partition("/")[0] != ".upgrade"}


def execute(root: Path, target: str, *, owed=()) -> list[bool]:
    planned = {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}
    only = Registry(planned, plan.PASSES, {PASS: BINDING}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, only.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    assert tuple((o.home, o.kind) for o in result.owed) == tuple(owed)
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _store(home: Path, script: str = SCHEMA) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(home / "state.db", autocommit=True)) as db:
        db.executescript(script)
    return home / "state.db"


def _rows(path: Path, sql: str = "SELECT id, profile_name, created_source FROM sessions ORDER BY id") -> list:
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        return db.execute(sql).fetchall()


def _serve(root: Path) -> None:
    (root / "sessions").mkdir(parents=True, exist_ok=True)
    (root / "sessions" / "sessions.json").write_text(json.dumps({"route": ROUTE}))


def test_plan_matches_the_card() -> None:
    slots = {(s.routine, s.since) for t in TARGETS for s in plan.PLANS[t][PASS]}
    assert {(v.routine, v.since) for v in VARIANTS} == slots
    assert TARGETS[0] == "0.20.6" and TARGETS[-1] == "1.0.2"
    # 0.22.2 precedes 0.22.1 in data order and keeps the Desktop-only owner variant.
    assert [s.since for s in plan.PLANS["0.22.2"][PASS]] == ["0.20.6"]
    order = [s.routine for s in plan.PLANS["1.0.2"][PASS]]
    assert order == [
        "sessions-owner-profile", "sessions-compression-source", "gateway-release-handed-off-receipts",
        "gateway-displace-superseded-bot-title", "local-adopt-untracked-compression",
        "gateway-forget-finished-closes",
    ]
    # OB-C1: the close cleanup starts at 0.23.6 and is each later start's last slot.
    closing_at = [t for t in TARGETS if plan.PLANS[t][PASS][-1].routine == "gateway-forget-finished-closes"]
    assert closing_at == ["0.23.6", "1.0.0", "1.0.1", "1.0.2"]
    assert set(NOTICES) == {"gateway-lane-identity", "gateway-lane-title", "state-backfills-worker-edge"}


@pytest.mark.parametrize("target", GATEWAY)
def test_proved_root_start_stamps_owner_and_source(tmp_path: Path, target: str) -> None:
    root = tmp_path / "home"
    path = _store(root)
    _serve(root)
    source = RELEASES.index(target) >= RELEASES.index("0.22.3")
    assert not all(execute(root, target))
    assert _rows(path) == [("root", "default", "cli" if source else None), ("tip", "other", "cli")]
    assert all(execute(root, target))


@pytest.mark.parametrize("target", DESKTOP)
@pytest.mark.parametrize("gateway", [False, True])
def test_desktop_start_stamps_the_root_store(tmp_path: Path, target: str, gateway: bool) -> None:
    # Ruling Q6 and v2026.8.27:apps/desktop/src/api/sessions.ts:45-52,249-293: no gateway evidence is needed.
    root = tmp_path / "home"
    path = _store(root)
    if gateway:
        _serve(root)
    assert not all(execute(root, target))
    assert _rows(path) == [("root", "default", None), ("tip", "other", "cli")]  # no other slot yet
    assert all(execute(root, target))


def _profile(root: Path, name: str = "work") -> Path:
    path = _store(root / "profiles" / name)
    (root / "profiles" / name / "SOUL.md").write_text("identity")
    return path


@pytest.mark.parametrize("target", DESKTOP)
@pytest.mark.parametrize(("selected", "first", "seeded"), [
    # first: 0.20.6 and 0.21.0, where the CLI alone reads the file (v2026.8.27:hermes_cli/main.py:650-657).
    # seeded: Electron reads it first and otherwise scores the stores by size and age, which nothing stored
    # settles beside a named profile's store (v2026.9.7:apps/desktop/electron/profile-migration.ts:77-206).
    (None, "root", None), (b"default\n", "root", None), (b"", "root", None), (b" work\n", "work", "work"),
    (b"Work", "work", None), (b"\xff\xfe", "root", None), (b"\xef\xbb\xbfwork", None, "work"),
    (b"absent", None, None), (b"root", None, None), (b"../work", None, None),
])
def test_desktop_start_stamps_only_the_store_it_serves(
    tmp_path: Path, target: str, selected: bytes | None, first: str | None, seeded: str | None,
) -> None:
    root = tmp_path / "home"
    stores = {"root": _store(root), "work": _profile(root)}
    if selected is not None:
        (root / "active_profile").write_bytes(selected)
    stamped = first if target in SEEDLESS else seeded
    assert all(execute(root, target)) is (stamped is None)
    names = {"root": "default", "work": "work"}
    assert {k: _rows(p)[0][1] for k, p in stores.items()} == {
        k: names[k] if k == stamped else None for k in stores
    }


# ECMA-262: WhiteSpace (TAB, VT, FF, ZWNBSP and category Zs) and LineTerminator (LF, CR, LS, PS).
_TRIMMED = {*range(0x09, 0x0E), 0x20, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F,
            0x3000, 0xFEFF}


def test_ecmascript_trim_table() -> None:
    # Every code point: v2026.9.7:apps/desktop/electron/profile-migration.ts:88 is String.prototype.trim().
    assert {c for c in range(0x110000) if ecmascript_trim(f"{chr(c)}work{chr(c)}") == "work"} == _TRIMMED
    assert not _TRIMMED & {0x85, *range(0x1C, 0x20), 0x180E, 0x200B}
    every = "".join(map(chr, sorted(_TRIMMED)))
    assert ecmascript_trim(f"{every}a{every}b{every}") == f"a{every}b"


@pytest.mark.parametrize("target", [t for t in DESKTOP if t not in SEEDLESS])
@pytest.mark.parametrize(("raw", "due"), [
    ("\u00a0work\u00a0", True), ("\u2028work\u2029", True), ("\ufeff\u3000work\r\n", True),
    ("\x85work\x85", False), ("\x1cwork\x1f", False), ("\u200bwork", False), ("wo\u00a0rk", False),
])
def test_desktop_pin_is_trimmed_as_electron_trims_it(
    tmp_path: Path, target: str, raw: str, due: bool,
) -> None:
    # OB-01-TRIM: a name Electron does not accept leaves the choice to the store scores (S02).
    root = tmp_path / "home"
    path, named = _store(root), _profile(root)
    (root / "active_profile").write_bytes(raw.encode())
    execute(root, target)
    assert [_rows(p)[0][1] for p in (path, named)] == [None, "work" if due else None]


def test_desktop_cli_keeps_its_own_trim(tmp_path: Path) -> None:
    # v2026.8.27:hermes_cli/main.py:650-657 is Python's str.strip(): U+0085 goes, U+FEFF stays.
    root = tmp_path / "home"
    path = _profile(root)
    (root / "active_profile").write_bytes("\x85work\x1c".encode())
    execute(root, "0.21.0")
    assert _rows(path)[0][1] == "work"


FAILURES = [PermissionError(13, "x"), OSError(5, "x"), OSError(40, "x"), ValueError("x")]


@pytest.mark.parametrize("error", FAILURES)
@pytest.mark.parametrize("target", ["0.21.0", "0.21.1"])
def test_unreadable_desktop_evidence_ends_in_no_stamp(
    tmp_path: Path, monkeypatch, target: str, error: Exception,
) -> None:
    root = tmp_path / "home"
    path = _store(root)
    monkeypatch.setattr(owner_boot_desktop, "_sticky", Mock(side_effect=error))
    assert all(execute(root, target))
    assert _rows(path)[0][1] is None


@pytest.mark.parametrize("target", ["0.20.6", "0.21.0", "0.21.3", "0.21.4", "0.22.2"])
def test_desktop_start_refuses_a_deleted_or_unidentified_profile(tmp_path: Path, target: str) -> None:
    root = tmp_path / "home"
    path = _profile(root)
    (root / "active_profile").write_text("work")
    (root / "profiles" / ".deleted").mkdir()
    (root / "profiles" / ".deleted" / "work").write_text("")
    execute(root, target)
    # v2026.8.31:hermes_cli/profiles.py:2517: the tombstone is read from 0.21.0.
    assert _rows(path)[0][1] == ("work" if target == "0.20.6" else None)


def test_desktop_start_with_storeless_profile_still_serves_the_root(tmp_path: Path) -> None:
    root = tmp_path / "home"
    path = _store(root)
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "profiles" / "work" / "SOUL.md").write_text("identity")
    execute(root, "0.21.1")
    assert _rows(path)[0][1] == "default"


@pytest.mark.parametrize(("target", "raw", "due"), [
    ("0.21.1", b"\xff", True), ("0.21.5", b"\xef\xbb\xbfdefault", False),
    ("0.21.6", b"\xef\xbb\xbfdefault", True),
    ("0.22.2", b"../work", False),
])
def test_desktop_start_without_a_pinned_name_follows_the_cli(
    tmp_path: Path, target: str, raw: bytes, due: bool,
) -> None:
    root = tmp_path / "home"
    path = _store(root)
    (root / "active_profile").write_bytes(raw)
    execute(root, target)
    assert _rows(path)[0][1] == ("default" if due else None)


@pytest.mark.parametrize("target", ["0.22.1", "0.22.6", "1.0.2"])
def test_no_proved_gateway_start_writes_nothing(tmp_path: Path, target: str) -> None:
    # Ruling F3: never an assumed default-home boot; a store and a named profile alone prove nothing.
    root = tmp_path / "home"
    _store(root)
    _store(root / "profiles" / "work")
    before = _image(root)
    assert all(execute(root, target))
    assert _image(root) == before


@pytest.mark.parametrize("target", ["0.22.1", "0.23.3", "1.0.2"])
@pytest.mark.parametrize("multiplex", [False, True])
def test_named_home_is_stamped_only_when_the_root_process_serves_it(
    tmp_path: Path, target: str, multiplex: bool,
) -> None:
    root = tmp_path / "home"
    _store(root)
    named = _store(root / "profiles" / "work")
    _serve(root)
    if multiplex:
        (root / "config.yaml").write_text("gateway: {multiplex_profiles: true}\n")
    execute(root, target)
    assert _rows(root / "state.db")[0][1] == "default"
    assert _rows(named)[0][1] == ("work" if multiplex else None)


def test_absent_store_is_not_created(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    _serve(root)
    before = _image(root)
    assert all(execute(root, "1.0.2"))
    assert _image(root) == before


def test_store_without_sessions_is_left_alone(tmp_path: Path) -> None:
    root = tmp_path / "home"
    _store(root, "CREATE TABLE other(x)")
    _serve(root)
    before = _image(root)
    assert all(execute(root, "1.0.2"))
    assert _image(root) == before


LATE = """
    CREATE TABLE sessions(id TEXT PRIMARY KEY, session_key TEXT, source TEXT, user_id TEXT, chat_id TEXT,
        chat_type TEXT, thread_id TEXT, display_name TEXT, origin_json TEXT, transport_profile TEXT,
        title TEXT, title_source TEXT, hidden INTEGER, end_reason TEXT, ended_at REAL, started_at REAL,
        last_activity_at REAL, parent_session_id TEXT, model_config TEXT, created_source TEXT,
        profile_name TEXT DEFAULT 'default', archived INTEGER, auto_archived INTEGER,
        runtime_revision INTEGER DEFAULT 7);
    CREATE UNIQUE INDEX idx_sessions_title_unique ON sessions(title) WHERE title NOTNULL;
    CREATE TABLE messages(session_id TEXT, timestamp REAL);
    CREATE INDEX idx_messages_session ON messages(session_id);
    CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT,
        PRIMARY KEY(scope, session_key));
    CREATE TABLE session_admissions(target_session_id TEXT, status TEXT);
"""
LATE_TARGETS = ["0.22.6", "0.23.1", "0.23.3", "0.23.6", "1.0.2"]


def _late(root: Path, rows: list[tuple[str, tuple]]) -> Path:
    path = _store(root, LATE)
    _serve(root)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        for sql, args in rows:
            db.execute(sql, args)
    return path


@pytest.mark.parametrize("target", LATE_TARGETS)
@pytest.mark.parametrize("served", [True, False])
def test_handed_off_receipt_is_released_through_the_engine(tmp_path: Path, target: str, served: bool) -> None:
    root = tmp_path / "home"
    receipt = {"route": "local", "entry": {"session_id": "T"}, "lineage": ["O", "T"]}
    path = _late(root, [
        ("INSERT INTO sessions(id, session_key, source, title, title_source, hidden) VALUES (?,?,?,?,?,?)",
         ("O", "local", "gui", "Mine", "user", 1)),
        ("INSERT INTO sessions(id, session_key, source, user_id, chat_id, title, title_source, hidden)"
         " VALUES (?,?,?,?,?,?,?,?)", ("T", "remote", "telegram", "principal", "room", "Auto", "llm", 0)),
        ("INSERT INTO state_meta VALUES (?,?)", ("gateway.local_policy.v1:O", json.dumps(receipt))),
        ("INSERT INTO state_meta VALUES (?,?)", ("gateway.local_legacy.v1:O", "binding")),
        ("INSERT INTO state_meta VALUES (?,?)", ("gateway.local_policy.v1:Other", "{}")),
    ])
    if not served:
        (root / "sessions" / "sessions.json").unlink()
    before = _image(root)
    assert all(execute(root, target)) is not served
    if not served:
        assert _image(root) == before
        return
    sessions = "SELECT id, session_key, source, user_id, chat_id, title, title_source, hidden FROM sessions"
    assert _rows(path, sessions + " ORDER BY id") == [
        ("O", "remote", "telegram", "principal", "room", None, "user", 1),
        ("T", "remote", "telegram", "principal", "room", "Mine", "user", 1),
    ]
    assert _rows(path, "SELECT key FROM state_meta ORDER BY key") == [("gateway.local_policy.v1:Other",)]
    assert all(execute(root, target))


@pytest.mark.parametrize("target", LATE_TARGETS)
def test_superseded_bot_title_is_displaced_through_the_engine(tmp_path: Path, target: str) -> None:
    root = tmp_path / "home"
    route = "agent:main:telegram:dm:42"
    entry = {"session_key": route, "session_id": "R", "created_at": "2026-01-01", "updated_at": "2026-01-02"}
    scope = str((root / "sessions").resolve())
    path = _late(root, [
        ("INSERT INTO sessions(id, title, title_source, hidden, created_source, source, session_key,"
         " end_reason, ended_at)"
         " VALUES ('S','Bot Chat','auto',1,'gui','telegram','previous','compression',2)", ()),
        ("INSERT INTO sessions(id, parent_session_id, session_key, source) VALUES ('T','S',?,'telegram')",
         (route,)),
        ("INSERT INTO sessions(id, title, session_key) VALUES ('R','other',?)", (route,)),
        ("INSERT INTO gateway_routing VALUES (?,?,?)", (scope, route, json.dumps(entry))),
    ])
    (root / "sessions" / "sessions.json").write_text(json.dumps({route: entry}))
    assert not all(execute(root, target))
    assert _rows(path, "SELECT title, title_source, hidden FROM sessions WHERE id = 'S'") == [
        ("Bot Chat (telegram S)", "user", 0),
    ]
    assert all(execute(root, target))


def _entry(route: str, sid: str = "R") -> dict:
    return {"session_key": route, "session_id": sid, "created_at": "2026-01-01", "updated_at": "2026-01-02",
            "origin": {"platform": "telegram", "chat_id": "42"}}


def _titled(home: Path, route: str) -> Path:
    store = _store(home, LATE)
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute("INSERT INTO sessions(id, title, created_source, source, session_key)"
                   " VALUES ('S','Bot Chat','gui','telegram',?)", (route,))
        db.execute("INSERT INTO sessions(id, source, session_key) VALUES ('R','telegram',?)", (route,))
    return store


def _index(home: Path, route: str) -> None:
    (home / "sessions").mkdir(exist_ok=True)
    (home / "sessions" / "sessions.json").write_text(json.dumps({route: _entry(route)}))
    with closing(sqlite3.connect(home / "state.db", autocommit=True)) as db:
        db.execute("INSERT INTO gateway_routing VALUES (?,?,?)",
                   (str((home / "sessions").resolve()), route, json.dumps(_entry(route))))


@pytest.mark.parametrize("target", LATE_TARGETS)
@pytest.mark.parametrize("route", ["agent:work:telegram:dm:42", "agent:other:telegram:dm:42"])
def test_served_secondary_title_is_displaced_from_the_launch_index(
    tmp_path: Path, target: str, route: str,
) -> None:
    # v1.0.2:gateway/session_authority.py:1885-1890, gateway/session.py:945-953 (OB-02).
    root = tmp_path / "home"
    _store(root, LATE)
    named = _titled(root / "profiles" / "work", route)
    (root / "profiles" / "work" / "SOUL.md").write_text("identity")
    (root / "config.yaml").write_text("gateway: {multiplex_profiles: true}\n")
    _index(root, route)
    index = _rows(root / "state.db", "SELECT * FROM gateway_routing")
    mirror = (root / "sessions" / "sessions.json").read_bytes()
    execute(root, target)
    own = route.startswith("agent:work:")
    assert _rows(named, "SELECT title FROM sessions WHERE id='S'") == [
        ("Bot Chat (telegram S)" if own else "Bot Chat",),
    ]
    assert _rows(root / "state.db", "SELECT * FROM gateway_routing") == index
    assert (root / "sessions" / "sessions.json").read_bytes() == mirror
    assert _rows(named, "SELECT * FROM gateway_routing") == []


@pytest.mark.parametrize("target", LATE_TARGETS)
def test_standalone_named_title_is_displaced_from_its_own_index(
    tmp_path: Path, monkeypatch, target: str,
) -> None:
    # An independent named start needs a launch fact the installation does not hold; grant exactly that.
    monkeypatch.setattr(launch, "gateway_launch_home",
                        lambda home, target, **kw: None if home.is_root else home)
    root = tmp_path / "home"
    route = "agent:main:telegram:dm:42"
    unserved = _titled(root, route)
    named = _titled(root / "profiles" / "work", route)
    _index(root / "profiles" / "work", route)
    execute(root, target)
    title = "SELECT title FROM sessions WHERE id='S'"
    assert _rows(named, title) == [("Bot Chat (telegram S)",)]
    assert _rows(unserved, title) == [("Bot Chat",)]


def test_a_chain_past_the_hop_cap_is_swept_once_per_start(tmp_path: Path) -> None:
    # OB-03: the binding re-probes after progress; that is not a second start.
    root = tmp_path / "home"
    path = _store(root)
    _serve(root)
    with closing(sqlite3.connect(path)) as db:
        db.execute("DELETE FROM sessions")
        db.executemany(
            "INSERT INTO sessions(id,parent_session_id,started_at,end_reason,created_source)"
            " VALUES (?,?,?,?,?)",
            [(f"s{i}", f"s{i - 1}" if i else None, i, "compression" if i < 1001 else None,
              "cli" if i == 1001 else None) for i in range(1002)])
        db.commit()
    ends = "SELECT id, created_source FROM sessions WHERE id IN ('s0','s1','s1001') ORDER BY id"
    assert not all(execute(root, "0.22.3"))
    assert _rows(path, ends) == [("s0", None), ("s1", "cli"), ("s1001", "cli")]
    assert not all(execute(root, "0.22.4"))  # the next release's start sweeps again
    assert _rows(path, ends) == [("s0", "cli"), ("s1", "cli"), ("s1001", "cli")]
    assert all(execute(root, "0.22.5"))


@pytest.mark.parametrize("target", ["0.23.5", "0.23.6", "1.0.0", "1.0.1", "1.0.2"])
def test_finished_viewer_close_is_dropped_from_0_23_6(tmp_path: Path, target: str) -> None:
    root = tmp_path / "home"
    receipt = json.dumps({"route": "local", "entry": {"session_id": "T"}})
    path = _late(root, [
        ("CREATE TABLE worker_executions(session_id TEXT, status TEXT)", ()),
        ("INSERT INTO sessions(id, session_key, source, ended_at, end_reason) VALUES (?,?,?,?,?)",
         ("T", "local", "cli", 2, "agent_close")),
        ("INSERT INTO state_meta VALUES ('gateway.local_policy.v1:O',?)", (receipt,)),
        ("INSERT INTO state_meta VALUES ('gateway.viewer_close.v1:O','{}')", ()),
    ])
    due = target != "0.23.5"
    assert all(execute(root, target)) is not due
    keys = [k for (k,) in _rows(path, "SELECT key FROM state_meta ORDER BY key")]
    assert keys == ["gateway.local_policy.v1:O", *([] if due else ["gateway.viewer_close.v1:O"])]
    assert all(execute(root, target))


@pytest.mark.parametrize("target", ["0.22.3", *LATE_TARGETS])
def test_untracked_compression_is_adopted_through_the_engine(tmp_path: Path, target: str) -> None:
    root = tmp_path / "home"
    home = str(root.resolve())
    route = "agent:main:local:dm:p"
    entry = {"updated_at": "2026-03-10", "created_at": "2026-02-02", "session_key": route, "session_id": "p",
             "origin": {"user_id": "u", "platform": "local", "chat_id": "p"}}
    receipt = {"session_id": "p", "profile_id": home, "principal_id": "u", "entry": entry, "route": route,
               "request_id": "one", "lineage": ["p"], "policy": {}, "legacy_session_id": "p"}
    proof = {k: receipt[k] for k in ("session_id", "profile_id", "principal_id", "legacy_session_id")}
    child = ("INSERT INTO sessions(id, session_key, chat_id, user_id, parent_session_id, source, ended_at,"
             " end_reason) VALUES (?,?,'p','u',?,'cli',?,?)")
    path = _late(root, [
        ("INSERT INTO state_meta VALUES (?,?)", ("gateway.local_legacy.v1:p", json.dumps(proof))),
        ("INSERT INTO state_meta VALUES (?,?)", ("gateway.local_policy.v1:p", json.dumps(receipt))),
        ("INSERT INTO gateway_routing VALUES ('',?,?)", (route, json.dumps({"session_id": "p"}))),
        (child, ("p", route, None, 2, "compression")),
        (child, ("c", route, "p", 2, "compression")),
        (child, ("d", route, "c", None, None)),
    ])
    assert not all(execute(root, target))
    policy = "SELECT value FROM state_meta WHERE key = 'gateway.local_policy.v1:p'"
    stored = json.loads(_rows(path, policy)[0][0])
    assert stored["lineage"] == ["p", "c", "d"] and stored["entry"]["session_id"] == "d"
    assert json.loads(_rows(path, "SELECT entry_json FROM gateway_routing WHERE scope = ''")[0][0]) == {
        "session_id": "d",
    }
    revisions = _rows(path, "SELECT id, runtime_revision FROM sessions ORDER BY id")
    assert revisions == [("c", 7), ("d", 7), ("p", 8)]
    assert all(execute(root, target))


def _notice(root: Path, name: str, target: str, home: str = "root") -> list[str]:
    with readonly_views(discover(root)) as homes:
        root = next(h for h in homes if h.is_root)
        ctx = Mock(spec=api.StepContext, home=next(h for h in homes if h.id == home), root=root,
                   homes=homes, held=frozenset(), target=target)
        return [str(row_id) for row_id in NOTICES[name].entries(ctx)]


def test_worker_edge_notice(tmp_path: Path) -> None:
    root = tmp_path / "home"
    path = _store(root)
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == []
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("UPDATE sessions SET created_source = 'subagent' WHERE id = 'tip'")
    # The parent is unset beside a stamped worker child: the earlier step would have followed the edge.
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == ["root"]
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("UPDATE sessions SET created_source = 'gui' WHERE id = 'root'")
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == []
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("INSERT INTO state_meta VALUES ('gateway.local_policy.v1:root', ?)",
                   (json.dumps({"entry": {"session_id": "root"}}),))
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == ["root"]
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("UPDATE sessions SET model_config = '{\"_chat_adopted\": 1}' WHERE id = 'tip'")
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == []  # adopted: still followed


SUBS = """CREATE TABLE kanban_notify_subs(task_id TEXT NOT NULL, platform TEXT NOT NULL,
    chat_id TEXT NOT NULL, thread_id TEXT NOT NULL DEFAULT '', notifier_profile TEXT);"""


@pytest.mark.parametrize("board", ["kanban.db", "kanban/boards/side/kanban.db"])
@pytest.mark.parametrize(("platform", "chat", "profile", "due"), [
    ("tui", "root", None, True), ("local", "root", "default", True), ("TUI", "first", "", True),
    ("tui", "tip", None, False), ("tui", "elsewhere", None, False), ("telegram", "root", None, False),
    ("tui", "root", "work", False),
])
def test_worker_edge_notice_reads_board_subscriptions(
    tmp_path: Path, board: str, platform: str, chat: str, profile: str | None, due: bool,
) -> None:
    # OB-04, v1.0.2:hermes_cli/kanban_db_notify.py:275-292: the subscription lives in the board alone.
    root = tmp_path / "home"
    with closing(sqlite3.connect(_store(root), autocommit=True)) as db:
        db.execute("INSERT INTO sessions(id, end_reason, created_source, started_at)"
                   " VALUES ('first','compression','gui',0)")
        db.execute("UPDATE sessions SET created_source='gui', parent_session_id='first' WHERE id='root'")
        db.execute("UPDATE sessions SET created_source='subagent' WHERE id='tip'")
    path = root / board
    path.parent.mkdir(parents=True, exist_ok=True)
    if board != "kanban.db":
        (path.parent / "board.json").write_text("{}")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(SUBS)
        db.execute("INSERT INTO kanban_notify_subs(task_id, platform, chat_id, notifier_profile)"
                   " VALUES ('task',?,?,?)", (platform, chat, profile))
    before = _image(root)
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == (["root"] if due else [])
    assert _image(root) == before


def test_worker_edge_notice_reads_the_shared_board_for_a_named_home(tmp_path: Path) -> None:
    root = tmp_path / "home"
    _store(root)
    with closing(sqlite3.connect(_profile(root), autocommit=True)) as db:
        db.execute("UPDATE sessions SET created_source='gui' WHERE id='root'")
        db.execute("UPDATE sessions SET created_source='subagent' WHERE id='tip'")
    with closing(sqlite3.connect(root / "kanban.db", autocommit=True)) as db:
        db.executescript(SUBS)
        db.execute("INSERT INTO kanban_notify_subs VALUES ('task','tui','root','','work')")
    assert _notice(root, "state-backfills-worker-edge", "0.23.6", "profile:work") == ["root"]
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == []


def test_worker_edge_notice_tolerates_a_damaged_board(tmp_path: Path) -> None:
    root = tmp_path / "home"
    with closing(sqlite3.connect(_store(root), autocommit=True)) as db:
        db.execute("UPDATE sessions SET created_source='subagent' WHERE id='tip'")
    (root / "kanban.db").write_bytes(b"not a database, long enough to be read as a header" * 4)
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == ["root"]


@pytest.mark.parametrize(("source", "target", "due"), [
    ("yuanbao", "0.23.0", False), ("yuanbao", "0.23.1", True), ("feishu", "0.23.5", False),
    ("feishu", "0.23.6", True), ("feishu", "1.0.2", True), ("telegram", "1.0.2", False),
    ("example_lane", "1.0.2", False),  # never a lane of a carried release: nothing is "no longer" done
])
@pytest.mark.parametrize("home", ["root", "profile:work"])
def test_lane_notice_covers_a_title_the_target_can_no_longer_displace(
    tmp_path: Path, source: str, target: str, due: bool, home: str,
) -> None:
    # OB-06, docs/catalogue/gateway.md gateway-displace-superseded-bot-title: no receipt is involved.
    root = tmp_path / "home"
    route = f"agent:{'main' if home == 'root' else 'work'}:{source}:dm:42"
    _store(root, LATE)
    if home == "root":
        (root / "state.db").unlink()
    path = _titled(root if home == "root" else root / "profiles" / "work", route)
    _index(root, route)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("UPDATE sessions SET source=?", (source,))
    if home != "root":
        (root / "profiles" / "work" / "SOUL.md").write_text("identity")
        assert _notice(root, "gateway-lane-title", target, home) == []  # which process serves it is unknown
        (root / "config.yaml").write_text("gateway: {multiplex_profiles: true}\n")
    assert _notice(root, "gateway-lane-title", target, home) == (["S"] if due else [])
    assert _notice(root, "gateway-lane-identity", target, home) == []


def test_lane_title_notice_never_assumes_a_named_gateway(tmp_path: Path) -> None:
    # The named home's own index is the route's only if a gateway of its own runs, which nothing proves.
    root = tmp_path / "home"
    route = "agent:work:feishu:dm:42"
    _store(root, LATE)
    path = _titled(root / "profiles" / "work", route)
    (root / "profiles" / "work" / "SOUL.md").write_text("identity")
    _index(root / "profiles" / "work", route)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("UPDATE sessions SET source='feishu'")
    assert _notice(root, "gateway-lane-title", "0.23.6", "profile:work") == []


def _feishu(root: Path, mode: str) -> Path:
    route = "agent:main:feishu:dm:42"
    path = _titled(root, route)
    entry = json.dumps(_entry(route) | {"origin": {"platform": "feishu", "chat_id": "42"}})
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("UPDATE sessions SET source='feishu'")
        if mode in ("both", "row"):
            db.execute("INSERT INTO gateway_routing VALUES (?,?,?)",
                       (str(root.resolve() / "sessions"), route, entry))
        elif mode == "foreign":
            db.execute("INSERT INTO gateway_routing VALUES (?,?,?)",
                       (str(root.resolve() / "unconfigured-scope"), route, entry))
    if mode in ("both", "mirror"):
        (root / "sessions").mkdir()
        (root / "sessions" / "sessions.json").write_text(f'{{"{route}": {entry}}}')
    return path


@pytest.mark.parametrize(("mode", "due"), [
    ("both", True), ("row", True), ("mirror", True), ("foreign", False), ("none", False),
])
def test_lane_title_notice_reads_the_launch_scope_and_its_mirror(
    tmp_path: Path, mode: str, due: bool,
) -> None:
    # OB-06-ROUTE, v0.23.5:gateway/session_persistence.py:367-379,419-423,482-485,531-560.
    root = tmp_path / "home"
    path = _feishu(root, mode)
    before = _image(root)
    assert _notice(root, "gateway-lane-title", "0.23.5") == []
    assert _notice(root, "gateway-lane-title", "0.23.6") == (["S"] if due else [])
    assert _image(root) == before
    assert _rows(path, "SELECT title FROM sessions WHERE id='S'") == [("Bot Chat",)]


TITLE_OWED = (
    "root", "(b)",
    "The title of conversation S was left as it is because this release no longer renames it for that route.",
)


def _migrate(root: Path, source: str, target: str):
    planned = {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}
    only = Registry(planned, plan.PASSES, {PASS: BINDING}, VARIANTS,
                    notice_rows=plan.NOTICES, notice_predicates=NOTICES)
    migration = api.Migration(source, target, only.steps(target), notices=only.notices(target))
    installation = discover(root)
    return run(installation, [migration], reporter=Mock(spec=api.Reporter), evidence=detect(installation))


@pytest.mark.parametrize(("lane", "pair", "row", "mirror", "due"), [
    # v0.23.0 rejects a label no plugin platform can claim, so the mirror decides; v0.23.5 holds the row.
    ("yuanbao", ("0.23.0", "0.23.1"), {"platform": ["yuanbao"]}, {}, True),
    ("yuanbao", ("0.23.0", "0.23.1"), {"platform": None}, {}, True),
    ("yuanbao", ("0.23.0", "0.23.1"), {"platform": "some-plugin"}, {}, False),
    ("feishu", ("0.23.5", "0.23.6"), {"platform": ["feishu"]}, {}, False),
    # The loader files an entry under its outer key and never compares the embedded one.
    ("feishu", ("0.23.5", "0.23.6"), {"session_key": "agent:main:feishu:dm:41"}, None, True),
    ("feishu", ("0.23.5", "0.23.6"), None, {"session_key": "agent:main:feishu:dm:41"}, True),
])
def test_lane_title_notice_follows_the_last_loader(
    tmp_path: Path, lane: str, pair: tuple[str, str], row: dict | None, mirror: dict | None, due: bool,
) -> None:
    root = tmp_path / "home"
    route = f"agent:main:{lane}:dm:42"
    store = _titled(root, route)

    def entry(changes: dict) -> str:
        data = _entry(route)
        data["origin"]["platform"] = changes.get("platform", lane)
        return json.dumps(data | {k: v for k, v in changes.items() if k != "platform"})

    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute("UPDATE sessions SET source=?", (lane,))
        if row is not None:
            db.execute("INSERT INTO gateway_routing VALUES (?,?,?)",
                       (str((root / "sessions").resolve()), route, entry(row)))
    (root / "sessions").mkdir()
    index = root / "sessions" / "sessions.json"
    if mirror is not None:
        index.write_text(f"{{{json.dumps(route)}: {entry(mirror)}}}")
    before = _rows(store, "SELECT * FROM gateway_routing"), index.read_bytes() if index.exists() else None
    owed = _migrate(root, *pair).owed
    assert any("conversation S was left" in o.message for o in owed) is due
    assert _rows(store, "SELECT title FROM sessions WHERE id='S'") == [("Bot Chat",)]
    assert (_rows(store, "SELECT * FROM gateway_routing"),
            index.read_bytes() if index.exists() else None) == before


def test_lane_title_notice_is_reported_in_the_registered_words(tmp_path: Path) -> None:
    root = tmp_path / "home"
    _feishu(root, "mirror")
    assert [(o.home, o.kind, o.message) for o in _migrate(root, "0.23.5", "0.23.6").owed] == [TITLE_OWED]


@pytest.mark.parametrize(("sql", "due"), [
    ("SELECT 1", True),
    # Rejected by the loader: in neither index, the admitted mirror entry decides.
    ("UPDATE gateway_routing SET entry_json='{'", True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.updated_at','broken')", True),
    # Held for its unregistered platform: precedence over the mirror, no claim whatever it names.
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.origin.platform','not_installed')", False),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_id','S')", False),
])
def test_lane_title_notice_falls_back_as_the_tagged_loader_does(tmp_path: Path, sql: str, due: bool) -> None:
    # OB-06-ROUTE-FALLBACK, v0.23.5:gateway/session_persistence.py:419-438,458-468,531-563.
    root = tmp_path / "home"
    path = _feishu(root, "both")
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(sql)
    index = _rows(path, "SELECT * FROM gateway_routing")
    mirror = (root / "sessions/sessions.json").read_bytes()
    owed = [(o.home, o.kind, o.message) for o in _migrate(root, "0.23.5", "0.23.6").owed]
    assert owed == ([TITLE_OWED] if due else [])
    assert _rows(path, "SELECT title FROM sessions WHERE id='S'") == [("Bot Chat",)]
    assert _rows(path, "SELECT * FROM gateway_routing") == index
    assert (root / "sessions/sessions.json").read_bytes() == mirror


NOW = datetime(2026, 12, 22, tzinfo=UTC)
_AT, _HORIZON = int(NOW.timestamp()), 7 * 86400


@pytest.mark.parametrize(("key", "value", "due"), [
    (None, None, True),
    ("gateway.retired_session.v1.R", {"retired_at": _AT, "own": True}, True),  # the launch home's own R
    ("gateway.retired_session.v1.R", {"retired_at": _AT}, False),  # an earlier release's, for every route
    ("gateway.retired_route.v1.work:R", {"retired_at": _AT}, False),
    ("gateway.retired_route.v1.work:R", {"retired_at": 0}, False),  # a delete's fence never ages out
    ("gateway.retired_route.v1.other:R", {"retired_at": _AT}, True),
    ("gateway.retired_route.v1.work:R", {"retired_at": _AT - _HORIZON, "expires": True}, False),
    ("gateway.retired_route.v1.work:R", {"retired_at": _AT - _HORIZON - 1, "expires": True}, True),
])
def test_lane_title_notice_reads_fences_by_scope_and_age(
    tmp_path: Path, monkeypatch, key: str | None, value: dict | None, due: bool,
) -> None:
    # OB-06-ROUTE-FENCE, v0.23.5:persistence/sqlite/gateway/_routes.py:62-101.
    machine = replace(Machine.current(), now=lambda: NOW)
    monkeypatch.setattr(owner_boot, "Machine", Mock(current=lambda: machine))
    root = tmp_path / "home"
    route = "agent:work:feishu:dm:42"
    with closing(sqlite3.connect(_store(root, LATE), autocommit=True)) as db:
        if key:
            db.execute("INSERT INTO state_meta VALUES (?,?)", (key, json.dumps(value)))
    with closing(sqlite3.connect(_titled(root / "profiles" / "work", route), autocommit=True)) as db:
        db.execute("UPDATE sessions SET source='feishu'")
    (root / "profiles" / "work" / "SOUL.md").write_text("identity")
    (root / "config.yaml").write_text("gateway: {multiplex_profiles: true}\n")
    (root / "sessions").mkdir()
    entry = _entry(route) | {"origin": {"platform": "feishu", "chat_id": "42", "profile": "work"}}
    (root / "sessions" / "sessions.json").write_text(json.dumps({route: entry}))
    owed = [(o.home, o.kind, o.message) for o in _migrate(root, "0.23.5", "0.23.6").owed]
    assert owed == ([("profile:work", *TITLE_OWED[1:])] if due else [])


def _mixed(root: Path) -> Path:
    path = _store(root)
    _serve(root)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("DELETE FROM sessions")
        for parent, child in (("p-text", "child-a"), ("p-blob", b"child-b")):
            db.execute("INSERT INTO sessions(id,end_reason) VALUES (?,'compression')", (parent,))
            db.execute("INSERT INTO sessions(id,parent_session_id,created_source,model_config)"
                       " VALUES (?,?,'cli','malformed')", (child, parent))
    return path


STAMPED = "SELECT id, created_source FROM sessions WHERE end_reason='compression' ORDER BY id"


@pytest.mark.parametrize("target", ["0.22.3", "0.23.6", "1.0.2"])
def test_row_ids_of_two_storage_classes_are_both_stamped_and_named(tmp_path: Path, target: str) -> None:
    # OB-07-ROWIDS-MIXED: v0.22.3:hermes_state_compression.py:146-162,225-237 never compares ids.
    root = tmp_path / "home"
    path = _mixed(root)
    result = _migrate(root, RELEASES[RELEASES.index(target) - 1], target)
    assert result.completed == result.total == 1
    assert _rows(path, STAMPED) == [("p-blob", "cli"), ("p-text", "cli")]
    assert [(o.kind, o.message) for o in result.owed] == [(
        "damaged",
        "S11: state.db: unreadable lineage metadata was read as absent on session row(s) "
        "child-a, x'6368696c642d62'.",
    )]


@pytest.mark.parametrize("error", [TypeError("x"), OSError(5, "x"), sqlite3.OperationalError("x"),
                                   RuntimeError("x"), MemoryError()])
@pytest.mark.parametrize("fault", [(rowid, "_render"), (rowid, "_order"), (stamp, "_report"),
                                   (stamp, "_UNREADABLE_SQL")], ids=lambda f: f[1])
def test_no_failure_of_the_damage_report_reaches_the_pair(
    tmp_path: Path, monkeypatch, fault: tuple, error: Exception,
) -> None:
    # Rule 10a at the report boundary.
    root = tmp_path / "home"
    path = _mixed(root)
    monkeypatch.setattr(*fault, "SELECT broken" if fault[1].endswith("SQL") else Mock(side_effect=error))
    result = _migrate(root, "0.22.1", "0.22.3")
    assert result.completed == result.total == 1
    assert _rows(path, STAMPED) == [("p-blob", "cli"), ("p-text", "cli")]
    named = [o.message.partition("row(s) ")[2] for o in result.owed]
    assert named == (["whose IDs could not be shown: 2."] if fault[0] is rowid else [])


@pytest.mark.parametrize("error", [TypeError("x"), KeyError("x"), RuntimeError("x"), MemoryError()])
@pytest.mark.parametrize("fault", [
    (rowid, "_render"), (owner_boot, "_reader"), (owner_boot, "unresolved_title"), (owner_boot, "SessionId"),
    (owner_boot, "unresolved_lane_receipts"), (owner_boot, "chain_step_sql"), (owner_boot, "RowId"),
], ids=lambda f: f[1])
def test_no_failure_of_a_notice_reaches_the_pair(tmp_path: Path, monkeypatch, fault: tuple, error) -> None:
    root = tmp_path / "home"
    _feishu(root, "mirror")
    monkeypatch.setattr(*fault, Mock(side_effect=error))
    result = _migrate(root, "0.23.5", "0.23.6")
    assert result.completed == result.total == 1
    shown = [o.message for o in result.owed]
    if fault[1] == "_render":  # the notice stays, without the name
        assert shown == [TITLE_OWED[2].replace(" S ", " (its ID could not be shown) ")]
    else:
        lost = fault[1] in ("_reader", "unresolved_title", "SessionId")
        assert shown == ([] if lost else [TITLE_OWED[2]])


@pytest.mark.parametrize("error", FAILURES)
@pytest.mark.parametrize("method", ["info", "read_bytes", "store_exists", "store_reader", "location"])
@pytest.mark.parametrize("name", sorted(NOTICES))
def test_notices_treat_uninspectable_evidence_as_unknown(
    tmp_path: Path, name: str, method: str, error: Exception,
) -> None:
    root = tmp_path / "home"
    _feishu(root, "mirror")
    with readonly_views(discover(root)) as homes:
        (view,) = homes
        broken = Mock(wraps=view, id=view.id, is_root=True, profile=view.profile)
        getattr(broken, method).side_effect = error
        ctx = Mock(spec=api.StepContext, home=broken, root=broken, homes=(broken,), held=frozenset(),
                   target="0.23.6")
        assert list(NOTICES[name].entries(ctx)) == []


@pytest.mark.parametrize("error", [OSError(5, "x"), ValueError("x")])
def test_worker_edge_notice_survives_an_uninspectable_board_list(tmp_path: Path, monkeypatch, error) -> None:
    root = tmp_path / "home"
    with closing(sqlite3.connect(_store(root), autocommit=True)) as db:
        db.execute("UPDATE sessions SET created_source='subagent' WHERE id='tip'")
    monkeypatch.setattr(owner_boot, "existing_boards", Mock(side_effect=error))
    assert _notice(root, "state-backfills-worker-edge", "0.23.6") == ["root"]


@pytest.mark.parametrize("name", sorted(NOTICES))
def test_notices_tolerate_missing_or_damaged_stores(tmp_path: Path, name: str) -> None:
    root = tmp_path / "home"
    root.mkdir()
    assert _notice(root, name, "1.0.2") == []
    _store(root, "CREATE TABLE sessions(id TEXT)")
    assert _notice(root, name, "1.0.2") == []
    (root / "state.db").write_bytes(b"not a database, long enough to be read as a header" * 4)
    assert _notice(root, name, "1.0.2") == []


def test_lane_identity_notice_delegates_to_the_receipt_routine(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "home"
    _store(root)
    seen = []
    monkeypatch.setattr(
        owner_boot, "unresolved_lane_receipts", lambda db, target: seen.append(target) or ["owner-1"],
    )
    assert _notice(root, "gateway-lane-identity", "0.23.6") == ["owner-1"]
    assert seen == ["0.23.6"]


@pytest.mark.parametrize("pair", PAIRS)
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    owned = _owned(root, pair.to_release)
    execute(root, pair.to_release)
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release, owned=[*owned, *ENGINE])


def _owners(snapshot: dict) -> dict:
    return {
        (path, row["id"]): row.get("profile_name")
        for path, entry in snapshot.items() if PurePosixPath(path).name == "state.db"
        for row in entry.get("tables", {}).get("sessions", {}).get("rows", ())
    }


def test_golden_owner_stamp_of_the_named_store_is_the_drivers_own() -> None:
    # docs/golden/DRIVER.md calls backfill_null_session_profiles directly on root and profile at 0.20.6.
    # A Desktop start posts once, to its primary (the root here: test_golden compares its rows); the named
    # store's stamp is the driver's and stays with S02. No other golden pair changes an owner.
    (variant,) = [v for v in VARIANTS if (v.routine, v.since) == ("sessions-owner-profile", "0.20.6")]
    assert [d.id for d in variant.deviations] == ["S02"]
    stamped = []
    for pair in harness.pass_pairs(PASS, "0.20.6"):
        before = _owners(harness.expected(pair.lineage, pair.from_release))
        after = _owners(harness.expected(pair.lineage, pair.to_release))
        changed = {k: (before[k], after[k]) for k in before.keys() & after.keys() if before[k] != after[k]}
        if changed:
            stamped.append(pair.lineage)
            assert {(path == "state.db", v) for (path, _), v in changed.items()} == {
                (True, (None, "default")), (False, (None, "fixture")),
            }
    harness.expected.cache_clear()
    assert stamped == ["0.20.0", "0.20.1", "0.20.2", "0.20.3", "0.20.4", "0.20.5"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
@pytest.mark.parametrize("target", ["0.22.1", "1.0.2"])
def test_store_resolving_outside_its_home_is_not_served(tmp_path: Path, monkeypatch, target: str) -> None:
    # v0.22.1:gateway/run_runtime.py:44-47: the resolved database parent must be the reserved home.
    # The resolver itself does not represent a start over a linked store; the pass's own test of the
    # store's place is exercised with the start granted.
    monkeypatch.setattr(launch, "gateway_launch_home", lambda home, target, **kw: home)
    root = tmp_path / "home"
    real = _store(tmp_path / "elsewhere")
    root.mkdir()
    try:
        (root / "state.db").symlink_to(real)
    except OSError:
        pytest.skip("symbolic links are not permitted here")
    _serve(root)
    before = _rows(real)
    assert all(execute(root, target))
    assert (root / "state.db").is_symlink()
    assert _rows(root / "state.db") == _rows(real) == before
    assert before == [("root", None, None), ("tip", "other", "cli")]


def test_later_stages_through_final_release(tmp_path: Path) -> None:
    root = tmp_path / "home"
    path = _store(root)
    _serve(root)
    results = [all(execute(root, target)) for target in TARGETS]
    desktop, source = TARGETS.index("0.20.6"), TARGETS.index("0.22.3")
    assert results == [i not in (desktop, source) for i in range(len(TARGETS))]
    assert _rows(path) == [("root", "default", "cli"), ("tip", "other", "cli")]


def test_recovers_after_commit_intent(tmp_path: Path) -> None:
    target = "0.22.1"
    root = tmp_path / "home"
    path = _store(root)
    _serve(root)
    child = subprocess.run(
        [sys.executable, "-c", "from test_owner_boot import execute, launch, Path, sys; "
         "launch._authored_env = lambda home, target, machine: {}; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    assert _rows(path)[0][1] == "default"
    assert execute(root, target) == [True]
