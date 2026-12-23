import hashlib
import json
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import Boot, Memory
from hermes_upgrade.routines.local_adopt_untracked_compression import ROUTINE, VARIANTS

POLICY = "gateway.local_policy.v1:"
LEGACY = "gateway.local_legacy.v1:"


@pytest.fixture(params=VARIANTS, ids=lambda variant: variant.since)
def variant(request):
    return request.param


@pytest.fixture(scope="module")
def machine():
    return Machine.current()


@pytest.fixture
def boot(variant, machine):
    return PassState(variant.since, Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext),
                     machine, invocation=Boot(True, "default", "/abs/home"))


def schema(db):
    db.execute("PRAGMA synchronous=OFF")  # test-only: no fsync per autocommit fixture row
    db.executescript("""
        CREATE TABLE sessions(id TEXT PRIMARY KEY, session_key TEXT, chat_id TEXT, user_id TEXT,
            parent_session_id TEXT, model_config TEXT, source TEXT, created_source TEXT,
            ended_at REAL, end_reason TEXT, started_at REAL, last_activity_at REAL,
            runtime_revision INTEGER DEFAULT 7);
        CREATE INDEX children ON sessions(parent_session_id);
        CREATE TABLE messages(session_id TEXT, timestamp REAL);
        CREATE INDEX idx_messages_session ON messages(session_id);
        CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT,
            PRIMARY KEY(scope,session_key));
        CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE session_admissions(target_session_id TEXT, status TEXT);
    """)


def seed(db, sid="p", *, home="/abs/home", namespace="main", native=False):
    if native:
        payload = json.dumps([home, "élise", "one"], separators=(",", ":"))
        sid = "local-" + hashlib.sha256(payload.encode()).hexdigest()
    route = f"agent:{namespace}:local:dm:{sid}"
    entry = {"updated_at": "2026-03-10", "created_at": "2026-02-02", "session_key": route,
             "session_id": sid, "origin": {"user_id": "élise", "platform": "local", "chat_id": sid},
             "extra": 9}
    receipt = {"session_id": sid, "profile_id": home, "principal_id": "élise", "entry": entry,
               "route": route, "request_id": "one", "lineage": [sid], "policy": {}, "more": ["雪"]}
    if not native:
        receipt["legacy_session_id"] = sid
        proof = {k: receipt[k] for k in ("session_id", "profile_id", "principal_id", "legacy_session_id")}
        db.execute("INSERT INTO state_meta VALUES(?,?)", (LEGACY + sid, json.dumps(proof)))
    db.execute("INSERT INTO state_meta VALUES(?,?)", (POLICY + sid, json.dumps(receipt)))
    for scope in ("", "other"):
        db.execute("INSERT INTO gateway_routing VALUES(?,?,?)",
                   (scope, route, json.dumps({"session_id": sid, "distinct": "雪"})))
    for child, parent in [(sid, None), ("c", sid), ("d", "c")]:
        db.execute("""INSERT INTO sessions(id,session_key,chat_id,user_id,parent_session_id,source,
                        ended_at,end_reason) VALUES(?,?,?,'élise',?,'cli',?,?)""",
                   (child, route, sid, parent, None if child == "d" else 2,
                    None if child == "d" else "compression"))
    return receipt


def save(db, receipt):
    db.execute("UPDATE state_meta SET value=? WHERE key=?",
               (json.dumps(receipt), POLICY + receipt["session_id"]))


def check(db, variant, boot, due):
    before = db.total_changes
    assert variant.pending(db, boot) is due
    assert db.total_changes == before
    variant.run(db, boot)
    assert db.total_changes == before + (3 if due else 0)
    assert not variant.pending(db, boot)
    variant.run(db, boot)
    assert db.total_changes == before + (3 if due else 0)


def test_exact_carry(db, variant, boot):
    schema(db)
    receipt = seed(db)
    db.execute("INSERT INTO state_meta VALUES(?, 'broken')", (POLICY + "a",))
    other = db.execute("SELECT * FROM state_meta WHERE key!=?", (POLICY + "p",)).fetchall()
    route = db.execute("SELECT * FROM gateway_routing WHERE scope='other'").fetchone()
    check(db, variant, boot, True)
    receipt["entry"]["session_id"] = "d"
    receipt["lineage"] = ["p", "c", "d"]
    expected = json.dumps(receipt, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert db.execute("SELECT value FROM state_meta WHERE key=?", (POLICY + "p",)).fetchone() == (expected,)
    assert db.execute("SELECT * FROM state_meta WHERE key!=?", (POLICY + "p",)).fetchall() == other
    assert db.execute("SELECT * FROM gateway_routing WHERE scope='other'").fetchone() == route
    assert db.execute("SELECT entry_json FROM gateway_routing WHERE scope=''").fetchone() == (
        '{"distinct":"雪","session_id":"d"}',)
    assert db.execute("SELECT id,runtime_revision FROM sessions ORDER BY id").fetchall() == [
        ("c", 7), ("d", 7), ("p", 8)]


@pytest.mark.parametrize("damage", [
    "UPDATE sessions SET user_id='else' WHERE id='d'",
    "UPDATE sessions SET chat_id='else' WHERE id='c'",
    "UPDATE sessions SET session_key='else' WHERE id='c'",
    "UPDATE sessions SET session_key='else',source='yuanbao' WHERE id='p'",
    "UPDATE sessions SET end_reason='compression' WHERE id='d'; "
    "UPDATE sessions SET parent_session_id='d' WHERE id='p'",
    "DELETE FROM gateway_routing WHERE scope=''",
    "UPDATE gateway_routing SET entry_json='{}'",
    "UPDATE gateway_routing SET entry_json='malformed'",
    "UPDATE gateway_routing SET entry_json=json_object('session_id','c')",
    "UPDATE state_meta SET value='bad' WHERE key='gateway.local_policy.v1:p'",
    "DELETE FROM state_meta WHERE key='gateway.local_legacy.v1:p'",
    "UPDATE state_meta SET value=json_set(value,'$.principal_id','else') "
    "WHERE key='gateway.local_legacy.v1:p'",
    "DROP TABLE gateway_routing", "DROP TABLE state_meta", "DROP INDEX idx_messages_session",
    "ALTER TABLE sessions DROP COLUMN runtime_revision", "ALTER TABLE sessions DROP COLUMN model_config",
    "ALTER TABLE gateway_routing DROP COLUMN entry_json",
])
def test_refuses(db, boot, variant, damage):
    schema(db)
    seed(db)
    db.executescript(damage)
    check(db, variant, boot, False)


@pytest.mark.parametrize(("field", "bad"), [
    ("origin.profile", "default"), ("origin.platform", "telegram"), ("origin.thread_id", "else"),
    ("origin.chat_id", "wrong"), ("origin.user_id", "wrong"), ("session_key", "agent:x:local:dm:p"),
    ("created_at", "bad"), ("updated_at", None), ("metadata", 42),
])
def test_entry(db, variant, boot, field, bad):
    schema(db)
    receipt = seed(db)
    entry = receipt["entry"]
    if field.startswith("origin."):
        entry = entry["origin"]
    entry[field.split(".")[-1]] = bad
    save(db, receipt)
    check(db, variant, boot, False)


@pytest.mark.parametrize("launch", [Boot(False, "default", "/abs/home"), Boot(True, None, "/abs/home")])
def test_unknown(db, variant, boot, launch):
    schema(db)
    seed(db)
    boot.invocation = launch
    check(db, variant, boot, False)


@pytest.mark.parametrize("native", [False, True])
def test_moved(db, variant, boot, native):
    schema(db)
    receipt = seed(db, home="/before", native=native)
    del receipt["lineage"]
    save(db, receipt)
    check(db, variant, boot, variant.since not in {"0.22.3", "0.22.6"})


def test_request_hash(db, variant, boot):
    schema(db)
    receipt = seed(db, native=True)
    assert variant.pending(db, boot)
    receipt["request_id"] = "two"
    save(db, receipt)
    check(db, variant, boot, False)


def test_typed_binding_requires_policy(db, variant, boot):
    schema(db)
    receipt = seed(db)
    del receipt["policy"]
    save(db, receipt)
    check(db, variant, boot, variant.since in {"0.22.3", "0.22.6", "0.23.1"})


@pytest.mark.parametrize("policy", [None, [], "text", 7, {"model": None}])
def test_stored_policy_is_carried_not_checked(db, variant, boot, policy):
    # v1.0.2:gateway/session_local_adoption.py:26-49, persistence/sqlite/authority/_local.py:143-154: the
    # binding keeps the policy as stored; only the restore after the catch-up validates it.
    schema(db)
    receipt = seed(db)
    receipt["policy"] = policy
    save(db, receipt)
    check(db, variant, boot, True)
    stored = json.loads(db.execute("SELECT value FROM state_meta WHERE key=?", (POLICY + "p",)).fetchone()[0])
    assert stored == receipt | {"entry": receipt["entry"] | {"session_id": "d"}, "lineage": ["p", "c", "d"]}
    routed = dict(db.execute("SELECT scope, entry_json FROM gateway_routing"))
    assert json.loads(routed[""]) == {"session_id": "d", "distinct": "雪"}
    assert json.loads(routed["other"])["session_id"] == "p"
    assert db.execute("SELECT runtime_revision FROM sessions WHERE id='p'").fetchone() == (8,)


def test_worker_boundary(db, variant, boot):
    schema(db)
    seed(db)
    db.execute("UPDATE sessions SET created_source='subagent' WHERE id='c'")
    check(db, variant, boot, variant.since != "0.23.6")


def test_preferred_sibling(db, variant, boot):
    schema(db)
    seed(db)
    db.execute("INSERT INTO sessions(id,parent_session_id,started_at) VALUES('other','p',500)")
    db.execute("UPDATE sessions SET created_source='subagent' WHERE id='c'")
    db.execute("UPDATE sessions SET model_config=? WHERE id='c'", ('{"_chat_adopted":true}',))
    check(db, variant, boot, True)


@pytest.mark.parametrize("reset", ["p", "wrong"])
def test_existing_reset(db, variant, boot, reset):
    schema(db)
    receipt = seed(db)
    receipt["entry"]["session_id"] = "c"
    receipt["lineage"].append("c")
    save(db, receipt)
    db.execute("UPDATE gateway_routing SET entry_json=json_object('session_id','c')")
    db.execute("UPDATE sessions SET end_reason='session_reset' WHERE id='p'")
    db.execute("UPDATE sessions SET model_config=json_object('_reset_from',?) WHERE id='c'", (reset,))
    check(db, variant, boot, reset == "p")


@pytest.mark.parametrize("reason", ["idle", "queued", "started", "unknown", "close", "settled"])
def test_boot_filter(db, variant, boot, reason):
    schema(db)
    seed(db)
    db.execute("UPDATE sessions SET end_reason='idle' WHERE id='p'")
    if reason == "close":
        db.execute("INSERT INTO state_meta VALUES('gateway.viewer_close.v1:p','{}')")
    else:
        db.execute("INSERT INTO session_admissions VALUES('p',?)", (reason,))
    calls = []
    db.set_trace_callback(calls.append)
    try:
        check(db, variant, boot, False)  # idle parents never have a preferred compression step
    finally:
        db.set_trace_callback(None)
    read = any("SELECT value FROM state_meta WHERE key=" in statement for statement in calls)
    assert read == (variant.since == "0.22.3" or reason not in {"idle", "settled"})


def test_missing_admissions(db, variant, boot):
    schema(db)
    seed(db)
    db.execute("DROP TABLE session_admissions")
    check(db, variant, boot, variant.since == "0.22.3")


@pytest.mark.parametrize("table", ["gateway_routing", "state_meta", "sessions"])
def test_statement_escapes(db, variant, boot, table):
    schema(db)
    seed(db)
    before = list(db.iterdump())
    db.execute(f"CREATE TRIGGER broken BEFORE UPDATE ON {table} BEGIN SELECT RAISE(FAIL,'failed'); END")
    with pytest.raises(StopMember), sqlitex.transaction(db):
        variant.run(db, boot)
    db.execute("DROP TRIGGER broken")
    assert list(db.iterdump()) == before
    boot.ctx.owe.assert_called_once_with("damaged", "G18: Local compression adoption failed.")
    assert variant.pending(db, boot)


def test_long_chain(db, variant, boot):
    schema(db)
    receipt = seed(db)
    db.execute("UPDATE sessions SET end_reason='compression' WHERE id='d'")
    with sqlitex.transaction(db):
        for i in range(1001):
            db.execute("""INSERT INTO sessions(id,parent_session_id,end_reason,session_key,chat_id,user_id)
                        VALUES(?,?,'compression',?,'p','élise')""",
                       (str(i), str(i - 1) if i else "d", receipt["route"]))
    check(db, variant, boot, True)
    saved = db.execute("SELECT value FROM state_meta WHERE key=?", (POLICY + "p",)).fetchone()[0]
    assert json.loads(saved)["lineage"] == ["p", "c", "d", *map(str, range(1001))]


def test_slots():
    assert ROUTINE == "local-adopt-untracked-compression"
    assert [v.since for v in VARIANTS] == ["0.22.3", "0.22.6", "0.23.1", "0.23.3", "0.23.6"]


@pytest.mark.parametrize(("secondary", "namespace", "profile", "due"), [
    (False, "main", None, True), (False, "main~", "main", False),
    (True, "main~", None, True), (True, "main~", "main", True),
    (True, "main~", "default", False), (True, "main", None, False),
])
def test_named_home(db, boot, variant, secondary, namespace, profile, due):
    schema(db)
    boot.invocation = Boot(True, "main", "/abs/home", launch=not secondary)
    receipt = seed(db, namespace=namespace)
    if profile:
        receipt["entry"]["origin"]["profile"] = profile
        save(db, receipt)
    check(db, variant, boot, due)


def test_rechecks_when_route_moves(db, boot, variant):
    schema(db)
    seed(db)
    assert variant.pending(db, boot)
    db.execute("DELETE FROM gateway_routing WHERE scope=''")
    check(db, variant, boot, False)


def test_shared_source(db, boot, variant):
    schema(db)
    receipt = seed(db)
    receipt["entry"]["origin"]["shared_session"] = True
    save(db, receipt)
    check(db, variant, boot, variant.since in {"0.22.3", "0.22.6"})


def test_writer_only_json_failure_escapes(db, boot, variant):
    schema(db)
    seed(db)
    db.execute("UPDATE state_meta SET value='malformed' WHERE key='gateway.local_legacy.v1:p'")
    assert not variant.pending(db, boot)
    with pytest.raises(StopMember):
        variant.run(db, boot)
    boot.ctx.owe.assert_called_once()


@pytest.mark.parametrize("variant", [VARIANTS[-1]])
def test_final_target(db, boot):
    schema(db)
    seed(db)
    boot.target = "1.0.2"
    check(db, VARIANTS[-1], boot, True)


@pytest.mark.parametrize("field", ["more", "policy", "entry"])
def test_expected_comparison(db, boot, variant, field):
    schema(db)
    receipt = seed(db)
    reads = 0

    def between_reads(statement):
        nonlocal reads
        if statement.startswith("SELECT value FROM state_meta WHERE key='gateway.local_policy.v1:"):
            reads += 1
            if reads == 2:
                if field == "entry":
                    del receipt[field]
                else:
                    receipt[field] = {"changed": 1}
                save(db, receipt)

    db.set_trace_callback(between_reads)
    try:
        variant.run(db, boot)
    finally:
        db.set_trace_callback(None)
    assert reads == 2
    typed = variant.since in {"0.23.3", "0.23.6"}
    if field == "more" and typed:
        receipt["entry"]["session_id"] = "d"
        receipt["lineage"] = ["p", "c", "d"]
    value = db.execute("SELECT value FROM state_meta WHERE key=?", (POLICY + "p",)).fetchone()[0]
    assert json.loads(value) == receipt


def test_earlier_refusal_does_not_skip_valid_neighbor(db, boot, variant):
    schema(db)
    seed(db)
    db.execute("INSERT INTO state_meta VALUES(?, '[]')", (POLICY + "a",))
    db.execute("INSERT INTO state_meta VALUES(?, '{}')", (POLICY + "b",))
    check(db, variant, boot, True)
    boot.ctx.owe.assert_not_called()
