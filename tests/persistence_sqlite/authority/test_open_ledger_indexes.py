"""The ledger keeps settled admissions and executions for good, so its lookups of open work, of one request id and of
steered inputs read an index, on a new store and on one written before the indexes existed, and answer as a scan does.
"""

import itertools
import json
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority import _admission_owner as owner
from persistence.sqlite.authority._admission_store import recover_session_inputs
from persistence.sqlite.authority._runtime import _linked_worker_execution
from persistence.sqlite.workers._gateway import has_live_worker

INDEXES = ("idx_session_admissions_open", "idx_session_admissions_steering", "idx_session_admissions_request",
           "idx_worker_executions_open")
STATUSES = ("queued", "started", "unknown", "terminal")
EPOCH = 7


def _fill(path):
    """Every status and outcome under every principal, one epoch old and one current, on three sessions."""
    with closing(sqlite3.connect(path)) as raw:
        raw.execute("INSERT OR REPLACE INTO runtime_epoch VALUES(1, ?, 'i')", (EPOCH,))
        raw.executemany("INSERT INTO sessions(id, source, started_at) VALUES(?, 'cli', 1.0)", [("a",), ("b",), ("c",)])
        cells = itertools.product(STATUSES, ("api", "local", "cron-owner"), ("a", "b"), (EPOCH - 1, EPOCH), range(2))
        for number, (status, principal, target, epoch, copy) in enumerate(cells):
            outcome = ("steering", "completed")[copy] if status == "terminal" else None
            raw.execute(
                "INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, lineage_json,"
                " payload_json, payload_digest, intent, status, outcome, owner_epoch, generation)"
                " VALUES(?, ?, ?, ?, ?, '{}', 'd', 'queue', ?, ?, ?, 1)",
                (f"adm-{number}", f"r-{status}-{epoch}-{copy}", principal, target, json.dumps([target, "c"]), status,
                 outcome, epoch))
        for number, (status, kind, epoch) in enumerate(itertools.product(
                ("registered", "running", "unknown", "terminal"), ("compute", "cron"), (EPOCH - 1, EPOCH))):
            raw.execute("INSERT INTO worker_executions VALUES(?, 'c', ?, ?, 1, ?, 'd', 0)",
                        (f"exec-{number}", kind, epoch, status))
        raw.commit()


@pytest.fixture(params=("new", "upgraded"))
def holder(request, tmp_path):
    path = tmp_path / "state.db"
    StoreHolder(path).close()
    _fill(path)
    if request.param == "upgraded":
        with closing(sqlite3.connect(path)) as raw:
            for name in INDEXES:
                raw.execute(f"DROP INDEX {name}")
            raw.commit()
    with closing(StoreHolder(path)) as store:
        yield store


def _plans(holder, call):
    """The plan of every ledger statement *call* runs, on whichever connection runs it."""
    statements = []
    with holder._read_ctx() as reader:  # nested reads on this thread reuse this connection
        for conn in (reader, holder._conn):
            conn.set_trace_callback(statements.append)
        try:
            call()
        finally:
            for conn in (reader, holder._conn):
                conn.set_trace_callback(None)
        ledger = [sql for sql in dict.fromkeys(statements)
                  if ("session_admissions" in sql or "worker_executions" in sql) and "WHERE admission_id" not in sql]
        return {sql: [row[3] for row in reader.execute("EXPLAIN QUERY PLAN " + sql)] for sql in ledger}


LOOKUPS = {
    "pending targets": lambda h: owner.pending_targets(h, statuses=frozenset({"queued", "unknown"})),
    "pending targets of one principal": lambda h: owner.pending_targets(
        h, statuses=frozenset({"queued"}), principal_id="api"),
    "any open row": lambda h: owner.has_pending(h, statuses=frozenset({"queued", "started"})),
    "unknown rows": lambda h: [row["admission_id"] for row in owner.list_unknown(h)],
    "one request id": lambda h: [row["admission_id"] for row in owner.match_admissions(h, request_id="r-terminal-7-1")],
    "one principal's request id": lambda h: [row["admission_id"] for row in owner.match_admissions(
        h, request_id="r-queued-7-0", principal_id="api")],
    "an execution's admissions": lambda h: [row["admission_id"] for row in h._execute_write(
        lambda conn: _linked_worker_execution(conn, "a", 1, EPOCH, ("started", "unknown")))],
    "live worker": has_live_worker,
    "recovery": lambda h: recover_session_inputs(h, epoch=EPOCH),
}


@pytest.mark.parametrize("name", LOOKUPS)
def test_no_ledger_lookup_reads_settled_rows(holder, name):
    plans = _plans(holder, lambda: LOOKUPS[name](holder))
    assert plans
    for sql, plan in plans.items():
        # A pass over a partial index of open rows reads only open rows.
        scans = [step for step in plan if step.startswith("SCAN") and "json_each" not in step and "_open" not in step]
        assert not scans, (sql, plan)


def _answers(holder):
    return {name: lookup(holder) for name, lookup in LOOKUPS.items()}


def _ledger(holder):
    return [[tuple(row) for row in holder._read_all(f"SELECT * FROM {table} ORDER BY 1")]
            for table in ("session_admissions", "worker_executions")]


def test_lookups_and_recovery_answer_as_without_the_indexes(holder, tmp_path):
    other = tmp_path / "scans" / "state.db"
    other.parent.mkdir()
    StoreHolder(other).close()
    _fill(other)
    with closing(StoreHolder(other)) as scanning:
        scanning._execute_write(lambda conn: [conn.execute(f"DROP INDEX {name}") for name in INDEXES] and None)
        assert _answers(holder) == _answers(scanning)
        assert _ledger(holder) == _ledger(scanning)


@pytest.mark.parametrize("size", range(1, 5))
def test_every_status_set_finds_its_rows(holder, size):
    rows = holder._read_all("SELECT target_session_id, principal_id, status FROM session_admissions")
    for statuses in map(frozenset, itertools.combinations(STATUSES, size)):
        for principal in (None, "api"):
            expected = {row[0] for row in rows if row[2] in statuses and principal in (None, row[1])}
            assert owner.pending_targets(holder, statuses=statuses, principal_id=principal) == expected
        for target in ("a", "b", "c"):
            assert owner.has_pending(holder, session_ids=(target,), statuses=statuses) == any(
                row[0] == target and row[2] in statuses for row in rows)


def test_a_reused_request_id_is_still_refused(holder):
    from persistence.core.errors import AuthorityRefusal
    refuse = lambda target: owner._one_target(target, "r-queued-7-0", holder._conn, client_key=False)
    with pytest.raises(AuthorityRefusal):
        refuse("c")
