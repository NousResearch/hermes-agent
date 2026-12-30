"""The typed columns of ``receipts`` (P2 A2): the provider's Python fill equals the decoded-key reading of the result,
and every write verb leaves them equal to the decoded body.

The decoded-key reference is ``json_each`` keeping the last of duplicated members (p1-full FULL-ARMS.json, arm
variant-full-rowid, ``fill``), run here only as the test's oracle.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from persistence.sqlite_v2.authority._runtime_picks import _BRANCHED_AT, picks_on
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text
from tests.persistence_sqlite_v2.test_delete_v2 import create, raw, write
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # the store fixture


def _last(key: str, value: str = "j1.value") -> str:
    return f"(SELECT {value} FROM json_each(?1) j1 WHERE j1.key = '{key}' ORDER BY j1.id DESC LIMIT 1)"


ORACLE = {
    "r_session_id": _last("session_id", "CASE WHEN j1.type = 'text' THEN j1.value END"),
    "r_lineage": _last("lineage", "CASE WHEN j1.type = 'array' THEN j1.value END"),
    "r_target": "(SELECT CASE WHEN j1.type = 'object' THEN (SELECT CASE WHEN j2.type = 'text' THEN j2.value END FROM "
                "json_each(j1.value) j2 WHERE j2.key = 'session_id' ORDER BY j2.id DESC LIMIT 1) END FROM "
                "json_each(?1) j1 WHERE j1.key = 'entry' ORDER BY j1.id DESC LIMIT 1)",
    "r_route": _last("route"), "r_operation": _last("operation"), "r_status": _last("status"),
    "r_revision": _last("revision"), "r_branched": _last("branched_session_id"),
}

BODIES = [
    None, "{}", "[]", "[1, 2]", '"a"', "7", "null",
    '{"session_id": "s1", "lineage": ["s1", "s2"], "entry": {"session_id": "s2"}, "route": "r"}',
    '{"session_id": 7, "lineage": [], "entry": {"session_id": 9}}',                  # non-string owner and target
    '{"session_id": null, "lineage": "s1", "entry": "s2"}',
    '{"session_id": ["s1"], "lineage": {"0": "s1"}, "entry": {"session_id": ["s2"]}}',
    '{"lineage": ["s1", 3, null], "entry": {}}',
    '{"lineage": [], "entry": {"session_id": ""}}',                                  # an empty lineage
    '{"operation": "model", "status": "deferred", "revision": 3, "branched_session_id": "b"}',
    '{"operation": "branch", "revision": 2.5, "status": null, "route": {"k": [1, true]}}',
    '{"revision": true, "operation": false, "route": 12345678901234567890}',
    '{"session_id": "\\u00e9t\\u00e9", "lineage": ["\\u00e9", "b\\\\u0000"]}',
    # duplicated members: the last wins, as in json_each
    '{"session_id": "a", "session_id": 1}',
    '{"session_id": 1, "session_id": "a", "lineage": [], "lineage": ["a", "b"]}',
    '{"entry": {"session_id": "x"}, "entry": {"session_id": 2}}',
]


@pytest.fixture()
def mem():
    with closing(sqlite3.connect(":memory:")) as conn:
        yield conn


@pytest.mark.parametrize("body", BODIES)
def test_each_column_is_the_decoded_key_reading(mem: sqlite3.Connection, body):
    filled = dict(zip(RECEIPT_TYPED, receipt_typed_text(body)))
    oracle = {c: mem.execute(f"SELECT {ORACLE[c]}", (body,)).fetchone()[0] for c in RECEIPT_TYPED}
    if isinstance(oracle["r_lineage"], str):           # SQLite's own rendering of the array: compare it decoded
        assert json.loads(filled.pop("r_lineage")) == json.loads(oracle.pop("r_lineage"))
    if body is not None and "12345678901234567890" in body:
        assert filled.pop("r_route") == float(oracle.pop("r_route"))   # beyond int64: a real, as json_each gives
    assert filled == oracle


@pytest.mark.parametrize("sign", ["", "-"])
def test_an_integer_beyond_the_real_range_reads_as_sqlite_reads_it(mem: sqlite3.Connection, sign: str):
    """A 350-digit integer member is an infinity of its sign, as SQLite's path read gives it, never an exception that
    would abort a write or the migration (review F6)."""
    number = sign + "1" + "0" * 350
    body = f'{{"route": {number}, "revision": {number}, "session_id": "s"}}'
    filled = dict(zip(RECEIPT_TYPED, receipt_typed_text(body)))
    sqlite = mem.execute("SELECT json_extract(?1, '$.route'), json_extract(?1, '$.revision')", (body,)).fetchone()
    assert (filled["r_route"], filled["r_revision"]) == sqlite == ((float(sign + "inf"),) * 2)
    assert filled["r_session_id"] == "s"
    from persistence.sqlite_v2.ddl.state import turn_typed
    payload = json.loads(f'{{"native_text_v1": {{"source": {{"platform": {number}}}}}}}')
    assert turn_typed(payload)[0] == mem.execute(
        "SELECT json_extract(?1, '$.native_text_v1.source.platform')", (json.dumps(payload),)).fetchone()[0]


CONTAINERS = [
    '{"route": {"k": "\\u0061"}, "session_id": "s"}',                       # an escaped member
    '{"route": {"b": 1, "a": [1.50, -0, 1E5, 1e400]}, "operation": ["x" , {"y" : null}]}',
    '{"status": {"\\u00e9": "\\ud83d\\ude00", "t": "a\\tb"}, "revision": [12345678901234567890123]}',
    '{"lineage": [1e400, "s"], "branched_session_id": {"z": {}}, "session_id": "s"}',
    '{"route": "plain", "lineage": [ "a" ,\n "b" ]}',
]


@pytest.mark.parametrize("body", CONTAINERS)
def test_an_object_or_array_member_is_sqlites_own_value(mem: sqlite3.Connection, body: str):
    """An object or array member fills its cell with the value SQLite's path read gave the statement it replaces
    (escapes, key order and number tokens as written), so a text comparison against it answers as before (review
    F5); and each column fills on its own (review F3: the owner stays when the lineage holds an infinity)."""
    paths = {"r_route": "$.route", "r_operation": "$.operation", "r_status": "$.status", "r_revision": "$.revision",
             "r_branched": "$.branched_session_id", "r_lineage": "$.lineage"}
    filled = dict(zip(RECEIPT_TYPED, receipt_typed_text(body)))
    for column, path in paths.items():
        assert filled[column] == mem.execute("SELECT json_extract(?1, ?2)", (body, path)).fetchone()[0], column
    assert filled["r_session_id"] == mem.execute("SELECT json_extract(?1, '$.session_id')", (body,)).fetchone()[0]
    # The provider's writers pass the text they write: the same cells from the dict they hold.
    assert receipt_typed(json.loads(body), body) == receipt_typed_text(body)


def test_an_escaped_route_against_an_otherwise_identical_session_key_still_differs(mem: sqlite3.Connection):
    """The moved-receipt predicate ``session_key IS NOT r_route`` answers as its path read did (review F5)."""
    body = '{"route": {"k": "\\u0061"}}'
    route = dict(zip(RECEIPT_TYPED, receipt_typed_text(body)))["r_route"]
    old, new = mem.execute("SELECT ?1 IS NOT json_extract(?2, '$.route'), ?1 IS NOT ?3",
                           ('{"k":"a"}', body, route)).fetchone()
    assert (old, new) == (1, 1)


def test_every_provider_write_passes_the_text_it_writes():
    """``receipt_typed`` renders an object or array member from the written text, so every call in the provider passes
    it (the one-argument form is for a string body or a test's seed)."""
    import ast
    root = Path(__file__).resolve().parents[2] / "persistence" / "sqlite_v2"
    calls = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "receipt_typed":
                calls.append((path.name, node.lineno, len(node.args)))
    one = [c for c in calls if c[2] != 2]
    assert len(calls) >= 9 and all(name in ("_admissions_extras.py", "delete_engine.py") for name, *_ in one), one


def test_a_tuple_lineage_and_a_lone_surrogate_owner_are_stored_bindable():
    owner, lineage, target, *_ = receipt_typed({"session_id": "a\udc80", "lineage": ("a", "b"),
                                                "entry": {"session_id": "t"}})
    assert (owner, json.loads(lineage), target) == ("a\ufffd", ["a", "b"], "t")


_VERB_SUITES = ["test_bindings_v2.py", "test_runtime_v2.py", "test_delete_v2.py", "test_routing_v2.py",
                "test_workers_session.py", "test_workers_core.py", "test_admin_v2.py", "test_admissions_v2.py",
                "test_sessions_repo.py", "test_authority_workers_work.py", "test_turns_typed.py"]


# The tests of those suites that seed a turn or receipt row by raw SQL without its typed columns (file, test, table):
# the only rows whose typed cells may all be NULL. Every other row is a provider write and must be filled.
RAW_SEEDS = {
    ('test_admin_v2.py', 'test_a_ledgered_session_never_moves', 'turns'),
    ('test_admin_v2.py', 'test_the_row_counts_and_ledger_probes', 'turns'),
    ('test_admissions_v2.py', 'test_a_retired_target_replays_only_the_exact_retry_from_its_tombstone', 'receipts'),
    ('test_admissions_v2.py', 'test_a_tombstone_keeping_its_fence_answers_the_original_owner', 'receipts'),
    ('test_admissions_v2.py', 'test_an_api_request_id_names_one_target_live_or_tombstoned', 'receipts'),
    ('test_admissions_v2.py', 'test_match_reads_live_rows_and_tombstones_in_one_snapshot', 'receipts'),
    ('test_bindings_v2.py', 'test_end_idle_stamps_only_an_idle_open_target', 'turns'),
    ('test_bindings_v2.py', 'test_reset_refuses_a_started_turn_and_writes_nothing', 'turns'),
    ('test_delete_v2.py', 'test_compact_settled_results_ages_from_the_first_call_and_skips_steering', 'turns'),
    ('test_delete_v2.py', 'test_compaction_reads_no_body_past_its_character_budget', 'turns'),
    ('test_delete_v2.py', 'test_delete_empty_orphans_children_spares_pinned_tails_and_busy_rows', 'turns'),
    ('test_delete_v2.py', 'test_live_ledger_work_refuses_the_whole_batch_unknown_first', 'turns'),
    ('test_delete_v2.py', 'test_prune_skips_live_ledger_rows_and_guarded_rows_on_request', 'turns'),
    ('test_delete_v2.py', 'test_skip_guarded_keeps_roots_whose_closure_holds_a_lease_or_live_turn', 'turns'),
    ('test_runtime_v2.py', 'test_a_keep_pinned_delete_refuses_on_any_pinned_row_of_its_walk_and_a_busy_one_refuses_before_the_engine', 'turns'),
    ('test_runtime_v2.py', 'test_a_prepared_commit_refuses_without_a_snapshot_or_after_it_moved', 'turns'),
    ('test_runtime_v2.py', 'test_end_after_settlement_ends_only_a_settled_quiet_session_at_its_generation', 'turns'),
    ('test_runtime_v2.py', 'test_end_unless_ledger_busy_reads_the_id_the_key_the_local_chat_and_the_owner', 'turns'),
    ('test_runtime_v2.py', 'test_forget_finished_viewer_closes_clears_only_closes_with_nothing_left', 'turns'),
    ('test_runtime_v2.py', 'test_prepare_mutation_answers_the_snapshot_the_replay_or_the_fence', 'turns'),
    ('test_runtime_v2.py', 'test_reset_publishes_a_fresh_target_advances_the_receipt_and_discards_unknown_workers', 'turns'),
    ('test_runtime_v2.py', 'test_rewind_refuses_while_the_session_is_busy', 'turns'),
    ('test_sessions_repo.py', 'test_cron_history_reads_the_jobs_own_ranges', 'turns'),
    ('test_sessions_repo.py', 'test_folded_listing_keeps_subagents_and_search_keeps_launched_turn_stubs', 'turns'),
    ('test_workers_core.py', 'test_adopt_reowns_on_proof_and_moves_the_linked_started_admission', 'turns'),
    ('test_workers_core.py', 'test_purge_settles_bookkeeping_keeps_sessions_and_is_idempotent', 'receipts'),
    ('test_workers_core.py', 'test_register_require_idle_and_the_unknown_admission_barrier', 'turns'),
    ('test_workers_core.py', 'test_rekey_collisions_write_nothing', 'receipts'),
    ('test_workers_core.py', 'test_rekey_moves_every_facet_counts_them_and_is_idempotent', 'receipts'),
    ('test_workers_core.py', 'test_reserve_for_admission_inserts_a_registered_compute_worker_and_loses_it', 'turns'),
    ('test_workers_core.py', 'test_reserve_for_admission_is_constant_in_the_receipt_lineage', 'receipts'),
    ('test_workers_core.py', 'test_reserve_for_admission_is_constant_in_the_receipt_lineage', 'turns'),
    ('test_workers_core.py', 'test_reserve_resolves_the_physical_target_of_a_bound_local_session', 'receipts'),
    ('test_workers_core.py', 'test_reserve_resolves_the_physical_target_of_a_bound_local_session', 'turns'),
}
# The tests that damage their store on purpose: the plugin cannot inspect it.
DAMAGED = {"test_admin_v2.py::test_record_damage_is_structural_and_not_schema_repaired",
           "test_admin_v2.py::test_the_admin_contracts_hold_on_sqlite_v2"}


# The tests of those suites on the known floor list (spec 036, tests red under SQLite 3.44.6, the oldest SQLite the
# provider supports, for a reason of their own: a plan's extra sort, the guest's shape). On that SQLite the inner run
# leaves exactly these out, so the parity verdict is not theirs; on any newer SQLite it runs them all.
FLOOR_SQLITE = (3, 44, 6)
FLOOR_KNOWN_RED = (
    "test_admissions_v2.py::test_every_admission_statement_plans_in_all_four_states_and_fires_no_scanning_program"
    "[admissions.claim.facts]",
    "test_admissions_v2.py::test_every_admission_statement_plans_in_all_four_states_and_fires_no_scanning_program"
    "[admissions.list.pending]",
    "test_workers_core.py::test_turn_lease_operations_share_the_coordination_lease",
)


@pytest.mark.skipif(os.environ.get("TYPED_PARITY_OUT") is not None, reason="the parity run itself")
def test_every_write_verb_leaves_the_typed_columns_equal_to_the_decoded_body(tmp_path: Path, pytestconfig):
    """The suites of every write verb of ``turns.payload_json`` and ``receipts.result_json``, run with the parity
    plugin: after each test, each row of each store it made has the typed columns of its decoded body."""
    out = tmp_path / "parity.json"
    here = Path(__file__).parent
    deselect = []
    if sqlite3.sqlite_version_info <= FLOOR_SQLITE:
        # The ids are relative to the outer run's rootdir, so the inner run is pinned to it.
        prefix = Path(os.path.relpath(here, pytestconfig.rootpath)).as_posix()
        deselect = ["--rootdir", str(pytestconfig.rootpath),
                    *[arg for test in FLOOR_KNOWN_RED for arg in ("--deselect", f"{prefix}/{test}")]]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p",
         "tests.persistence_sqlite_v2.typed_parity_plugin", *deselect, *[str(here / s) for s in _VERB_SUITES]],
        env={**os.environ, "TYPED_PARITY_OUT": str(out)}, capture_output=True, text=True, timeout=1500, check=False)
    stats = json.loads(out.read_text())
    assert proc.returncode == 0, proc.stdout[-2000:]
    # Each floor id still names a test of the suites: a renamed one would leave its red in the run unexcused.
    assert not deselect or re.search(rf"(?<!\d){len(FLOOR_KNOWN_RED)} deselected", proc.stdout), proc.stdout[-2000:]
    assert stats["mismatches"] == []
    assert stats["receipts"] > 400 and stats["turns"] > 500, {k: v for k, v in stats.items() if k != "unfilled"}
    # A row with every typed cell NULL comes only from a test named as a raw seed of that table (review F9), and a
    # store the plugin cannot inspect only from a test that damages it on purpose.
    def named(test: str) -> str:
        return test.split("::")[0].split("/")[-1] + "::" + test.split("::")[1]

    unnamed = [row for row in stats["unfilled"] if tuple([*named(row["test"]).split("::"), row["table"]]) not in RAW_SEEDS]
    assert unnamed == [], unnamed
    assert {named(e["test"]) for e in stats["errors"]} <= DAMAGED, stats["errors"]


# ── runtime.picks.branched_at: the first match in key order (review F2) ──────


def test_the_branch_revision_is_the_first_matching_receipt_in_key_order(store: Any):
    """Two branch receipts of the parent name the child: the read takes the one first in key order (the order of the
    shipped key-ordered table), not the first in the new index's order (revision 2) nor in insertion order; the parent's
    pick at revision 5 is then inherited."""
    create(store, "parent")
    bodies = [("mutation:parent:z", {"operation": "branch", "revision": 2, "branched_session_id": "child"}),
              ("mutation:parent:a", {"operation": "branch", "revision": 9, "branched_session_id": "child"}),
              ("mutation:parent:m", {"operation": "model", "revision": 5, "session_id": "parent"})]
    for key, body in bodies:                           # z inserted first: rowid order differs from key order
        text = json.dumps(body)
        write(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {', '.join(RECEIPT_TYPED)}) "
                     f"VALUES (?, 'mutation', 'parent', ?, 0, {', '.join('?' * len(RECEIPT_TYPED))})",
              (key, text, *receipt_typed_text(text)))
    assert raw(store, _BRANCHED_AT, ("parent", "child")) == [(9,)]
    with store.holder().read() as conn:
        assert "model" in picks_on(conn, "parent", 9)
        assert "model" not in picks_on(conn, "parent", 2)
