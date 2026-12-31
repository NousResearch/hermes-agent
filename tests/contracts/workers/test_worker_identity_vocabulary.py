"""One owner per identity grammar.

``persistence.workers.vocabulary`` builds and parses the id an admission's own worker runs under; the store's
``_state.keys`` serves the authority contract's identity functions instead of copies of them. Ids are spelled out
here on purpose: they are stored in existing databases, so a changed spelling must fail.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import example, given, strategies as st

from hermes_constants import get_hermes_home
from persistence.authority import bindings, vocabulary as authority_vocabulary
from persistence.sqlite import SQLiteBackend
from persistence.sqlite._state import keys
from persistence.workers import vocabulary
from persistence.workers.executions import WorkerExecutionId
from tests.contracts.workers._support import SECRET, SESSION, begin_epoch, refused, register, seed

ROOT = "admission-worker:" + "ab" * 16
CHILD = ROOT + "/child:" + "cd" * 4

_TEXT = st.text(max_size=40)
#: Every id the grammar can carry: non-empty and naming no delegated child.
_ADMISSION_IDS = st.one_of(st.uuids().map(lambda u: u.hex), _TEXT.filter(lambda s: s != "" and "/child:" not in s))


@given(_ADMISSION_IDS)
@example("ab" * 16)
@example(" ")
@example("admission-worker:nested")
def test_an_admission_id_round_trips_through_its_worker_id(admission_id):
    execution_id = vocabulary.admission_worker_execution_id(admission_id)
    assert execution_id == "admission-worker:" + admission_id
    assert vocabulary.admission_id_from_worker_execution_id(execution_id) == admission_id


@given(_ADMISSION_IDS, st.lists(_TEXT, min_size=1, max_size=3))
def test_a_delegated_child_names_no_admission(admission_id, suffixes):
    child = "/child:".join([vocabulary.admission_worker_execution_id(admission_id), *suffixes])
    assert vocabulary.admission_id_from_worker_execution_id(child) is None


@given(_TEXT)
@example("")
@example(" ")
@example("admission-worker:")
@example(" " + ROOT)
@example(ROOT.upper())
@example("exec-1")
def test_the_parser_accepts_only_what_the_builder_writes(text):
    parsed = vocabulary.admission_id_from_worker_execution_id(text)
    if parsed is None:
        assert not text.startswith("admission-worker:") or text == "admission-worker:" or "/child:" in text
    else:
        assert vocabulary.admission_worker_execution_id(parsed) == text


@pytest.mark.parametrize("execution_id, admission", [(ROOT, "ab" * 16), (CHILD, None), ("exec-1", None)])
def test_a_managed_turn_binds_the_reply_to_a_real_admission_only(execution_id, admission):
    from agent.reply_delivery import reply_admission
    from gateway.session_managed_worker import worker_turn_scope

    turn = {"finite": False, "unattended": False, "yolo": False}
    frame = {"route": "identity-vocabulary", "scope": {"execution_id": execution_id},
             "policy": {"request_json": json.dumps({"turn_v1": turn})}}
    with worker_turn_scope(frame):
        assert reply_admission.get() == admission
    assert reply_admission.get() is None


@pytest.mark.parametrize("execution_id", [ROOT, CHILD])
def test_a_restarted_owner_adopts_neither_an_admission_worker_nor_its_child(backend, scope_a, execution_id):
    """The fence covers the whole prefix, so it must not be narrowed to ids the parser accepts."""
    epoch = seed(backend, scope_a)
    register(backend, scope_a, epoch, execution_id=WorkerExecutionId(execution_id))
    rotated = begin_epoch(backend, scope_a)
    with refused("stale_epoch"):
        backend.open(scope_a).worker_executions.adopt(
            epoch=rotated, execution_id=WorkerExecutionId(execution_id), session_id=SESSION, generation=0, adoption_secret=SECRET)


def test_a_reset_discards_only_workers_no_admission_answers_for(scope_a):
    from persistence.sqlite.workers._runtime_workers import discard_orphan_workers_on_reset

    home = get_hermes_home() / "profiles" / scope_a.name
    home.mkdir(parents=True)
    backend = SQLiteBackend({scope_a.hermes_home_key: home / "state.db"})
    try:
        epoch = seed(backend, scope_a)
        holder = backend.open(scope_a).holder()

        def reset(conn):
            conn.executemany(
                "INSERT INTO worker_executions(execution_id,session_id,kind,owner_epoch,generation,status,adoption_digest) "
                "VALUES(?,?,'compute',?,0,'unknown','')", [(e, SESSION, epoch) for e in (ROOT, CHILD, "exec-1")])
            discard_orphan_workers_on_reset(conn, [SESSION])
            return dict(conn.execute("SELECT execution_id, status FROM worker_executions").fetchall())

        assert holder._execute_write(reset) == {ROOT: "unknown", CHILD: "unknown", "exec-1": "terminal"}
    finally:
        backend.close()


@pytest.mark.parametrize("name, owner", [
    ("cron_request_id", bindings.cron_request_id),
    ("cron_run_from_request", bindings.cron_run_from_request),
    ("legacy_cron_run_job", bindings.legacy_cron_run_job),
    ("local_identity", bindings.local_session_id),
    ("admission_fingerprint", authority_vocabulary.admission_fingerprint),
])
def test_the_store_serves_the_contract_identity_functions(name, owner):
    assert getattr(keys, name) is owner


_PART = st.text(alphabet="ab:_/ 9\u00e9", max_size=8)


@given(_PART, _PART)
@example("job", "fire")
@example("a:b", "fire")
def test_a_cron_fire_round_trips_and_no_other_job_claims_it(job_id, execution_id):
    request_id = keys.cron_request_id(job_id, execution_id)
    assert request_id == f"cron:{job_id}:{execution_id}"
    expected = (job_id, execution_id) if job_id and execution_id else None
    assert keys.cron_run_from_request(request_id, job_id) == expected
    assert keys.cron_run_from_request(request_id, "other-job") is None
    unambiguous = expected if ":" not in job_id + execution_id else None
    assert keys.cron_run_from_request(request_id) == unambiguous
    low, high = keys.cron_request_range(job_id)
    assert low <= request_id < high
