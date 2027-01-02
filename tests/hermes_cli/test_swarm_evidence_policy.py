"""Swarm evidence policy: the verifier gets the selected rule set, the board
enforces it at completion, and changing it invalidates a stale approval."""

import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm, set_evidence_policy
from hermes_cli.swarm_board.evidence import PRESETS, EvidencePolicyError


def _swarm(conn, policy):
    created = create_swarm(
        conn, goal="Ship the demo", workers=[
            SwarmWorkerSpec(profile="alice", title="API", body="build the API"),
            SwarmWorkerSpec(profile="bob", title="UI", body="build the UI"),
        ],
        verifier_assignee="vera", synthesizer_assignee="sam", created_by="owner",
        evidence_policy=policy,
    )
    for wid in created.worker_ids:
        assert kb.complete_task(conn, wid, summary="done")
    return created


def _evidence(rev, **fields):
    return {"gate": "pass", "evidence": {"policy_revision": rev, **fields}}


def test_demo_and_strict_policies_compile_and_gate_the_verifier(tmp_path):
    conn = kbc.connect(tmp_path / "kanban.db")
    try:
        demo, strict = PRESETS["demo"], PRESETS["strict"]
        d = _swarm(conn, demo)
        body = kb.get_task(conn, d.verifier_id).body
        assert f"revision {demo.revision}" in body and "fresh_check" in body
        assert "independent_tests" not in body  # only selected checks are compiled

        # Demo: libraries may be reused, but a fresh run is required.
        with pytest.raises(EvidencePolicyError, match="fresh_check"):
            kb.complete_task(conn, d.verifier_id, summary="ok", metadata=_evidence(demo.revision, reused=["libraries"]))
        assert kb.get_task(conn, d.verifier_id).status == "ready"
        assert kb.complete_task(conn, d.verifier_id, summary="ok", metadata=_evidence(
            demo.revision, reused=["libraries"], fresh_check="pytest -q -> 12 passed"))

        # Strict: no reuse at all, one independent test per worker.
        s = _swarm(conn, strict)
        assert "independent_tests" in kb.get_task(conn, s.verifier_id).body
        with pytest.raises(EvidencePolicyError, match="reusing libraries is not allowed"):
            kb.complete_task(conn, s.verifier_id, summary="ok", metadata=_evidence(
                strict.revision, reused=["libraries"], fresh_check="x",
                independent_tests={w: "t" for w in s.worker_ids}))
        with pytest.raises(EvidencePolicyError, match=f"independent test missing for: {s.worker_ids[1]}"):
            kb.complete_task(conn, s.verifier_id, summary="ok", metadata=_evidence(
                strict.revision, reused=[], fresh_check="x", independent_tests={s.worker_ids[0]: "t"}))
        blocked = [e for e in kb.list_events(conn, s.verifier_id) if e.kind == "completion_blocked_evidence_policy"]
        assert len(blocked) == 2

        # No policy: unchanged behaviour.
        plain = _swarm(conn, None)
        assert "Evidence policy" not in kb.get_task(conn, plain.verifier_id).body
        assert kb.complete_task(conn, plain.verifier_id, summary="ok", metadata={"gate": "pass"})
    finally:
        conn.close()


def test_changing_the_policy_invalidates_a_stale_approval(tmp_path):
    conn = kbc.connect(tmp_path / "kanban.db")
    try:
        demo, strict = PRESETS["demo"], PRESETS["strict"]
        c = _swarm(conn, demo)
        old = _evidence(demo.revision, reused=["libraries"], fresh_check="run -> ok")
        assert kb.complete_task(conn, c.verifier_id, summary="ok", metadata=old)
        assert kb.complete_task(conn, c.synthesizer_id, summary="final memo")

        change = set_evidence_policy(conn, c.root_id, strict, approved_by="owner")
        assert change.reopened and change.invalidated == [c.synthesizer_id]
        verifier = kb.get_task(conn, c.verifier_id)
        assert verifier.status == "ready"
        assert f"revision {strict.revision}" in verifier.body and demo.revision not in verifier.body
        assert kb.get_task(conn, c.synthesizer_id).status == "todo"

        # The old-revision approval no longer counts.
        with pytest.raises(EvidencePolicyError, match=f"approved policy is revision {strict.revision}"):
            kb.complete_task(conn, c.verifier_id, summary="ok", metadata=old)
        assert kb.complete_task(conn, c.verifier_id, summary="ok", metadata=_evidence(
            strict.revision, reused=[], fresh_check="run -> ok",
            independent_tests={w: "own test -> ok" for w in c.worker_ids}))

        # Re-approving the same rules is a no-op; clearing restores plain completion.
        assert not set_evidence_policy(conn, c.root_id, strict, approved_by="owner").changed
        cleared = set_evidence_policy(conn, c.root_id, None, approved_by="owner")
        assert cleared.reopened and "Evidence policy" not in kb.get_task(conn, c.verifier_id).body
        assert kb.complete_task(conn, c.verifier_id, summary="ok", metadata={"gate": "pass"})
        root_events = [json.dumps(e.payload) for e in kb.list_events(conn, c.root_id) if e.kind == "evidence_policy"]
        assert len(root_events) == 3 and '"approved_by": "owner"' in root_events[-1]
    finally:
        conn.close()
