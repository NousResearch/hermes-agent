"""``review_requested`` implementer provenance across review-lane re-handoffs.

A review-lane re-handoff — a profile that claimed from ``review`` calling
``request_review`` again (reviewer CLEAN -> qa, or QA parking for JD
sign-off) — must not overwrite the original implementer: ``request_changes``
routes the rejection on the payload's ``implementer`` field, so stamping the
acting reviewer there misroutes the card back to the reviewer instead of the
implementer's queue (production t_f4800267, 2026-12-24: run 194's CLEAN -> qa
handoff recorded ``implementer=reviewer``; run 196's ``changes_requested``
then misrouted to the reviewer as run 197; four manual orchestrator reclaims
in one day).

``request_review`` detects the review lane through the acting run's
``claimed`` event (``source_status=review`` — the same signal
``request_changes`` and ``_retry_status_for_run`` use) and carries the
previous handoff's ``implementer`` forward. With nothing to carry forward the
honest answer is *none*: ``request_changes`` refuses a handoff without
implementer provenance rather than guessing a profile.

The verdict-park guard (t_3ebc7a00 / PR #175880) is orthogonal: it reads
``reviewer`` and the writing run's profile, not ``implementer``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _events(conn, tid: str, kind: str | None = None):
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (tid,),
    ).fetchall()
    return [
        (r["kind"], json.loads(r["payload"]) if r["payload"] else None)
        for r in rows if kind is None or r["kind"] == kind
    ]


def _last_payload(conn, tid: str, kind: str) -> dict:
    return _events(conn, tid, kind=kind)[-1][1]


def _implementer_lane_handoff(conn, tid: str, *, reviewer: str) -> None:
    """The implementer lane: claim from ready, request review."""
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    assert kb.request_review(
        conn, tid, summary="story done", reviewer=reviewer,
        expected_run_id=claimed.current_run_id,
    ) is True


def _review_lane_handoff(conn, tid: str, *, reviewer: str, summary: str) -> None:
    """The review lane: claim from review, re-hand off to ``reviewer``."""
    run = kb.claim_review_task(conn, tid, claimer="test-claimer")
    assert run is not None
    assert kb.request_review(
        conn, tid, summary=summary, reviewer=reviewer,
        expected_run_id=run.current_run_id,
    ) is True


def test_review_lane_rehandoff_carries_implementer_forward(kanban_home: Path) -> None:
    """The core fix: a CLEAN -> qa re-handoff records the ORIGINAL implementer,
    not the acting reviewer (the flipped characterization test lives in
    test_kanban_review_verdict_park.py)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="provenance", assignee="dev")
        _implementer_lane_handoff(conn, tid, reviewer="reviewer")
        assert _last_payload(conn, tid, "review_requested")["implementer"] == "dev"

        _review_lane_handoff(conn, tid, reviewer="qa", summary="CLEAN")
        payload = _last_payload(conn, tid, "review_requested")
        assert payload["implementer"] == "dev"
        assert payload["reviewer"] == "qa"


def test_changes_requested_after_clean_to_qa_routes_to_implementer(kanban_home: Path) -> None:
    """The production chain end to end: dev implements, reviewer CLEAN -> qa,
    qa claims and fails it. ``request_changes`` must route to dev — the true
    implementer — not to the reviewer the corrupted payload used to name."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="misroute", assignee="dev")
        _implementer_lane_handoff(conn, tid, reviewer="reviewer")
        _review_lane_handoff(conn, tid, reviewer="qa", summary="CLEAN")
        run = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert run is not None

        ok, detail = kb.request_changes(conn, tid, reason="FAIL: acceptance gap")
        assert (ok, detail) == (True, "dev")
        task = kb.get_task(conn, tid)
        assert task.assignee == "dev"
        assert task.status == "ready"

        payload = _last_payload(conn, tid, "changes_requested")
        assert payload["implementer"] == "dev"
        assert payload["reviewer"] == "qa"


def test_qa_self_park_keeps_implementer_for_later_rejection(kanban_home: Path) -> None:
    """QA parks for JD sign-off (self-handoff): the park must still carry the
    implementer forward, so a rejection lifted off the park routes to dev, not
    to qa (which already passed it)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="park", assignee="dev")
        _implementer_lane_handoff(conn, tid, reviewer="reviewer")
        _review_lane_handoff(conn, tid, reviewer="qa", summary="CLEAN")
        _review_lane_handoff(conn, tid, reviewer="qa", summary="QA PASS; parked for sign-off")
        payload = _last_payload(conn, tid, "review_requested")
        assert payload["implementer"] == "dev"
        assert payload["reviewer"] == "qa"

        run = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert run is not None
        ok, detail = kb.request_changes(conn, tid, reason="JD bounced it: fix the tests")
        assert (ok, detail) == (True, "dev")
        assert kb.get_task(conn, tid).assignee == "dev"


def test_rehandoff_with_no_prior_implementer_stays_none_and_refuses(kanban_home: Path) -> None:
    """A never-claimed card assigned to its reviewer has no implementer to
    record (pinned in test_kanban_review_lifecycle.py). A review-lane
    re-handoff must not resurrect attribution: the payload stays ``None``
    rather than stamping the acting reviewer, and ``request_changes`` refuses
    rather than misroute."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no implementer", assignee="reviewer-a")
        assert kb.request_review(
            conn, tid, summary="review this", reviewer="reviewer-a",
        ) is True
        assert _last_payload(conn, tid, "review_requested")["implementer"] is None

        _review_lane_handoff(conn, tid, reviewer="qa", summary="CLEAN")
        assert _last_payload(conn, tid, "review_requested")["implementer"] is None

        run = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert run is not None
        ok, detail = kb.request_changes(conn, tid, reason="found issues")
        assert ok is False
        assert "implementer provenance" in (detail or "")


def test_implementer_lane_handoff_still_records_actor(kanban_home: Path) -> None:
    """Lane split regression pin: the implementer lane keeps recording the
    acting run's profile — including after a changes_requested -> re-claim
    cycle, where the card passes through the review lane in between."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="lanes", assignee="dev")
        _implementer_lane_handoff(conn, tid, reviewer="reviewer")
        assert _last_payload(conn, tid, "review_requested")["implementer"] == "dev"

        run = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert run is not None
        ok, detail = kb.request_changes(conn, tid, reason="FAIL: fix it")
        assert (ok, detail) == (True, "dev")

        claimed = kb.claim_task(conn, tid)  # dev re-claims from ready
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="fixed", reviewer="reviewer",
            expected_run_id=claimed.current_run_id,
        ) is True
        assert _last_payload(conn, tid, "review_requested")["implementer"] == "dev"


def test_rereview_defaults_to_the_reviewer_who_requested_changes(kanban_home: Path) -> None:
    """Provenance stays consistent for the re-review default: after a
    ``changes_requested``, ``request_review(reviewer=None)`` resolves to the
    reviewer who issued it (qa here) via ``_prior_reviewer``, and the
    implementer provenance is still dev."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rereview", assignee="dev")
        _implementer_lane_handoff(conn, tid, reviewer="reviewer")
        _review_lane_handoff(conn, tid, reviewer="qa", summary="CLEAN")
        run = kb.claim_review_task(conn, tid, claimer="test-claimer")
        assert run is not None
        ok, _ = kb.request_changes(conn, tid, reason="FAIL: rework")
        assert ok is True

        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="reworked", reviewer=None,
            expected_run_id=claimed.current_run_id,
        ) is True
        payload = _last_payload(conn, tid, "review_requested")
        assert payload["reviewer"] == "qa"
        assert payload["implementer"] == "dev"