"""The desktop's sign-in and handoff reads are long-polls.

``GET /api/providers/oauth/{provider}/poll/{session}?wait=`` holds the request until the sign-in
leaves ``pending``; ``GET /api/providers/oauth/nous/handoff?since=&wait=`` holds it until the free
tier's handoff record changes. Both carry the handoff as fields (``guest_handoff.wire_status``) so
the desktop can name the apps that moved and the ones to reconnect. Driven through the real FastAPI
routes against the fake portal ``hermes auth upgrade`` is tested with. The last tests pin the
perf-telemetry park contract (card t_d89c2055): a ``wait > 0`` exchange declares
``X-Hermes-Perf-Kind: long-poll`` and the perf middleware books it ``kind=stream``.
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from hermes_cli import anon_auth, guest_handoff
from hermes_cli.web_server import _SESSION_TOKEN, app
# Re-exported so its pytest fixture serves the perf-contract tests below (the capture handler,
# the ENABLED knob and the logger wiring all live with the module that owns the contract).
from tests.unit.test_perf_telemetry import capture  # fixture reuse

from tests.hermes_cli.test_anon_upgrade import EMAIL, free_account, portal

client = TestClient(app)
HEADERS = {"X-Hermes-Session-Token": _SESSION_TOKEN}

__all__ = ["capture", "free_account", "portal"]  # fixtures re-exported for this module's tests


def _poll(session_id: str, wait: float) -> dict:
    resp = client.get(f"/api/providers/oauth/nous/poll/{session_id}", params={"wait": wait}, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_one_long_poll_returns_the_finished_sign_in_with_the_handoff_as_fields(portal, free_account):
    anon_auth.ensure_portal_identity(explicit=True)
    portal.claim_reply["connectors"] = {"kind": "moved", "moved_toolkits": ["gmail"], "dropped_toolkits": ["slack"]}

    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    body = _poll(start["session_id"], wait=25)

    assert body["status"] == "approved"
    handoff = body["handoff_status"]
    assert handoff["state"] == "claimed"
    assert handoff["account_email"] == EMAIL
    assert handoff["moved_toolkits"] == ["gmail"] and handoff["dropped_toolkits"] == ["slack"]
    # The fields' copy is the same lines every other sign-in surface prints.
    assert handoff["lines"] == body["handoff"] == guest_handoff.result_lines(handoff)
    assert "anon_token" not in handoff


def test_a_sign_in_that_replaced_no_free_tier_reports_no_handoff(portal, free_account):
    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    body = _poll(start["session_id"], wait=25)
    assert body["status"] == "approved"
    assert body["handoff_status"] is None and body["handoff"] == []


def test_a_move_no_attempt_reached_still_reports_the_waiting_record(portal, free_account, monkeypatch):
    """Another process holds the record, so this sign-in's own run attempts nothing: the poll still
    reports the replaced free tier's record (still moving) instead of no handoff at all."""
    anon_auth.ensure_portal_identity(explicit=True)
    monkeypatch.setattr(guest_handoff, "_run_one", lambda *a, **kw: None)

    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    body = _poll(start["session_id"], wait=25)

    assert body["status"] == "approved"
    assert body["handoff_status"]["state"] == "pending"
    assert body["handoff_status"]["lines"] == guest_handoff.result_lines({"state": "pending"})
    assert not portal.claims


def test_a_long_poll_answers_pending_once_its_wait_runs_out(portal):
    anon_auth.ensure_portal_identity(explicit=True)
    portal.token_pending = True
    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    try:
        assert _poll(start["session_id"], wait=0.3)["status"] == "pending"
    finally:
        client.delete(f"/api/providers/oauth/sessions/{start['session_id']}", headers=HEADERS)


def _handoff(**params) -> dict:
    resp = client.get("/api/providers/oauth/nous/handoff", params=params, headers=HEADERS)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_the_handoff_route_reads_the_record_the_sign_in_left(portal, free_account):
    anon_auth.ensure_portal_identity(explicit=True)
    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    signed_in = _poll(start["session_id"], wait=25)["handoff_status"]

    status = _handoff()
    assert status["state"] == "claimed" and status["moved_toolkits"] == ["gmail"]
    assert status["updated_at"] == signed_in["updated_at"]
    assert status["lines"] == [f"Your apps moved to {EMAIL}: Gmail."]


def test_the_handoff_long_poll_answers_when_the_record_changes(monkeypatch):
    retrying = {"state": "retrying", "updated_at": "t1", "moved_toolkits": [], "dropped_toolkits": []}
    claimed = {"state": "claimed", "updated_at": "t2", "account_email": EMAIL, "connectors_kind": "moved",
               "moved_toolkits": ["gmail"], "dropped_toolkits": []}
    reads = iter([retrying, retrying, claimed])
    monkeypatch.setattr(guest_handoff, "handoff_status", lambda: next(reads, claimed))

    status = _handoff(since="t1", wait=25)

    assert status["state"] == "claimed" and status["updated_at"] == "t2"
    assert status["lines"] == [f"Your apps moved to {EMAIL}: Gmail."]


def test_the_handoff_long_poll_returns_the_unchanged_record_after_its_wait(monkeypatch):
    retrying = {"state": "retrying", "updated_at": "t1", "moved_toolkits": [], "dropped_toolkits": []}
    monkeypatch.setattr(guest_handoff, "handoff_status", lambda: retrying)

    status = _handoff(since="t1", wait=0.2)

    assert status["state"] == "retrying"
    assert status["lines"] == guest_handoff.result_lines(retrying)


def test_the_handoff_route_needs_the_session_token():
    assert client.get("/api/providers/oauth/nous/handoff").status_code == 401


@pytest.mark.parametrize("since", [None, "anything"])
def test_with_no_record_the_handoff_is_idle(portal, since):
    params = {"wait": 0} if since is None else {"since": since, "wait": 0}
    assert _handoff(**params)["state"] == "idle"


# ── the perf-telemetry park contract (card t_d89c2055, follow-up of 8959) ────

# The middleware records the NORMALIZED path as op (its scope["route"] lookup answers None behind
# BaseHTTPMiddleware, so normalize_op is the live lane). The minted session key folds to "*"
# (normalize_op's opaque-segment rule, cardinality card t_d3ed71a9), so every sign-in shares ONE
# poll op series instead of minting a fresh one per session.
_POLL_OP_PREFIX = "op=/api/providers/oauth/nous/poll/"  # era-agnostic line filter
_POLL_OP = _POLL_OP_PREFIX + "*"  # the ONE folded op series (pinned by the cardinality test)


def test_a_parked_poll_declares_the_perf_contract_and_a_plain_read_does_not(portal):
    """``wait > 0`` is a deliberate park: the reply declares ``X-Hermes-Perf-Kind: long-poll``
    so the perf middleware moves it out of the request-duration histogram. ``wait=0`` stays a
    plain read — no declaration, no stream reclassification."""
    anon_auth.ensure_portal_identity(explicit=True)
    portal.token_pending = True
    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    try:
        parked = client.get(f"/api/providers/oauth/nous/poll/{start['session_id']}",
                            params={"wait": 0.3}, headers=HEADERS)
        assert parked.status_code == 200, parked.text
        assert parked.headers.get("x-hermes-perf-kind") == "long-poll"
        plain = client.get(f"/api/providers/oauth/nous/poll/{start['session_id']}",
                           params={"wait": 0}, headers=HEADERS)
        assert plain.status_code == 200, plain.text
        assert "x-hermes-perf-kind" not in plain.headers
    finally:
        client.delete(f"/api/providers/oauth/sessions/{start['session_id']}", headers=HEADERS)


def test_a_parked_handoff_read_declares_the_perf_contract_and_a_plain_read_does_not(monkeypatch):
    retrying = {"state": "retrying", "updated_at": "t1", "moved_toolkits": [], "dropped_toolkits": []}
    monkeypatch.setattr(guest_handoff, "handoff_status", lambda: retrying)

    parked = client.get("/api/providers/oauth/nous/handoff",
                        params={"since": "t1", "wait": 0.2}, headers=HEADERS)
    assert parked.status_code == 200, parked.text
    assert parked.headers.get("x-hermes-perf-kind") == "long-poll"
    plain = client.get("/api/providers/oauth/nous/handoff", headers=HEADERS)
    assert plain.status_code == 200, plain.text
    assert "x-hermes-perf-kind" not in plain.headers


def test_parked_oauth_reads_are_booked_as_streams_not_slow_requests(portal, capture):
    """End to end through the REAL perf middleware (TestClient drives the full app): the parked
    poll emits ONE ``kind=stream`` record on the route's op — the park duration never joins the
    request-duration family. The same route read with ``wait=0`` stays ``kind=request``."""
    anon_auth.ensure_portal_identity(explicit=True)
    portal.token_pending = True
    start = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    try:
        assert _poll(start["session_id"], wait=0.3)["status"] == "pending"
        assert _poll(start["session_id"], wait=0)["status"] == "pending"
    finally:
        client.delete(f"/api/providers/oauth/sessions/{start['session_id']}", headers=HEADERS)

    lines = [ln for ln in capture.lines() if _POLL_OP_PREFIX in ln]
    parked_lines = [ln for ln in lines if "kind=stream" in ln]
    request_lines = [ln for ln in lines if "kind=request" in ln]
    assert len(parked_lines) == 1, lines
    assert " ms=" in parked_lines[0] and "status=200" in parked_lines[0], parked_lines
    assert "frames=" not in parked_lines[0] and "ttfb_ms=" not in parked_lines[0], parked_lines
    assert len(request_lines) == 1, lines


def test_two_sign_ins_book_into_one_bounded_poll_op_series(portal, capture):
    """Cardinality contract (card t_d3ed71a9): two sign-ins mint two session keys, yet every
    exchange through the REAL middleware — parked poll, plain read, session DELETE — books the
    ONE folded op series. A minted key appearing in any line would mint a fresh Prometheus op
    series per interactive sign-in (unbounded cardinality on a low-traffic route)."""
    anon_auth.ensure_portal_identity(explicit=True)
    portal.token_pending = True
    first = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    second = client.post("/api/providers/oauth/nous/start", headers=HEADERS).json()
    assert first["session_id"] != second["session_id"]
    try:
        _poll(first["session_id"], wait=0.3)  # kind=stream (the deliberate park)
        _poll(second["session_id"], wait=0)  # kind=request (plain read)
    finally:
        for sid in (first["session_id"], second["session_id"]):
            assert client.delete(f"/api/providers/oauth/sessions/{sid}",
                                 headers=HEADERS).status_code == 200

    lines = capture.lines()
    for sid in (first["session_id"], second["session_id"]):
        assert not any(sid in ln for ln in lines), lines
    poll_ops = {m.group(1) for ln in lines
                if (m := re.search(r"\bop=(\S+)", ln)) and "/oauth/nous/poll/" in m.group(1)}
    session_ops = {m.group(1) for ln in lines
                   if (m := re.search(r"\bop=(\S+)", ln)) and "/oauth/sessions/" in m.group(1)}
    assert poll_ops == {"/api/providers/oauth/nous/poll/*"}, lines
    assert session_ops == {"/api/providers/oauth/sessions/*"}, lines
    poll_lines = [ln for ln in lines if _POLL_OP in ln]
    assert len(poll_lines) == 2, lines
    assert any("kind=stream" in ln for ln in poll_lines) and any("kind=request" in ln for ln in poll_lines), lines
