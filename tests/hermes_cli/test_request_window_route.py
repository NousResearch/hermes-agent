"""``GET /api/analytics/requests``: a short spend window read from the request ledger.

A 15-minute burst crosses local midnight; every recorded request is counted once, itemized by
token kind and by main / subagent / auxiliary work, observed spend is kept apart from estimates,
replies with no recorded request are reported as missing, and the export carries no session,
message, payment or person.
"""

from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from persistence.conversation.messages import NewMessage
from persistence.conversation.usage import BillingRoute, IncludedResult, RequestRecord, TokenCounts, UsageDelta
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

MIDNIGHT = datetime(2026, 12, 14, 0, 0).timestamp()  # local midnight in the test process timezone
START, END = MIDNIGHT - 7 * 60, MIDNIGHT + 8 * 60


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "window-test-token")
    from hermes_cli import web_server
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "window-test-token")
    with open_persistence(profile_scope()) as store:
        seed_session(store, "main-1", "cli")
        seed_session(store, "child-1", "subagent")
        seed_session(store, "old-1", "telegram")

        def call(session, at, provider, *, estimated=None, actual=None, **tokens):
            store.usage.queue_usage(session, UsageDelta(
                tokens=TokenCounts(**tokens), api_call_count=1, estimated_cost_usd=estimated, actual_cost_usd=actual,
                route=BillingRoute("m-a", provider), request=RequestRecord(at, (IncludedResult("c1", "web_extract"),))))

        call("main-1", MIDNIGHT - 20 * 60, "p-1", estimated=9.0, input_tokens=999)  # before the window
        call("main-1", MIDNIGHT - 5 * 60, "p-1", estimated=0.25, input_tokens=100, cache_read_tokens=400,
             cache_write_tokens=50, output_tokens=20)
        call("main-1", MIDNIGHT + 2 * 60, "p-2", actual=0.5, input_tokens=10, output_tokens=5)
        call("child-1", MIDNIGHT + 3 * 60, "p-1", estimated=0.125, input_tokens=30, output_tokens=3)
        assert store.usage.flush_usage()
        with monkeypatch.context() as clock:  # the auxiliary call is recorded inside the window
            clock.setattr("time.time", lambda: MIDNIGHT + 4 * 60)
            store.usage.record_auxiliary_usage("main-1", "compression", model="m-c", billing_provider="p-1",
                                               tokens=TokenCounts(input_tokens=7), estimated_cost_usd=0.0625)
        # A session whose replies in the window were never recorded (an older runtime).
        store.messages.append("old-1", NewMessage("user", "secret question text", MIDNIGHT - 60))
        store.messages.append("old-1", NewMessage("assistant", "secret answer text", MIDNIGHT + 60))
    with closing(TestClient(web_server.app, raise_server_exceptions=False)) as c:
        c.headers["Authorization"] = "Bearer window-test-token"
        yield c


def test_a_midnight_burst_is_itemized_once_with_missing_data_and_a_redacted_export(client):
    r = client.get("/api/analytics/requests", params={"start": START, "end": END})
    assert r.status_code == 200, r.text
    body = r.json()
    total = body["total"]
    # Three main/child requests inside the window + the auxiliary compression call; the one before is out.
    assert total["requests"] == 4
    assert (total["input_tokens"], total["cache_read_tokens"], total["cache_write_tokens"], total["output_tokens"]) == (147, 400, 50, 28)
    assert total["observed_usd"] == pytest.approx(0.5)
    assert total["estimated_usd"] == pytest.approx(0.25 + 0.125 + 0.0625)
    kinds = {k: v["requests"] for k, v in body["by_kind"].items()}
    assert kinds == {"main": 2, "child": 1, "auxiliary": 1}
    # Each request is counted once: the kind buckets add up to the total.
    assert sum(v["input_tokens"] for v in body["by_kind"].values()) == total["input_tokens"]
    assert body["unrecorded"] == {"sessions": 1, "replies": 1}
    assert body["attribution"] is False  # the default-off local opt-in, so Desktop can say it is off
    assert body["providers"] == ["p-1", "p-2"]
    # The export carries times, routes and numbers only.
    exported = json.dumps(body["rows"])
    for private in ("main-1", "child-1", "old-1", "secret", "c1", "web_extract"):
        assert private not in exported
    # A provider filter narrows the requests, never the missing-data notice.
    narrowed = client.get("/api/analytics/requests", params={"start": START, "end": END, "provider": "p-2"}).json()
    assert narrowed["total"]["requests"] == 1 and narrowed["unrecorded"] == body["unrecorded"]


def test_an_empty_or_inverted_window_is_refused(client):
    assert client.get("/api/analytics/requests", params={"start": END, "end": START}).status_code == 400
    assert client.get("/api/analytics/requests", params={"start": 0, "end": 400 * 86400}).status_code == 400
