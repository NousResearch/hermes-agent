"""A failed Portal entitlement lookup must not fail POST /api/model/set (or retry in the lock).

``_nous_account_for_switch`` prefetches only the Portal account before the config span lock
(network I/O); the failure is terminal for this assignment: managed defaults are skipped rather
than re-probing inside the lock, and the model assignment still saves.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def client(_isolate_hermes_home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


def test_nous_entitlement_failure_saves_without_probing_in_the_lock(client, monkeypatch):
    from hermes_cli.model_switch import ModelSwitchResult
    from hermes_cli.web_routers import models

    prepared = ModelSwitchResult(success=True, new_model="hermes-4", target_provider="nous")
    monkeypatch.setattr(models, "_prepare_main_assignment", lambda *a, **k: ("", prepared))

    portal_calls: list[int] = []
    feature_calls: list[int] = []

    def _boom(*_args, **_kwargs):
        portal_calls.append(1)
        raise RuntimeError("Portal unavailable")

    def _no_features(*_args, **_kwargs):
        feature_calls.append(1)
        raise AssertionError("managed defaults must be skipped, not re-evaluated")

    monkeypatch.setattr("hermes_cli.nous_subscription.get_nous_portal_account_info", _boom)
    monkeypatch.setattr("hermes_cli.nous_subscription.get_nous_subscription_features", _no_features)

    resp = client.post("/api/model/set", json={
        "scope": "main", "provider": "nous", "model": "hermes-4",
        "confirm_expensive_model": True,
    })

    assert resp.status_code == 200, resp.text
    assert resp.json()["gateway_tools"] == []
    assert len(portal_calls) == 1, "the Portal lookup ran again inside the config span lock"
    assert feature_calls == [], "managed defaults were evaluated after the pre-lock lookup failed"
