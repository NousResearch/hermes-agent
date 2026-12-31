"""A failed Portal entitlement lookup must not fail POST /api/model/set (or retry in the lock).

``_nous_features_for_switch`` resolves ``get_nous_subscription_features(force_fresh=True)`` before
the config span lock (network I/O); the lookup failing is fail-soft, and the assignment must skip
the managed-defaults step instead of calling it again inside the lock.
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

    calls: list[int] = []

    def _boom(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("Portal unavailable")

    monkeypatch.setattr("hermes_cli.nous_subscription.get_nous_subscription_features", _boom)

    resp = client.post("/api/model/set", json={
        "scope": "main", "provider": "nous", "model": "hermes-4",
        "confirm_expensive_model": True,
    })

    assert resp.status_code == 200, resp.text
    assert resp.json()["gateway_tools"] == []
    assert len(calls) == 1, "the Portal lookup ran again inside the config span lock"
