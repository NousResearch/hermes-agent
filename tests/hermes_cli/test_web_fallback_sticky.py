"""Webapp FSSS routes: GET/PUT /api/fallback/sticky + POST .../deactivate.

The autouse hermetic fixture isolates HERMES_HOME per test, so both the config
writes and the ``fsss_state.json`` window land under the test's temp home.
"""
from __future__ import annotations

import pytest
import hermes_yaml as yaml

ENTRY = {"provider": "custom", "model": "qwen-local", "base_url": "http://127.0.0.1:8080/v1"}


@pytest.fixture()
def client():
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _home():
    from hermes_constants import get_hermes_home

    return get_hermes_home()


def _write_config(data: dict) -> None:
    home = _home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def _read_sticky() -> dict:
    home = _home()
    cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}
    return ((cfg.get("fallback") or {}).get("sticky_session")) or {}


# ---- GET ---------------------------------------------------------------------------------------


class TestGet:
    def test_defaults_without_config(self, client):
        resp = client.get("/api/fallback/sticky")
        assert resp.status_code == 200
        data = resp.json()
        assert data["enabled"] is False  # opt-in: off until the user enables it
        assert data["active"] is False
        assert data["consecutive_failures"] == 0
        assert data["trigger_failures"] == 3
        assert data["duration_hours"] == 12.0
        assert data["state_file"].endswith("fsss_state.json")

    def test_reflects_configured_values(self, client):
        _write_config({"fallback": {"sticky_session": {
            "enabled": True, "trigger_failures": 5, "duration_hours": 6}}})
        data = client.get("/api/fallback/sticky").json()
        assert data["enabled"] is True
        assert data["trigger_failures"] == 5
        assert data["duration_hours"] == 6.0


# ---- PUT ---------------------------------------------------------------------------------------


class TestPut:
    def test_toggle_enabled_writes_config(self, client):
        _write_config({"fallback": {"sticky_session": {"enabled": False}}})
        resp = client.put("/api/fallback/sticky", json={"enabled": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["enabled"] is True
        assert _read_sticky()["enabled"] is True
        # Toggling back off persists too.
        client.put("/api/fallback/sticky", json={"enabled": False})
        assert _read_sticky()["enabled"] is False

    def test_partial_update_preserves_siblings(self, client):
        _write_config({"fallback": {
            "min_switch_reset_seconds": 30,
            "sticky_session": {"enabled": False, "trigger_failures": 3, "duration_hours": 12},
        }})
        resp = client.put("/api/fallback/sticky", json={"duration_hours": 6})
        assert resp.status_code == 200
        sticky = _read_sticky()
        assert float(sticky["duration_hours"]) == 6.0
        assert int(sticky["trigger_failures"]) == 3  # untouched leaf survives
        cfg = yaml.safe_load((_home() / "config.yaml").read_text(encoding="utf-8"))
        assert int(cfg["fallback"]["min_switch_reset_seconds"]) == 30  # sibling key survives

    def test_trigger_and_duration_together(self, client):
        _write_config({})
        resp = client.put("/api/fallback/sticky",
                          json={"enabled": True, "trigger_failures": 2, "duration_hours": 18})
        assert resp.status_code == 200
        sticky = _read_sticky()
        assert sticky["enabled"] is True
        assert int(sticky["trigger_failures"]) == 2
        assert float(sticky["duration_hours"]) == 18.0

    def test_empty_body_is_422(self, client):
        _write_config({})
        assert client.put("/api/fallback/sticky", json={}).status_code == 422

    def test_out_of_bounds_is_422(self, client):
        _write_config({})
        assert client.put("/api/fallback/sticky",
                          json={"trigger_failures": 0}).status_code == 422
        assert client.put("/api/fallback/sticky",
                          json={"duration_hours": 0.0}).status_code == 422


# ---- POST deactivate ----------------------------------------------------------------------------


class TestDeactivate:
    def _arm(self):
        from agent import fsss

        _write_config({"fallback": {"sticky_session": {
            "enabled": True, "trigger_failures": 1, "duration_hours": 6}}})
        fsss.record_availability_failure(ENTRY)
        assert fsss.is_active()

    def test_clears_armed_window_and_streak(self, client):
        self._arm()
        resp = client.post("/api/fallback/sticky/deactivate")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["cleared_window"] is True
        assert body["cleared_streak"] >= 1
        assert body["active"] is False
        assert body["consecutive_failures"] == 0
        assert body["enabled"] is True  # config untouched: still armed for the next streak

    def test_noop_when_clean(self, client):
        _write_config({"fallback": {"sticky_session": {"enabled": True}}})
        body = client.post("/api/fallback/sticky/deactivate").json()
        assert body["ok"] is True
        assert body["cleared_window"] is False
        assert body["cleared_streak"] == 0