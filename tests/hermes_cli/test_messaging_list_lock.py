"""Listing the messaging platforms never holds the lock every other scoped dashboard request waits for."""

from __future__ import annotations


def test_the_platform_list_is_built_without_the_shared_profile_lock(monkeypatch, _isolate_hermes_home):
    from starlette.testclient import TestClient

    from hermes_cli import web_server_profiles
    from hermes_cli.web_routers import messaging
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    held: list[bool] = []

    def available():
        held.append(web_server_profiles._SKILLS_PROFILE_LOCK._is_owned())
        return []

    monkeypatch.setattr(messaging, "available_catalog_platforms", available)
    response = TestClient(app).get("/api/messaging/platforms", headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})

    assert response.status_code == 200 and response.json()["platforms"]
    assert held == [False]
