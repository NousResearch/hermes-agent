from types import SimpleNamespace

from starlette.testclient import TestClient

from hermes_cli import isolated_scope
from hermes_cli import profiles as profiles_mod
from hermes_cli.web_routers import profiles as profile_routes


def test_profiles_endpoint_reports_isolated_profile(monkeypatch, _isolate_hermes_home):
    monkeypatch.setattr(isolated_scope, "_LAUNCH_PROFILE", "worker")
    monkeypatch.setattr(profile_routes, "_SIDEBAR_CACHE_TTL_SECONDS", 0.0)
    monkeypatch.setattr(
        profiles_mod,
        "list_profiles",
        lambda lazy_skill_count=True: [SimpleNamespace(name="worker", path="/tmp/worker", is_default=False)],
    )

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    body = client.get("/api/profiles").json()

    assert body["isolated_profile"] == "worker"
    assert [row["name"] for row in body["profiles"]] == ["worker"]
