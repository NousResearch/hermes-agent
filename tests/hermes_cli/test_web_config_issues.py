"""GET /api/config/issues carries the startup config.yaml warnings to clients that never see stderr.

The gateway prints ``validate_config_structure`` issues to its own stderr at launch, so a Desktop or
dashboard user whose custom provider entry is missing its URL never learned the entry was ignored.
"""

import pytest


@pytest.fixture
def client(_isolate_hermes_home):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def test_config_issues_route_reports_what_startup_prints_and_nothing_when_healthy(client, _isolate_hermes_home):
    from hermes_cli.config import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("model:\n  default: some-model\n", encoding="utf-8")
    assert client.get("/api/config/issues").json() == {"issues": []}

    # A custom provider with no base_url is dropped at runtime; startup only said so on stderr.
    path.write_text(
        "model:\n  default: some-model\ncustom_providers:\n  - name: mine\n    model: x\n", encoding="utf-8"
    )
    issues = client.get("/api/config/issues").json()["issues"]
    assert issues and all(set(i) == {"severity", "message", "hint"} for i in issues)
    assert any("base_url" in (i["message"] + i["hint"]) for i in issues)


def test_config_issues_route_names_the_line_of_a_file_hermes_cannot_read(client, _isolate_hermes_home):
    # Every reader falls back to defaults or older settings, so without this the user is told nothing.
    from hermes_cli.config import get_config_path

    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    assert client.get("/api/config/issues").json() == {"issues": []}  # no file yet is healthy

    path.write_text("auxiliary:\n  provider: zai\n  vision:\n  provider: sk-private\n", encoding="utf-8")
    [issue] = client.get("/api/config/issues").json()["issues"]
    assert "config.yaml has a formatting error at line 4" in issue["message"]
    assert "not using the settings in it until it is fixed" in issue["message"]
    assert issue["severity"] == "error"
    assert "sk-private" not in str(issue) and "zai" not in str(issue)

    path.write_text("auxiliary:\n  provider: zai\n", encoding="utf-8")
    assert client.get("/api/config/issues").json() == {"issues": []}


def test_config_issues_route_answers_503_when_the_config_backend_is_down(client, monkeypatch):
    # Remote Config outage: ConfigBackendUnavailable is a SystemExit, so it must not escape the route.
    from hermes_cli import config
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable():
        raise ConfigBackendUnavailable("config server unreachable")

    monkeypatch.setattr(config, "validate_config_structure", unavailable)
    response = client.get("/api/config/issues")
    assert response.status_code == 503
    assert "unreachable" in response.json()["detail"]
