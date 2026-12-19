"""``PUT /api/tools/computer-use/app-access`` writes one app's read/interact rule into the TARGET profile's
config.yaml only, refuses modes Hermes cannot enforce, and the status payload reads the rule back. Real
config files under a temp home."""

from __future__ import annotations

import hermes_yaml as yaml
import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient


@pytest.fixture
def homes(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    yield root, work


def _rules(home):
    return ((yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}).get("computer_use") or {}).get("app_access")


def test_app_access_is_written_per_profile_and_only_enforceable_modes_are_accepted(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    root, work = homes
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    resp = client.put("/api/tools/computer-use/app-access?profile=work", json={"app": "Notes", "access": "read"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["app_access"]["read_only"] == ["Notes"]
    assert _rules(work) == {"Notes": "read"} and not _rules(root)  # the other profile keeps its settings

    for bad in ("write", "full", ""):
        refused = client.put("/api/tools/computer-use/app-access?profile=work", json={"app": "Notes", "access": bad})
        assert refused.status_code == 400, bad
    assert _rules(work) == {"Notes": "read"}

    resp = client.put("/api/tools/computer-use/app-access?profile=work", json={"app": "notes", "access": "interact"})
    assert resp.status_code == 200 and resp.json()["app_access"]["read_only"] == []
    assert not _rules(work)


def test_read_only_session_is_written_per_profile_and_off_removes_the_key(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    root, work = homes
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def _cu(home):
        return (yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}).get("computer_use") or {}

    resp = client.put("/api/tools/computer-use/read-only-session?profile=work", json={"enabled": True})
    assert resp.status_code == 200, resp.text
    status = resp.json()["app_access"]
    assert status["read_only_session"] is True and status["bypass_toolsets"] == []
    assert set(status["withheld_toolsets"]) == {"terminal", "code_execution", "browser"}
    assert _cu(work).get("read_only_session") is True and "read_only_session" not in _cu(root)

    resp = client.put("/api/tools/computer-use/read-only-session?profile=work", json={"enabled": False})
    assert resp.status_code == 200 and resp.json()["app_access"]["read_only_session"] is False
    assert "read_only_session" not in _cu(work)
