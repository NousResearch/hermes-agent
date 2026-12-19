"""Regression tests: a skill toggle must invalidate the banner skills cache.

``hermes_cli/banner.py::get_available_skills`` memoizes the skills tree per
process (~100ms walk, feeds the startup banner). The TUI gateway's
``skills.manage {action: "list"}`` reuses that cache, but no writer of
``skills.disabled`` invalidated it — so after toggling a skill from the
dashboard (``PUT /api/skills/toggle``), ``profiles.configure`` or
``hermes skills``, gateway clients kept listing the enabled skill until the
process restarted (#168849).
"""

import pytest

import tui_gateway.server as srv


def _write_skill(skills_dir, name, description="test skill"):
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n",
        encoding="utf-8",
    )


@pytest.fixture
def isolated_home(tmp_path, monkeypatch, _isolate_hermes_home):
    """Isolated HERMES_HOME holding two skills, with the banner cache reset."""
    from hermes_cli import banner
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "skills").mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    _write_skill(home / "skills", "alpha-skill")
    _write_skill(home / "skills", "beta-skill")

    banner._available_skills_cache = None
    yield home
    banner._available_skills_cache = None


@pytest.fixture
def client(monkeypatch, isolated_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _gateway_skill_names():
    """``skills.manage {action: "list"}`` as the gateway answers it, flattened."""
    out = srv._methods["skills.manage"](1, {"action": "list"})
    assert "error" not in out, out
    grouped = out["result"]["skills"]
    return {name for names in grouped.values() for name in names}


def test_baseline_lists_both_skills(client):
    assert _gateway_skill_names() == {"alpha-skill", "beta-skill"}


def test_dashboard_toggle_drops_skill_from_gateway_list(client):
    """Disabling through the REST endpoint must be visible to ``skills.manage``."""
    assert "alpha-skill" in _gateway_skill_names()  # warms the cache

    resp = client.put("/api/skills/toggle", json={"name": "alpha-skill", "enabled": False})
    assert resp.status_code == 200, resp.text

    assert "alpha-skill" not in _gateway_skill_names()


def test_dashboard_toggle_reenables_skill_in_gateway_list(client):
    """The reverse direction: re-enabling must also be visible."""
    assert client.put(
        "/api/skills/toggle", json={"name": "beta-skill", "enabled": False}
    ).status_code == 200
    assert "beta-skill" not in _gateway_skill_names()

    assert client.put(
        "/api/skills/toggle", json={"name": "beta-skill", "enabled": True}
    ).status_code == 200
    assert "beta-skill" in _gateway_skill_names()
