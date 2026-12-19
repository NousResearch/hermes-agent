"""Behaviour: ``GET /api/plugins/kanban/config`` exposes ``dependency_lines``.

``dashboard.kanban.dependency_lines`` accepts ``off``, ``hover`` or ``always``; the default is
``hover``; any absent or invalid value is normalised to ``hover`` with a 200 response. Fixtures
are copied from ``test_kanban_board_edges.py`` (no shared conftest exists for them).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb

CONFIG = "/api/plugins/kanban/config"


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_dependency_lines_test", plugin_file,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def client(kanban_home):
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return TestClient(app)


def _write_dependency_lines(home: Path, raw_value: str) -> None:
    (home / "config.yaml").write_text(
        "dashboard:\n"
        "  kanban:\n"
        f"    dependency_lines: {raw_value}\n"
    )


def _get_config(client) -> dict:
    r = client.get(CONFIG)
    assert r.status_code == 200, f"GET /config must answer 200, got {r.status_code}: {r.text}"
    return r.json()


def test_absent_key_defaults_to_hover(kanban_home, client):
    (kanban_home / "config.yaml").write_text(
        "dashboard:\n"
        "  kanban:\n"
        "    lane_by_profile: false\n"
    )
    data = _get_config(client)
    assert data["dependency_lines"] == "hover", (
        "without dashboard.kanban.dependency_lines the default must be 'hover'"
    )


@pytest.mark.parametrize("mode", ["always", "off"])
def test_configured_mode_is_returned(kanban_home, client, mode):
    _write_dependency_lines(kanban_home, mode)
    data = _get_config(client)
    assert data["dependency_lines"] == mode, (
        f"dashboard.kanban.dependency_lines: {mode} must be returned as '{mode}'"
    )


@pytest.mark.parametrize("raw_value", ["bogus", "3"])
def test_invalid_mode_is_normalised_to_hover(kanban_home, client, raw_value):
    _write_dependency_lines(kanban_home, raw_value)
    data = _get_config(client)
    assert data["dependency_lines"] == "hover", (
        f"an invalid dependency_lines value ({raw_value}) must be normalised to 'hover'"
    )
