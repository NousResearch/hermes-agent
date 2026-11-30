"""The loader's ``os.environ`` credential sweep runs only where a load has published its values.

``_sanitize_loaded_credentials`` is the point a dotenv or secret-source pass's values are live in the
process env (the launch-scope tests hook it there to land an activation between the publish and the
record). Paths that only compute what a load would publish strip their own dict instead: invoking the
sweep from them fires that point before anything was published.
"""
from __future__ import annotations

import os

import pytest

from hermes_cli import env_loader


@pytest.fixture
def sweeps(monkeypatch):
    """Record each sweep; takes no argument, as the process-env sweep does."""
    calls: list[None] = []
    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", lambda: calls.append(None))
    return calls


def test_the_deployment_bootstrap_never_runs_the_process_env_sweep(tmp_path, monkeypatch, sweeps):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("HERMES_SECRET_STORE=local\nRV_API_KEY=k\u00e9y\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    env_loader.apply_config_bootstrap_env(lambda kind: frozenset(), home, None)
    assert os.environ["HERMES_SECRET_STORE"] == "local"
    assert sweeps == []


def test_a_read_only_launch_layer_strips_its_own_values_without_the_sweep(tmp_path, monkeypatch, sweeps):
    monkeypatch.delenv("RV_SWEEP_API_KEY", raising=False)
    values = env_loader.launch_dotenv_values(tmp_path / ".env", "RV_SWEEP_API_KEY=k\u00e9y\n".encode())
    assert values == {"RV_SWEEP_API_KEY": "ky"}
    assert "RV_SWEEP_API_KEY" not in os.environ
    assert sweeps == []
