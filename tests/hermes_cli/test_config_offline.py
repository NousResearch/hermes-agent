"""agent.offline: Hermes opens no connection on its own, while explicit asks still go out."""

from __future__ import annotations

import socket

import pytest

from agent import models_dev
from hermes_cli import default_plugins, model_catalog, plugin_catalog, plugins_cadence
from hermes_constants import get_hermes_home


@pytest.fixture
def egress(monkeypatch):
    """Record every DNS lookup / connect attempt and refuse it, so no test leaves the box."""
    attempts: list[str] = []

    def refuse(name):
        def _refused(*args, **kwargs):
            attempts.append(f"{name}{args[:1]}")
            raise OSError("network refused by test")
        return _refused

    monkeypatch.setattr(socket, "getaddrinfo", refuse("getaddrinfo"))
    monkeypatch.setattr(socket, "create_connection", refuse("create_connection"))
    monkeypatch.setattr(socket.socket, "connect", refuse("connect"))
    monkeypatch.setattr(models_dev, "_models_dev_cache", {})
    monkeypatch.setattr(models_dev, "_models_dev_retry_after", 0)
    monkeypatch.setattr(plugin_catalog, "_live_fetch_failed_until", 0.0)
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("agent:\n  offline: true\n", encoding="utf-8")
    return attempts


def test_offline_background_fetchers_open_no_connection(egress):
    def no_checks(*_args, **_kwargs):
        raise AssertionError("plugin update check ran while offline")

    assert models_dev.fetch_models_dev() == {}
    assert model_catalog.get_catalog() == {}
    assert model_catalog.refresh_catalogs() is False
    assert plugin_catalog.fetch_live_catalog() is None
    assert plugins_cadence.maybe_run_gateway_check(run_checks_fn=no_checks) is None
    assert default_plugins.step_install_default_plugins()["skipped"] == "offline"
    assert egress == []


@pytest.mark.parametrize("explicit", [
    lambda: models_dev.fetch_models_dev(force_refresh=True),
    lambda: plugin_catalog.fetch_live_catalog(force=True),
], ids=["models_dev", "plugin_catalog"])
def test_offline_still_lets_explicit_refreshes_reach_the_network(egress, explicit):
    explicit()
    assert egress, "an explicit refresh must still try the network in offline mode"
