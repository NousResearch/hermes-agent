"""A Channels response describes one gateway state, even during a restart."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway import config
from hermes_cli.web_routers import messaging


@pytest.mark.parametrize("scoped", [False, True])
def test_cards_share_one_snapshot_but_the_next_request_refreshes_it(tmp_path, monkeypatch, scoped):
    entries = [
        dict(id=name, name=name, description="", docs_url="", env_vars=[], required_env=["TOKEN"])
        for name in ("telegram", "discord")
    ]
    live = Mock(side_effect=[SimpleNamespace(running=True), SimpleNamespace(running=False)])
    monkeypatch.setattr(messaging, "resolve_gateway_liveness", live)
    monkeypatch.setattr(messaging, "load_env", dict)
    monkeypatch.setattr(messaging, "get_secret_source_values", lambda home: {})
    monkeypatch.setattr(messaging, "served_profile_runtime", lambda *args: None)
    yaml = Mock(return_value={})
    gateway = Mock(return_value=config.GatewayConfig())
    monkeypatch.setattr(messaging, "load_config", yaml)
    monkeypatch.setattr(config, "load_gateway_config", gateway)

    for running in (True, False):
        cards = messaging._platform_payloads(tmp_path if scoped else None, entries)
        assert [card["gateway_running"] for card in cards] == [running, running]
    assert (yaml.call_count, gateway.call_count) == ((2, 0) if scoped else (0, 2))
