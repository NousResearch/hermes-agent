"""``gateway.state_read_pool_max`` reaches the gateway from config.yaml and is bounded."""

import pytest


def test_load_gateway_config_reads_nested_state_read_pool_max(tmp_path, monkeypatch):
    """The startup loader builds gw_data flat, so the nested key must be bridged to be honored."""
    from gateway.config import load_gateway_config

    (tmp_path / "config.yaml").write_text("gateway:\n  state_read_pool_max: 128\n", encoding="utf-8")
    monkeypatch.setattr("gateway.config.get_hermes_home", lambda: tmp_path)

    assert load_gateway_config().state_read_pool_max == 128


@pytest.mark.parametrize("value", [None, 0, -5, 10**6, "many"])
def test_unset_or_out_of_range_state_read_pool_max_keeps_the_store_default(value):
    from gateway.config import GatewayConfig

    assert GatewayConfig.from_dict({"gateway": {"state_read_pool_max": value}}).state_read_pool_max is None


def test_state_read_pool_max_round_trips():
    from gateway.config import GatewayConfig

    assert GatewayConfig.from_dict({"state_read_pool_max": 96}).to_dict()["state_read_pool_max"] == 96
