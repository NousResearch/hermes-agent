"""Config knobs for gateway concurrency cadence: housekeeping tick/pool width and the
change-watcher interval scale. Defaults must mirror the historical hardcoded constants."""
from gateway.config import GatewayConfig
from hermes_cli.config_defaults import DEFAULT_CONFIG


def test_defaults_match_historical_constants():
    cfg = GatewayConfig.from_dict({})
    assert cfg.housekeeping_interval_seconds == 60
    assert cfg.housekeeping_max_workers == 4
    assert cfg.change_watch_interval_scale == 1.0


def test_nested_gateway_section_parsed():
    cfg = GatewayConfig.from_dict({"gateway": {
        "housekeeping_interval_seconds": 300,
        "housekeeping_max_workers": 8,
        "change_watch_interval_scale": 2.5,
    }})
    assert cfg.housekeeping_interval_seconds == 300
    assert cfg.housekeeping_max_workers == 8
    assert cfg.change_watch_interval_scale == 2.5


def test_defaults_file_documents_the_knobs():
    gw = DEFAULT_CONFIG.get("gateway") or {}
    assert gw.get("housekeeping_interval_seconds") == 60
    assert gw.get("housekeeping_max_workers") == 4
    assert gw.get("change_watch_interval_scale") == 1.0


def test_out_of_range_scale_falls_back():
    cfg = GatewayConfig.from_dict({"gateway": {"change_watch_interval_scale": 0.0}})
    assert cfg.change_watch_interval_scale == 1.0
