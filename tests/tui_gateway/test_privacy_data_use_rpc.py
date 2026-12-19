"""privacy.data_use: provider data use is read per configured route and stays separate from the
usage-stats answer, so turning Hermes' own usage stats off never presents a vendor policy as changed,
and only a route reaching the vendor's own host gets a documented fact."""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml

from tui_gateway import server


def _home(monkeypatch, tmp_path: Path, model: dict) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({"model": model}), encoding="utf-8")
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    return home


def _call(method: str, params: dict) -> dict:
    return server._methods[method]("rid", params)["result"]


def test_usage_stats_off_keeps_contributor_warning_and_vendor_policy(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path, {"provider": "meta-ai", "default": "muse-spark-1.3-contributor"})
    before = _call("privacy.data_use", {})

    _call("shared_metrics.set", {"enabled": False, "send": False})
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    after = _call("privacy.data_use", {})

    assert after == before
    [route] = after["routes"]
    assert route["verified"] is True
    assert route["training"]["state"] == "trains"
    assert route["training"]["source"].startswith("https://dev.meta.ai/")
    assert "CONTRIBUTOR TIER" in route["warning"]


def test_custom_endpoint_gets_no_badge_even_for_a_documented_provider_id(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path, {"provider": "anthropic", "default": "claude-x",
                                  "base_url": "https://relay.example.invalid/v1"})
    [route] = _call("privacy.data_use", {})["routes"]
    assert route["verified"] is False
    assert route["training"] == {"state": "unknown", "source": None, "days": None}
    assert route["retention"] == {"state": "unknown", "source": None, "days": None}

    _home_custom = tmp_path / "c"
    _home_custom.mkdir()
    (_home_custom / "config.yaml").write_text(yaml.safe_dump(
        {"model": {"provider": "custom", "default": "muse-spark-1.3-contributor",
                   "base_url": "http://127.0.0.1:9/v1"}}), encoding="utf-8")
    monkeypatch.setattr(server, "_hermes_home", _home_custom)
    monkeypatch.setenv("HERMES_HOME", str(_home_custom))
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    [custom] = _call("privacy.data_use", {})["routes"]
    assert custom["verified"] is False
    assert custom["training"]["state"] == "unknown"
    assert custom["warning"]  # the explicit selection warning is never dropped
