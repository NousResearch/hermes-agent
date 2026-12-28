"""Saving and removing custom endpoints through the keyed ``providers:`` map."""

from hermes_cli import main_provider_setup as setup
from hermes_cli.config import load_config, save_config

URL = "https://example.invalid/v1"


def test_save_never_overwrites_another_provider_that_owns_the_slug():
    cfg = load_config()
    cfg["providers"] = {"demo": {"name": "Other", "api": "https://other.invalid/v1"}}
    save_config(cfg)
    setup._save_custom_provider(URL, name="Demo", model="m")
    providers = load_config()["providers"]
    assert providers["demo"]["name"] == "Other"
    assert providers["demo-2"]["api"] == URL


def test_literal_key_is_not_written_into_config_and_auto_detect_drops_transport():
    setup._save_custom_provider(URL, api_key="sk-literal-value", name="Demo", api_mode="anthropic_messages")
    entry = load_config()["providers"]["demo"]
    assert "api_key" not in entry and entry["key_env"]
    setup._save_custom_provider(URL, name="Demo", api_mode="")
    again = load_config()["providers"]["demo"]
    assert "transport" not in again and again["key_env"] == entry["key_env"]


def test_a_newly_saved_endpoint_can_be_removed(monkeypatch):
    setup._save_custom_provider(URL, name="Demo", model="m")
    monkeypatch.setattr(setup, "_radiolist", lambda title, choices: 0)
    setup._remove_custom_provider({})
    assert "demo" not in (load_config().get("providers") or {})
