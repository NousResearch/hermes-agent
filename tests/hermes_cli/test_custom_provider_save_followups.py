"""Saving and removing custom endpoints through the keyed ``providers:`` map."""

from hermes_cli import main_provider_setup as setup
from hermes_cli.config import get_config_path, load_config, save_config
from hermes_cli.model_switch_providers import _save_discovered_models_to_config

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


def test_save_discovered_models_persists_keyed_entry_by_identity(monkeypatch):
    """Catalog refresh updates only the selected keyed provider, even for shared URLs."""
    saved = []
    config = {
        "providers": {
            "endpoint-prod-7f3a": {"name": "Friendly Alpha", "api": "https://proxy.example/v1",
                                    "transport": "openai_chat", "key_env": "ALPHA_KEY",
                                    "models": {"old": {}}, "models_discovered": True},
            "beta": {"api": "https://proxy.example/v1", "transport": "openai_chat",
                     "key_env": "BETA_KEY", "models": {"old": {}}},
        }
    }
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr("hermes_cli.config.save_config", lambda cfg: saved.append(cfg))

    _save_discovered_models_to_config(
        "https://proxy.example/v1", ["fresh"], api_mode="openai_chat",
        provider_key="endpoint-prod-7f3a", credential_identity="env:ALPHA_KEY")

    assert len(saved) == 1
    assert config["providers"]["endpoint-prod-7f3a"]["models"] == {"fresh": {}}
    assert config["providers"]["endpoint-prod-7f3a"]["models_discovered"] is True
    assert config["providers"]["beta"]["models"] == {"old": {}}


def test_saving_a_legacy_row_updates_it_in_place_and_keeps_env_references(monkeypatch):
    monkeypatch.setenv("DEMO_KEY", "fake-secret-value")
    path = get_config_path()
    path.write_text("custom_providers:\n- name: Demo\n  base_url: " + URL + "\n  api_key: ${DEMO_KEY}\n")
    setup._save_custom_provider(URL, name="Demo", model="m")
    text = path.read_text()
    assert "${DEMO_KEY}" in text and "fake-secret-value" not in text
    cfg = load_config()
    assert cfg["custom_providers"][0]["model"] == "m"
    assert not cfg.get("providers")
