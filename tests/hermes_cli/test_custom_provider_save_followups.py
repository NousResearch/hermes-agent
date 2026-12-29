"""Saving and removing custom endpoints through the keyed ``providers:`` map."""

import pytest

from hermes_cli import main_provider_setup as setup
from hermes_cli import model_setup_flows_custom as flows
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


@pytest.mark.parametrize("second", ["https://example.invalid/team-b/v1", "https://other.invalid/v1"])
def test_a_taken_name_never_hands_its_key_to_another_url(second):
    setup._save_custom_provider(URL, api_key="sk-first", name="Demo")
    first = load_config()["providers"]["demo"]
    for _ in range(2):  # saving the second URL again must not create a third entry
        setup._save_custom_provider(second, name="Demo")
    providers = load_config()["providers"]
    assert providers["demo"] == first
    assert set(providers) == {"demo", "demo-2"}
    assert providers["demo-2"] == {"name": "Demo-2", "api": second}


@pytest.mark.parametrize("answer, replaced", [("", False), ("1", False), ("2", True)])
def test_wizard_asks_before_reusing_a_taken_name(monkeypatch, answer, replaced):
    setup._save_custom_provider(URL, api_key="sk-first", name="Demo")
    monkeypatch.setattr(flows, "_radiolist", lambda *a, **k: None)
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    other = "https://other.invalid/v1"
    name, replace = flows._resolve_name_clash("Demo", other)
    assert (name, replace) == (("Demo", True) if replaced else ("Demo-2", False))
    setup._save_custom_provider(other, name=name, replace=replace)
    providers = load_config()["providers"]
    if replaced:
        assert providers == {"demo": {"name": "Demo", "api": other}}
    else:
        assert providers["demo"]["api"] == URL and providers["demo-2"]["api"] == other


def test_wizard_does_not_ask_for_the_same_url_and_cancel_writes_nothing(monkeypatch):
    setup._save_custom_provider(URL, name="Demo")
    asked = []
    monkeypatch.setattr(flows, "_radiolist", lambda *a, **k: asked.append(a) or -1)
    assert flows._resolve_name_clash("Demo", URL) == ("Demo", False) and not asked
    assert flows._resolve_name_clash("Demo", "https://other.invalid/v1") is None and asked


def test_replacing_a_legacy_row_keeps_the_other_rows_env_references(monkeypatch):
    monkeypatch.setenv("OTHER_KEY", "fake-secret-value")
    path = get_config_path()
    path.write_text("custom_providers:\n- name: Demo\n  base_url: " + URL + "\n"
                    "- name: Other\n  base_url: https://x.invalid/v1\n  api_key: ${OTHER_KEY}\n")
    setup._save_custom_provider("https://new.invalid/v1", name="Demo", replace=True)
    text = path.read_text()
    assert "${OTHER_KEY}" in text and "fake-secret-value" not in text
    assert [r["name"] for r in load_config()["custom_providers"]] == ["Other"]
