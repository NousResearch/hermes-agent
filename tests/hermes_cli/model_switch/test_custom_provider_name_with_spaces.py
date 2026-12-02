"""#159470: a custom provider whose name has spaces must survive a /model round trip.

``switch_model`` hands its ``target_provider`` back as ``explicit_provider`` on the next call
(the gateway re-resolves every switch), so the token it returns must resolve to the same entry.
"""

import pytest

import hermes_yaml as yaml
from hermes_cli.config import load_config
from hermes_cli.model_switch import switch_model

_VALIDATION = {"accepted": True, "persist": True, "recognized": True, "message": None}
_BASE_URL = "http://127.0.0.1:8000/v1"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *a, **k: _VALIDATION)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_info", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.model_switch.get_model_capabilities", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *a, **k: None)


@pytest.mark.parametrize("name", ["gpt-oss-120b (PROMETHEUS)", "My Model", "plain-name"])
def test_switch_token_resolves_on_resubmit(name, monkeypatch, tmp_path):
    entry = {"name": name, "base_url": _BASE_URL, "api_key": "sk-test", "model": "gpt-oss-120b"}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"custom_providers": [entry]}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = load_config()
    kwargs = {"user_providers": cfg.get("providers"), "custom_providers": cfg.get("custom_providers")}

    first = switch_model(raw_input="gpt-oss-120b", current_provider="openrouter", current_model="x/y", **kwargs)
    assert first.success, first.error_message
    assert first.base_url == _BASE_URL

    again = switch_model(raw_input="gpt-oss-120b", current_provider=first.target_provider,
                         current_model="gpt-oss-120b", explicit_provider=first.target_provider, **kwargs)
    assert again.success, again.error_message
    assert again.target_provider == first.target_provider
    assert again.base_url == _BASE_URL


def test_previously_saved_raw_name_token_still_resolves():
    from hermes_cli.providers import resolve_custom_provider
    entry = {"name": "My Model (server 1)", "base_url": _BASE_URL, "api_key": "sk-test"}
    resolved = resolve_custom_provider("custom:My Model (server 1)", [entry])
    assert resolved is not None
    assert resolved.base_url == _BASE_URL
