"""A credentialless bare ``custom`` request must ride the named entry serving its model.

Regression for #145614: a bare ``model.provider: custom`` pick with no
``base_url``/``api_key`` of its own fell through the whole ladder and raised
"provider 'custom' resolved without credentials" even though a ``providers:``
entry serving the session's model declared the credential. The resolution seam
was the one place the bare class was never healed to the named identity — the
route-key and runtime-metadata seams already heal it.
"""

import json

import pytest

from hermes_cli.auth_constants import AuthError
from hermes_cli.runtime_provider import resolve_runtime_provider


PROVIDER_CONFIG = {
    "model": {"default": "zai-org/GLM-5.3-Flash", "provider": "custom"},
    "providers": {
        "my-provider": {
            "name": "MyProvider",
            "base_url": "https://api.console.example.test/v1",
            "model": "zai-org/GLM-5.3-Flash",
            "key_env": "HERMES_TEST_MYPROVIDER_KEY",
        }
    },
}


LAN_URL = "http://192.168.0.155:8080/v1"


def _lan_config(model_cfg=None, **entry):
    return {
        "model": {"default": "lan-model", "provider": "lan", **(model_cfg or {})},
        "providers": {"lan": {"name": "lan", "base_url": LAN_URL, "models": ["lan-model"], **entry}},
    }


def test_bare_custom_never_rides_an_entry_for_its_url_alone(monkeypatch):
    """Sharing ``model.base_url`` is not serving the model: healing here would send a model the
    entry never declared, plus its key, to a server that may not host it."""
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: _lan_config({"base_url": LAN_URL}, key_env="HERMES_TEST_LAN_KEY"))
    monkeypatch.setenv("HERMES_TEST_LAN_KEY", "test-key-123")

    with pytest.raises(AuthError, match="resolved without credentials"):
        resolve_runtime_provider(requested="custom", target_model="staged-local-model")


def test_bare_custom_resolves_through_the_entry_serving_its_model(monkeypatch):
    """The issue's shape end to end: a real config.yaml in the profile, ``model.provider: custom``
    with no URL or key, and a ``providers:`` entry declaring the model and its ``key_env``."""
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps(PROVIDER_CONFIG))
    monkeypatch.setenv("HERMES_TEST_MYPROVIDER_KEY", "test-key-123")

    runtime = resolve_runtime_provider(requested="custom", target_model="zai-org/GLM-5.3-Flash")

    assert runtime["base_url"] == "https://api.console.example.test/v1"
    assert runtime["api_key"] == "test-key-123"
