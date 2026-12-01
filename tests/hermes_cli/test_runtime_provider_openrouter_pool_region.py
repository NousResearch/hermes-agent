"""#91591: the OpenRouter credential pool authenticates; a regional ``model.base_url`` routes."""

import json

import pytest

from hermes_cli import runtime_provider as rp
from hermes_cli.config import save_config
from hermes_constants import get_hermes_home


@pytest.mark.parametrize(("config_url", "expected_url"), [
    pytest.param("https://eu.openrouter.ai/api/v1", "https://eu.openrouter.ai/api/v1", id="regional-endpoint-routes"),
    pytest.param("http://eu.openrouter.ai/api/v1", "https://openrouter.ai/api/v1", id="plaintext-http-never-carries-the-key"),
])
def test_openrouter_pool_key_follows_a_regional_config_base_url(monkeypatch, config_url, expected_url):
    for var in ("OPENAI_BASE_URL", "OPENROUTER_BASE_URL", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "CUSTOM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    pool_key = "sk-or-" + "v1-" + "p" * 40
    save_config({"model": {"provider": "openrouter", "base_url": config_url, "default": "openai/gpt-5"}})
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {
        "openrouter": [{"id": "or1", "label": "k", "auth_type": "api_key", "priority": 0, "source": "manual",
                        "access_token": pool_key, "base_url": "https://openrouter.ai/api/v1"}]}}))

    resolved = rp.resolve_runtime_provider(requested="openrouter")

    assert (resolved["base_url"], resolved["api_key"], resolved["source"]) == (expected_url, pool_key, "manual")
