"""#91591: the OpenRouter credential pool authenticates; a regional ``model.base_url`` routes."""

import json
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import recover_with_credential_pool
from hermes_cli import runtime_provider as rp
from hermes_cli.config import save_config
from hermes_constants import get_hermes_home

_EU = "https://eu.openrouter.ai/api/v1"
_KEYS = ("sk-or-" + "v1-" + "p" * 40, "sk-or-" + "v1-" + "q" * 40)


def _profile(monkeypatch, config_url, keys):
    for var in ("OPENAI_BASE_URL", "OPENROUTER_BASE_URL", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "CUSTOM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    save_config({"model": {"provider": "openrouter", "base_url": config_url, "default": "openai/gpt-5"}})
    rows = [{"id": f"or{i}", "label": f"k{i}", "auth_type": "api_key", "priority": i, "source": "manual",
             "access_token": key, "base_url": "https://openrouter.ai/api/v1"} for i, key in enumerate(keys)]
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {},
                                                             "credential_pool": {"openrouter": rows}}))


@pytest.mark.parametrize(("config_url", "expected_url"), [
    pytest.param(_EU, _EU, id="regional-endpoint-routes"),
    pytest.param("http://eu.openrouter.ai/api/v1", "https://openrouter.ai/api/v1", id="plaintext-http-never-carries-the-key"),
])
def test_openrouter_pool_key_follows_a_regional_config_base_url(monkeypatch, config_url, expected_url):
    _profile(monkeypatch, config_url, _KEYS[:1])

    resolved = rp.resolve_runtime_provider(requested="openrouter")

    assert (resolved["base_url"], resolved["api_key"], resolved["source"]) == (expected_url, _KEYS[0], "manual")


def test_a_regional_route_rotates_to_the_next_pool_key_and_stays_regional(monkeypatch):
    _profile(monkeypatch, _EU, _KEYS)
    resolved = rp.resolve_runtime_provider(requested="openrouter")
    swapped = []
    agent = SimpleNamespace(_credential_pool=resolved["credential_pool"], provider="openrouter", model="openai/gpt-5",
                            base_url=resolved["base_url"], api_key=resolved["api_key"],
                            _swap_credential=lambda entry: swapped.append(entry) or True)

    recovered, _ = recover_with_credential_pool(agent, status_code=402, has_retried_429=False)

    assert recovered, "the next key was refused as serving another endpoint"
    assert (swapped[0].runtime_api_key, swapped[0].runtime_base_url) == (_KEYS[1], _EU)
