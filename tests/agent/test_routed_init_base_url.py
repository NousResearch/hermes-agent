"""A keyless agent init routes through the provider router; it must keep the resolved endpoint.

The dashboard builds a named profile's agent with the configured ``model.base_url`` but no key
(the key lives in the process env, outside that profile's secret scope). The router then took
the OpenRouter pool row's canonical host, so a region-locked key 403'd and the session persisted
the wrong endpoint (#149695).
"""

import json

import pytest


@pytest.mark.parametrize("base_url, expected", [
    ("https://us.openrouter.ai/api/v1", "https://us.openrouter.ai/api/v1/"),
    (None, "https://us.openrouter.ai/api/v1/"),  # no resolved endpoint: the pool row's (config's) host
    # A host OpenRouter does not own never receives the OpenRouter credential.
    ("https://proxy.example.test/v1", "https://us.openrouter.ai/api/v1/"),
    # api.openai.com is OpenAI's host, not OpenRouter's (``openai`` is only a legacy typed alias).
    ("https://api.openai.com/v1", "https://us.openrouter.ai/api/v1/"),
])
def test_named_profile_keyless_init_keeps_resolved_base_url(tmp_path, monkeypatch, base_url, expected):
    home = tmp_path / "profiles" / "work"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(json.dumps({"model": {
        "default": "z-ai/glm-5.3-flash", "provider": "openrouter",
        "base_url": "https://us.openrouter.ai/api/v1"}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NOUS_API_KEY", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-dummy")
    from run_agent import AIAgent

    agent = AIAgent(model="z-ai/glm-5.3-flash", provider="openrouter", base_url=base_url, api_key=None,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])

    assert str(agent.client.base_url) == expected
    assert agent.provider == "openrouter"


def test_keyless_local_actual_keeps_its_loopback_endpoint(tmp_path, monkeypatch):
    """Actual's local server needs no key: its loopback URL is the provider's own route."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("ACTUAL_API_KEY", "ACTUAL_BASE_URL", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    from run_agent import AIAgent

    agent = AIAgent(model="actual-default", provider="actual", base_url="http://127.0.0.1:8080", api_key=None,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])

    assert str(agent.client.base_url) == "http://127.0.0.1:8080/v1/"


def test_keyless_named_provider_key_stays_on_its_configured_endpoint(tmp_path, monkeypatch):
    """A ``providers:`` entry owns only its own endpoint: its key is never paired with another host."""
    (tmp_path / "config.yaml").write_text(json.dumps({
        "model": {"default": "m1", "provider": "mylab", "base_url": "http://127.0.0.1:9/v1"},
        "providers": {"mylab": {"base_url": "http://127.0.0.1:9/v1", "api_key": "sk-lab-dummy"}}}))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "NOUS_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    from run_agent import AIAgent

    agent = AIAgent(model="m1", provider="mylab", base_url="http://localhost:8/v1", api_key=None,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])

    assert str(agent.client.base_url) == "http://127.0.0.1:9/v1/"
