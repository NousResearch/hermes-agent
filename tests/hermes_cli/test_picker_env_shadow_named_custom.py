"""Regression tests for issue #149233: the /model picker's shadow-dedup must not hide an
explicitly named ``custom_providers`` entry merely because its base_url equals the EFFECTIVE
(env-overridden) endpoint of a built-in provider whose row is backed by a static/curated catalog.

User-written config wins: the named row carries the user's declared model and credential identity;
the built-in env-keyed row stays visible alongside it.
"""

import pytest

from hermes_cli.model_switch import list_authenticated_providers

_SHADOW_URL = "https://custom-dashscope.example.com/v1"


@pytest.fixture(autouse=True)
def _disable_live_custom_provider_model_probe(monkeypatch):
    """Keep picker fixtures independent of local model servers and live /models probes."""
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *_a, **_kw: None)
    monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models.provider_model_ids", lambda *_a, **_kw: [])
    monkeypatch.setattr("hermes_cli.models_local.fetch_ollama_local_models", lambda *_a, **_kw: None)


def _picker_rows(monkeypatch):
    """The #149233 shape: DASHSCOPE_BASE_URL points a key-backed built-in (alibaba) at the same
    URL the user explicitly named in custom_providers."""
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", _SHADOW_URL)
    monkeypatch.setattr(
        "agent.models_dev.fetch_models_dev",
        lambda: {
            "alibaba": {
                "name": "Alibaba Cloud (DashScope)",
                "env": ["DASHSCOPE_API_KEY"],
            }
        },
    )
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    return list_authenticated_providers(
        current_provider="alibaba",
        user_providers={},
        custom_providers=[
            {
                "name": "my-dashscope-override",
                "base_url": _SHADOW_URL,
                "api_key": "sk-test",
                "model": "qwen3.6-plus",
            }
        ],
        max_models=50,
    )


def test_env_shadow_named_custom_provider_row_stays_visible(monkeypatch):
    """Issue #149233: a named custom_providers entry whose URL equals an env-overridden built-in
    endpoint must not be swallowed by the URL shadow-dedup — the user wrote the entry, so the
    picker keeps it with its own declared model instead of leaving only a catalog-backed row."""
    rows = _picker_rows(monkeypatch)

    named = [p for p in rows if "my-dashscope-override" in str(p.get("slug", ""))]
    assert named, (
        "named custom_providers row missing from picker rows: "
        f"{[p['slug'] for p in rows]}"
    )
    assert named[0]["models"], f"named row lost its declared models: {named[0]}"
    assert "qwen3.6-plus" in named[0]["models"]


def test_env_shadow_builtin_row_stays_present(monkeypatch):
    """Regression guard: keeping the named row visible must not evict the env-keyed built-in
    row it shares a URL with — both representations stay listed."""
    rows = _picker_rows(monkeypatch)

    assert any(p.get("slug") == "alibaba" for p in rows), (
        f"built-in alibaba row missing: {[p['slug'] for p in rows]}"
    )
