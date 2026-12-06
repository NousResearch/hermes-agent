"""A bare ``provider: custom`` block on openrouter.ai sends the key configured beside it (#124527)."""

from __future__ import annotations

import json

import pytest

OPENROUTER = "https://openrouter.ai/api/v1"


@pytest.mark.parametrize("model_key", [{"api_key": "sk-or-literal-CCCC3333"}, {"key_env": "MY_OR_KEY"}])
def test_bare_custom_on_openrouter_uses_the_model_blocks_key(tmp_path, monkeypatch, model_key):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "CUSTOM_BASE_URL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MY_OR_KEY", "sk-or-keyenv-DDDD4444")
    (home / "config.yaml").write_text(json.dumps(
        {"model": {"provider": "custom", "base_url": OPENROUTER, "default": "m", **model_key}}), encoding="utf-8")
    from hermes_cli.runtime_provider import resolve_runtime_provider

    resolved = resolve_runtime_provider(requested="custom")
    assert resolved["base_url"] == OPENROUTER
    assert resolved["api_key"] == model_key.get("api_key", "sk-or-keyenv-DDDD4444")
