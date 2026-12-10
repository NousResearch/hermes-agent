"""A fresh gateway runtime must respect the configured primary model's persisted cooldown (#167360)."""

import json
import time

import pytest

from agent.credential_pool import load_pool
from gateway import run as gateway_run
from hermes_constants import get_hermes_home

PRIMARY = "claude-opus-5-5"
BACKUP = "openai/gpt-4o-mini"
KEY = "sk-ant-api03-synthetic-gateway-test-key"


@pytest.mark.parametrize("account_window", [False, True], ids=["per-model", "account-wide"])
def test_default_runtime_routes_around_persisted_primary_cooldown(monkeypatch, account_window):
    home = get_hermes_home()
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    (home / "config.yaml").write_text(
        "model:\n"
        f"  default: {PRIMARY}\n"
        "  provider: anthropic\n"
        "fallback_providers:\n"
        "  - provider: openrouter\n"
        f"    model: {BACKUP}\n",
        encoding="utf-8",
    )
    (home / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [{
        "id": "seat", "label": "seat", "auth_type": "api_key", "priority": 0,
        "source": "manual", "access_token": KEY,
    }]}}), encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-openrouter-test-key")
    assert gateway_run._resolve_runtime_agent_kwargs()["provider"] == "anthropic"

    reset_at = time.time() + 3600
    error_context = {"reset_at": reset_at}
    if account_window:
        error_context["subscription_window"] = "seven_day"
    load_pool("anthropic").mark_exhausted_and_rotate(
        status_code=429, error_context=error_context, api_key_hint=KEY,
        failure_reason="rate_limit", model=PRIMARY,
    )
    assert load_pool("anthropic").token_is_blocked(KEY, model=PRIMARY)

    fallback = gateway_run._resolve_runtime_agent_kwargs()
    assert fallback["provider"] == "openrouter"
    assert fallback["model"] == BACKUP

    monkeypatch.setattr(time, "time", lambda: reset_at + 1)
    restored = gateway_run._resolve_runtime_agent_kwargs()
    assert restored["provider"] == "anthropic"
    assert "model" not in restored
