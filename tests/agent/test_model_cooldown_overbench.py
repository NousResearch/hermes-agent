"""A model cooldown benches one model on a login, never the login itself (#156377, #127917).

Real ``agent.credential_pool`` against a real temp auth store.
"""
import json
import time

import pytest

ENTITLED = "gpt-5.5"
FOREIGN = "claude-opus-4-6"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    return root


def _codex_row(token, cooldowns, source="manual:device_code"):
    return {"id": "acct", "label": "acct", "auth_type": "oauth", "priority": 0, "source": source,
            "access_token": token, "refresh_token": "rt-" + token,
            "base_url": "https://chatgpt.com/backend-api/codex", "model_cooldowns": cooldowns}


def test_entitlement_bench_refuses_only_its_model(home):
    """One entitlement 400 for another vendor's model used to make a model-less caller (status,
    usage, diagnostics) see no Codex login for a year."""
    (home / "auth.json").write_text(json.dumps(
        {"version": 1, "credential_pool": {"openai-codex": [_codex_row("tok-a", {})]}}))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    pool.mark_exhausted_and_rotate(
        status_code=400, failure_reason="model_entitlement", model=FOREIGN,
        error_context={"message": f"The '{FOREIGN}' model is not supported when using Codex with a ChatGPT account."})

    fresh = load_pool("openai-codex")
    assert fresh.entries()[0].model_cooldowns[FOREIGN] > time.time() + 300 * 86400  # the bench itself stays
    assert fresh.select(model=FOREIGN) is None
    assert fresh.has_available() and fresh.select() is not None
    assert fresh.select(model=ENTITLED) is not None


def test_rate_window_is_capped_at_the_longest_real_window(home):
    """A 429 naming a reset months out benches the model for at most eight days."""
    from agent.credential_pool_model_cooldowns import MODEL_WINDOW_COOLDOWN_CAP_SECONDS

    key = "sk-ant-api03-synthetic-test-key-0000"
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [{
        "id": "seat", "label": "seat", "auth_type": "api_key", "priority": 0, "source": "manual",
        "access_token": key}]}}))
    from agent.credential_pool import load_pool

    pool = load_pool("anthropic")
    pool.mark_exhausted_and_rotate(
        status_code=429, api_key_hint=key, failure_reason="rate_limit", model="claude-sonnet-4-5",
        error_context={"message": "rate limit", "reset_at": time.time() + 90 * 86400})
    until = pool.entries()[0].model_cooldowns["claude-sonnet-4-5"]
    assert until <= time.time() + MODEL_WINDOW_COOLDOWN_CAP_SECONDS
    assert pool.select() is None  # a model-less caller still honours a rate window


def test_relogin_clears_the_model_bench(home):
    """A completed login writes a fresh token pair to the singleton; the seeded row used to keep (and
    the disk merge re-apply) its year-long bench, so re-login did not help."""
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {"tokens": {"access_token": "tok-new", "refresh_token": "rt-new"},
                                       "auth_mode": "chatgpt"}},
        "credential_pool": {"openai-codex": [
            _codex_row("tok-old", {ENTITLED: time.time() + 365 * 86400}, source="device_code")]}}))
    from agent.credential_pool import load_pool

    assert load_pool("openai-codex").select(model=ENTITLED) is not None
    rows = json.loads((home / "auth.json").read_text())["credential_pool"]["openai-codex"]
    assert not any(row.get("model_cooldowns") for row in rows)


def test_unchanged_token_keeps_the_model_bench(home):
    """Control: an ordinary reload (same token on both sides) keeps the bench."""
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {"tokens": {"access_token": "tok-old", "refresh_token": "rt-tok-old"},
                                       "auth_mode": "chatgpt"}},
        "credential_pool": {"openai-codex": [
            _codex_row("tok-old", {ENTITLED: time.time() + 365 * 86400}, source="device_code")]}}))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    assert pool.select(model=ENTITLED) is None
    assert pool.select(model="gpt-5.4") is not None
