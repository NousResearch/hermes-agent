"""Regression coverage: the auxiliary client cache key follows the pooled credential (#113022).

Points 1/2/5 of the issue: a token rotated or refreshed by another process must yield a new
client instead of a 401 round trip on the cached one, including while a per-model cooldown
hides the entry from ``peek()``.
"""

import json
import time

import pytest

import agent.anthropic_credentials as anth_cred
import agent.auxiliary_client as aux
from hermes_cli.auth import write_credential_pool

MODEL = "claude-sonnet-4-5"


def _seed(provider: str, token: str, *, model_cooldown: str | None = None) -> None:
    row = {
        "id": "entry-1", "label": "pooled", "auth_type": "oauth", "priority": 1, "source": "manual",
        "access_token": token, "refresh_token": f"rt-{token}", "expires_at": time.time() + 3600,
    }
    if model_cooldown:
        row["model_cooldowns"] = {model_cooldown: time.time() + 600}
    write_credential_pool(provider, [row])


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(aux, "_client_cache", {})
    # HERMES_HOME only redirects Hermes-owned state; the borrowed Claude Code
    # reader still consults ~/.claude/.credentials.json and the macOS Keychain,
    # so an ambient login on the host would seed a second un-cooled-down pool
    # entry and break the cooldown assertions below (#114424).
    monkeypatch.setattr(anth_cred, "read_claude_code_credentials", lambda: None)
    return tmp_path / "hermes"




@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_pool_token_rotation_changes_cache_key_and_hides_the_secret(isolated_home, provider):
    """Same entry id, new token -> different key; the token itself never enters the key."""
    _seed(provider, "tok-old")
    before = aux._client_cache_key(provider, async_mode=False, model=MODEL)
    _seed(provider, "tok-new")
    after = aux._client_cache_key(provider, async_mode=False, model=MODEL)

    assert before != after
    flat = repr(before) + repr(after)
    assert "tok-old" not in flat and "tok-new" not in flat
    # unchanged credentials still hit the same entry (control)
    assert aux._client_cache_key(provider, async_mode=False, model=MODEL) == after


def test_pool_cache_hint_follows_rotation_during_per_model_cooldown(isolated_home):
    """A per-model cooldown hides the entry from peek(); the hint must still track the token."""
    _seed("anthropic", "tok-old", model_cooldown=MODEL)
    before = aux._pool_cache_hint("anthropic")
    _seed("anthropic", "tok-new", model_cooldown=MODEL)
    after = aux._pool_cache_hint("anthropic")

    assert before.startswith("anthropic::") and after.startswith("anthropic::")
    assert before != after
    assert "tok-" not in before + after


def _seed_two(provider: str, first_token: str, second_token: str) -> None:
    rows = []
    for idx, token in ((1, first_token), (2, second_token)):
        rows.append({
            "id": f"entry-{idx}", "label": f"pooled-{idx}", "auth_type": "oauth", "priority": idx,
            "source": "manual", "access_token": token, "refresh_token": f"rt-{token}",
            "expires_at": time.time() + 3600,
        })
    write_credential_pool(provider, rows)


def test_sibling_entry_rotation_does_not_churn_selected_entry_key(isolated_home):
    """Only the peeked entry's key is digested: rotating entry-2 keeps entry-1's client cached."""
    _seed_two("anthropic", "tok-a1", "tok-b1")
    before = aux._pool_cache_hint("anthropic")
    assert before.startswith("anthropic:entry-1:")
    _seed_two("anthropic", "tok-a1", "tok-b2")  # sibling rotated, selection unchanged
    assert aux._pool_cache_hint("anthropic") == before
    _seed_two("anthropic", "tok-a2", "tok-b2")  # the selected entry itself rotated
    after = aux._pool_cache_hint("anthropic")
    assert after.startswith("anthropic:entry-1:") and after != before
    assert "tok-" not in before + after


def test_auto_codex_compression_follows_chat_without_taking_another_turn(isolated_home, monkeypatch):
    """Chat has already moved round-robin on. A summary isn't another chat."""
    from agent.credential_pool import load_pool
    from tests.agent.test_credential_pool_codex_singleton_isolation import _iso, _jwt, _write_store

    provider, model = "openai-codex", "gpt-5"
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    now = time.time()
    first, second = (_jwt(name, name, now + 7200) for name in ("first", "second"))
    _write_store(isolated_home, {"access_token": first, "refresh_token": "rt-1"}, _iso(now),
                 {"access_token": second, "refresh_token": "rt-2"})
    (isolated_home / "config.yaml").write_text(json.dumps({
        "credential_pool_strategies": {provider: "round_robin"}}), encoding="utf-8")
    chat = load_pool(provider).select(model=model)
    assert chat.id == "seeded" and load_pool(provider).peek(model=model).id == "manual"
    runtime = {"provider": provider, "model": model, "api_key": chat.runtime_api_key}

    def summary():
        return aux._get_cached_client("auto", task="compression", main_runtime=runtime)[0]

    client = summary()
    assert client.api_key == chat.runtime_api_key
    assert summary() is client
    assert load_pool(provider).peek(model=model).id == "manual"
    load_pool(provider).mark_exhausted_and_rotate(
        status_code=429, api_key_hint=chat.runtime_api_key, model=model,
        error_context={"reason": "usage_limit_reached", "reset_at": now + 3600})
    assert summary().api_key == second


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize(("task", "override", "model"), [
    ("compression", "", "gpt-5"),
    ("title_generation", "", "gpt-5-mini"),
    ("compression", "gpt-5.4", "gpt-5.4"),
    ("title_generation", "gpt-5.4", "gpt-5.4"),
    ("compression", "openai/gpt-5.4", "gpt-5"),  # Slash override rejected on a bare-model route.
])
def test_auto_codex_respects_model_cooldowns_and_pool_endpoints(isolated_home, monkeypatch, task, override, model, warm):
    """Both a cold selection and a cache hit must respect cooldowns on the model actually sent."""
    from agent.credential_pool import CredentialPool, PooledCredential

    provider = "openai-codex"
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    runtime = {"provider": provider, "model": "gpt-5", "api_key": "chat", "base_url": "https://chat.example/v1"}
    config = {"provider": "auto", "model": override, "prefer_fast_model": task == "title_generation"}
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: config)
    monkeypatch.setattr(aux, "_get_aux_model_for_provider", lambda *a, **kw: "gpt-5-mini")
    route_provider, requested_model, *_ = aux._resolve_task_provider_model(task)
    cooldowns = {}

    def pool(_provider):
        return CredentialPool(provider, [
            PooledCredential(provider, name, name, "api_key", i, "manual", name, base_url=f"https://{name}.example/v1",
                             model_cooldowns=dict(cooldowns) if name == "chat" else None)
            for i, name in enumerate(("other", "chat"))])

    monkeypatch.setattr(aux, "load_pool", pool)

    def route():
        client, resolved = aux._get_cached_client(route_provider, requested_model, task=task, main_runtime=runtime)
        assert resolved == model
        return client.api_key, str(client.base_url).rstrip("/")

    if warm:
        assert route() == ("chat", "https://chat.example/v1")
    cooldowns[model] = time.time() + 3600
    assert route() == ("other", "https://other.example/v1")

    # Limits on other models (including a replaced default) leave the chat login eligible.
    cooldowns.clear()
    unrelated = {"other", runtime["model"], "gpt-5-mini", override} - {model, ""}
    cooldowns.update(dict.fromkeys(unrelated, time.time() + 3600))
    assert route() == ("chat", "https://chat.example/v1")
    runtime["api_key"] = "not-in-this-profile"
    assert route() == ("other", "https://other.example/v1")
