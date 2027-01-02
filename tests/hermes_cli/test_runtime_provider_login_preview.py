"""Which stored logins a provider alias may name: the pool rows startup hydrates now, prepared in memory only."""

import hashlib
import json

import pytest

LOCAL = "http://127.0.0.1:9/local/v1"
MOVED = "http://127.0.0.1:9/moved/v1"
CODING = "https://api.z.ai/api/coding/paas/v4"
GENERIC = "https://api.z.ai/api/paas/v4"
MINIMAX_GLOBAL = "https://api.minimax.io/anthropic"
MINIMAX_CHINA = "https://api.minimaxi.com/anthropic"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    for variable in ("GLM_API_KEY", "GLM_BASE_URL", "ZAI_API_KEY", "Z_AI_API_KEY", "MINIMAX_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    from unittest.mock import Mock

    probe = Mock(return_value=None)
    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", probe)
    yield home
    probe.assert_not_called()


def test_uncached_login_preview_never_probes(home, monkeypatch):
    before = _write(home, {"model": {"provider": "zai", "default": "glm-5"}}, {})
    monkeypatch.setenv("GLM_API_KEY", "uncached-preview-key")
    assert _identity("glm", GENERIC) == ("builtin", "zai")
    assert (home / "auth.json").read_bytes() == before


def _write(home, config, store):
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (home / "auth.json").write_text(json.dumps({"version": 1, **store}), encoding="utf-8")
    return (home / "auth.json").read_bytes()


def _row(i, url, source="manual", **extra):
    return {"id": f"row-{i}", "label": f"row-{i}", "auth_type": "api_key", "source": source, "priority": i,
            "access_token": f"stored-key-{i}", "base_url": url, **extra}


def _identity(name, url, model="m"):
    from hermes_cli.runtime_provider_custom import startup_provider_identity
    return startup_provider_identity(name, url, model)


def test_a_new_environment_login_counts_before_startup_stores_it(home, monkeypatch):
    """A rotating pool picks the environment key at its inherited URL although no row is saved for it yet."""
    before = _write(home, {"model": {"provider": "zai", "default": "glm-5"},
                           "credential_pool_strategies": {"zai": "round_robin"}},
                    {"credential_pool": {"zai": [_row(0, MOVED)]}})
    monkeypatch.setenv("GLM_API_KEY", "glm-key")
    monkeypatch.setenv("GLM_BASE_URL", LOCAL)
    assert _identity("glm", LOCAL) == ("builtin", "zai")
    assert _identity("glm", MOVED) == ("builtin", "zai")
    assert (home / "auth.json").read_bytes() == before


def test_z_ai_aliases_follow_the_cached_endpoint_once_the_env_url_is_gone(home, monkeypatch):
    from hermes_cli.auth_zai_kimi import _ZAI_PROBE_ORDER
    from hermes_cli.runtime_provider import resolve_runtime_provider

    key = "glm-key"
    cached = {"base_url": CODING, "endpoint_id": "coding-global", "probe_order": _ZAI_PROBE_ORDER,
              "key_hash": hashlib.sha256(key.encode()).hexdigest()[:16]}
    before = _write(home, {"model": {"provider": "zai", "default": "glm-5"}},
                    {"providers": {"zai": {"detected_endpoint": cached}},
                     "credential_pool": {"zai": [{**_row(0, GENERIC, source="env:GLM_API_KEY"), "access_token": ""}]}})
    monkeypatch.setenv("GLM_API_KEY", key)
    assert _identity("glm", CODING) == ("builtin", "zai")
    assert _identity("glm", GENERIC) is None
    assert (home / "auth.json").read_bytes() == before
    assert resolve_runtime_provider(requested="glm", target_model="glm-5")["base_url"].rstrip("/") == CODING


CHINA = "https://open.bigmodel.cn/api/paas/v4"


def _key_hash(key):
    return hashlib.sha256(key.encode()).hexdigest()[:16]


@pytest.mark.parametrize("case, cached, saved, startup", [
    # GLM_API_KEY replaced: the trusted endpoint belongs to the old key, so the next start probes and falls back
    ("rotated key", {"base_url": CODING, "endpoint_id": "coding-global", "key_hash": _key_hash("old-glm-key")},
     CHINA, GENERIC),
    # an official GLM_BASE_URL removed with nothing cached: the saved row still holds the removed URL
    ("removed env URL", None, CHINA, GENERIC),
    # the current key's generic pick is due for a re-probe; a failed one keeps that pick
    ("expired cache", {"base_url": CHINA, "endpoint_id": "cn", "recheck_after": 1.0, "key_hash": _key_hash("glm-key")},
     CODING, CHINA),
])
def test_z_ai_aliases_follow_startups_no_probe_fallback_not_the_saved_row(home, monkeypatch, case, cached, saved, startup):
    """Where the next start probes and detection finds nothing, it uses the fallback ``_zai_cached_endpoint`` gives."""
    from unittest.mock import Mock

    from hermes_cli import auth_zai_kimi
    from hermes_cli.runtime_provider import resolve_runtime_provider

    before = _write(home, {"model": {"provider": "zai", "default": "glm-5"}},
                    {**({"providers": {"zai": {"detected_endpoint": cached}}} if cached else {}),
                     "credential_pool": {"zai": [{**_row(0, saved, source="env:GLM_API_KEY"), "access_token": ""}]}})
    monkeypatch.setenv("GLM_API_KEY", "glm-key")
    assert _identity("glm", startup) == ("builtin", "zai")
    assert {_identity("glm", url) for url in {CODING, GENERIC, CHINA} - {startup}} == {None}
    assert (home / "auth.json").read_bytes() == before

    failed_probe = Mock(return_value=None)  # the preview's no-probe guard (fixture) stays separate
    monkeypatch.setattr("hermes_cli.auth.detect_zai_endpoint", failed_probe)
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_failed_until", {})
    monkeypatch.setattr(auth_zai_kimi, "_zai_probe_outcomes", {})
    assert resolve_runtime_provider(requested="glm", target_model="glm-5")["base_url"].rstrip("/") == startup
    failed_probe.assert_called()  # startup really took its probe-and-fallback path


def _jwt(exp):
    import base64

    def part(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()
    return f"{part({'alg': 'none'})}.{part({'exp': exp, 'sub': 'u'})}.sig"


def _oauth_row(i, url, provider, *, expired):
    import time

    row = {**_row(i, url), "auth_type": "oauth"}
    if provider == "anthropic":
        return {**row, "access_token": f"sk-ant-oat01-{i}", "expires_at_ms": int((time.time() + (-3600 if expired else 86400)) * 1000)}
    return {**row, "access_token": _jwt(int(time.time()) + (-3600 if expired else 86400))}


@pytest.mark.parametrize("name, provider", [("chatgpt", "openai-codex"), ("grok-oauth", "xai-oauth"), ("claude", "anthropic")])
@pytest.mark.parametrize("expired", [True, False])
def test_an_expired_login_startup_cannot_refresh_yields_to_the_next_one(home, name, provider, expired):
    """``fill_first`` skips a due OAuth login without a refresh token, as ``_available_entries`` does, refreshing nothing."""
    from hermes_cli.runtime_provider import resolve_runtime_provider

    before = _write(home, {"model": {"provider": provider, "default": "m"}},
                    {"credential_pool": {provider: [_oauth_row(0, MOVED, provider, expired=expired),
                                                    _oauth_row(1, LOCAL, provider, expired=False)]}})
    runs_at, not_at = (LOCAL, MOVED) if expired else (MOVED, LOCAL)
    assert _identity(name, runs_at) == ("builtin", provider)
    assert _identity(name, not_at) is None
    assert (home / "auth.json").read_bytes() == before
    assert resolve_runtime_provider(requested=name, target_model="m")["base_url"].rstrip("/") == runs_at


def _minimax(home, state, *rows):
    return _write(home, {"model": {"provider": "minimax-oauth", "default": "MiniMax-M2"}},
                  {**({"providers": {"minimax-oauth": state}} if state else {}),
                   "credential_pool": {"minimax-oauth": [
                       {**_row(0, MINIMAX_GLOBAL, source="oauth"), "auth_type": "oauth"}, *rows]}})


def test_a_region_switched_sign_in_is_judged_at_its_new_endpoint(home):
    before = _minimax(home, {"access_token": "fresh-token", "inference_base_url": MINIMAX_CHINA,
                             "expires_at": "2999-01-01T00:00:00+00:00"})
    assert _identity("minimax-portal", MINIMAX_CHINA) == ("builtin", "minimax-oauth")
    assert _identity("minimax-portal", MINIMAX_GLOBAL) is None
    assert (home / "auth.json").read_bytes() == before


def test_a_removed_sign_in_leaves_the_remaining_manual_login(home):
    before = _minimax(home, None, _row(1, LOCAL))
    assert _identity("minimax-portal", LOCAL) == ("builtin", "minimax-oauth")
    assert _identity("minimax-portal", MINIMAX_GLOBAL) is None
    assert (home / "auth.json").read_bytes() == before


@pytest.mark.parametrize("bad", [12345, "http://[invalid/zen/v1"])
@pytest.mark.parametrize("strategy", ["round_robin", "fill_first"])
def test_a_malformed_stored_url_skips_that_login_only(home, bad, strategy):
    _write(home, {"model": {"provider": "zai", "default": "glm-5"}, "credential_pool_strategies": {"zai": strategy}},
           {"credential_pool": {"zai": [_row(0, bad), _row(1, MOVED)]}})
    # fill_first would start on the broken first row; the alias then falls back to the configured endpoint
    assert _identity("glm", MOVED) == (("builtin", "zai") if strategy == "round_robin" else None)


def test_an_unreadable_login_store_leaves_the_provider_names_usable(home, monkeypatch):
    """Startup goes on to the environment key there, and every delegate call asks this question."""
    (home / "auth.json").mkdir()
    monkeypatch.setenv("GLM_BASE_URL", LOCAL)
    assert _identity("glm", LOCAL, "glm-5") == ("builtin", "zai")
    assert _identity("glm", MOVED, "glm-5") is None


@pytest.mark.parametrize("name, provider, variables, runs_at, not_at", [
    ("glm", "zai", {"GLM_API_KEY": "replaced-glm-key", "GLM_BASE_URL": LOCAL}, LOCAL, MOVED),
    ("moonshot", "kimi-coding", {"KIMI_API_KEY": "sk-kimi-replaced-key"}, "https://api.kimi.com/coding/v1",
     "https://api.moonshot.ai/v1"),
])
def test_a_replaced_environment_key_revives_its_login_as_the_next_start_does(
        home, monkeypatch, name, provider, variables, runs_at, not_at):
    """A new key clears the old one's dead mark and may move the endpoint; asking must not save either."""
    from hermes_cli.runtime_provider import resolve_runtime_provider

    for variable, value in variables.items():
        monkeypatch.setenv(variable, value)
    login = {"id": "row-0", "label": "row-0", "auth_type": "api_key", "source": f"env:{next(iter(variables))}", "priority": 0,
             "base_url": MOVED, "secret_fingerprint": "sha256:0000000000000000", "last_status": "dead", "last_status_at": 4e9}
    before = _write(home, {}, {"credential_pool": {provider: [login, _row(1, MOVED)]}})
    assert _identity(name, runs_at) == ("builtin", provider)
    assert _identity(name, not_at) is None
    assert (home / "auth.json").read_bytes() == before
    assert resolve_runtime_provider(requested=name, target_model="m")["base_url"].removesuffix("/v1") == runs_at.removesuffix("/v1")
