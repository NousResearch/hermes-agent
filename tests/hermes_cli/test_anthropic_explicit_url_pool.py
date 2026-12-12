"""A persisted official endpoint must not change Anthropic credential selection.

Real auth-store/pool + public runtime resolver in an isolated home; no HTTP calls.
"""
import json
from types import SimpleNamespace

import pytest

from hermes_cli import runtime_provider as rp

URL = "https://api.anthropic.com"
MODEL = "claude-opus-5-5"
POOL_KEY = "test-only-pool-credential-not-a-real-secret"
LEGACY_KEY = "test-only-legacy-credential-not-a-real-secret"


@pytest.fixture
def isolated_pool(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n  default: claude-opus-5-5\n", encoding="utf-8")
    entry = {"id": "test-key", "label": "test", "auth_type": "api_key", "priority": 0,
             "source": "manual", "access_token": POOL_KEY, "base_url": URL}
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {},
        "credential_pool": {"anthropic": [entry]}}), encoding="utf-8")
    # Only the legacy/external credential lookup is stubbed, not pool selection.
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token", lambda **kwargs: LEGACY_KEY)
    return home


@pytest.mark.parametrize("url", [URL, URL + "/", URL + "/v1", URL + "/v1/"])
def test_official_explicit_url_preserves_pool_selection(isolated_pool, url):
    ordinary = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL)
    explicit = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=url)
    assert ordinary["api_key"] == explicit["api_key"] == POOL_KEY
    assert explicit["credential_pool"].provider == "anthropic"
    assert explicit["api_mode"] == "anthropic_messages"
    assert explicit["base_url"] == url.rstrip("/")


def test_gateway_frozen_launch_uses_same_key(isolated_pool):
    from gateway.session_worker_construct import route_runtime
    policy = SimpleNamespace(request_json=json.dumps({"base_url": URL}))
    config = {"model": {"provider": "anthropic", "default": MODEL, "base_url": URL}}
    runtime, fallback = route_runtime(policy, config, MODEL, None, fallback=False)
    assert runtime["api_key"] == POOL_KEY
    assert runtime["credential_pool"].provider == "anthropic"
    assert fallback is None


def test_explicit_key_remains_authoritative(isolated_pool):
    supplied = "test-only-explicit-credential"
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL,
                                        explicit_base_url=URL, explicit_api_key=supplied)
    assert result["api_key"] == supplied
    assert not result.get("credential_pool")


@pytest.mark.parametrize("url", [
    "http://api.anthropic.com", "https://api.anthropic.com.evil.invalid",
    "https://relay.invalid/anthropic", "https://api.anthropic.com:8443",
    "https://user@api.anthropic.com", URL + "/unexpected", URL + "?query=yes",
    URL + "#fragment", "https://child.api.anthropic.com",
])
def test_other_endpoints_do_not_gain_native_pool_key(isolated_pool, url):
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=url)
    assert result["api_key"] != POOL_KEY
    assert not result.get("credential_pool")
    assert result["base_url"] == url


def test_empty_pool_preserves_legacy_fallback(isolated_pool, monkeypatch):
    monkeypatch.setattr(rp, "load_pool", lambda _: SimpleNamespace(has_credentials=lambda: False))
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert result["api_key"] == LEGACY_KEY


def test_model_cooldown_is_passed_to_pool(isolated_pool, monkeypatch):
    seen = []
    pool = rp.load_pool("anthropic")
    monkeypatch.setattr(pool, "select", lambda **kw: seen.append(kw["model"]))
    monkeypatch.setattr(rp, "load_pool", lambda _: pool)
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert seen == [MODEL]
    assert result["api_key"] == LEGACY_KEY


def test_azure_route_is_not_changed(isolated_pool, monkeypatch):
    monkeypatch.setenv("AZURE_ANTHROPIC_KEY", "test-only-azure-credential")
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL,
                                        explicit_base_url="https://resource.services.ai.azure.com/anthropic")
    assert result["api_key"] == "test-only-azure-credential"
    assert result["source"] == "azure-explicit"


def test_foreign_pool_endpoint_not_retargeted(isolated_pool):
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    store["credential_pool"]["anthropic"][0]["base_url"] = "https://relay.invalid/anthropic"
    path.write_text(json.dumps(store), encoding="utf-8")
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert result["api_key"] == LEGACY_KEY
    assert not result.get("credential_pool")


def test_mixed_pool_selects_native_and_never_rotates_to_relay(isolated_pool):
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    native = store["credential_pool"]["anthropic"][0]
    native["priority"] = 1
    relay = {**native, "id": "relay-key", "priority": 0,
             "access_token": "test-only-relay-key", "base_url": "https://relay.invalid/anthropic"}
    store["credential_pool"]["anthropic"].insert(0, relay)
    path.write_text(json.dumps(store), encoding="utf-8")
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert result["api_key"] == POOL_KEY
    pool = result["credential_pool"]
    # 1.0.2 port: the runtime keeps the store-owned pool (all rows) and scopes selection to the endpoint,
    # as recovery's endpoint veto and primary restore do; a foreign row is never chosen for this URL.
    assert {e.id for e in pool.entries()} == {"test-key", "relay-key"}
    pool.mark_exhausted_and_rotate(status_code=401, api_key_hint=POOL_KEY)
    assert pool.select(model=MODEL, endpoint_url=URL) is None
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert {e["id"] for e in saved["credential_pool"]["anthropic"]} == {"test-key", "relay-key"}
    assert next(e for e in saved["credential_pool"]["anthropic"] if e["id"] == "relay-key")["access_token"] == relay["access_token"]


def test_auto_official_url_preserves_existing_resolution(isolated_pool, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("This fixture's auto route must not invoke the Anthropic builder")
    monkeypatch.setitem(rp._EXPLICIT_RESOLVERS, "anthropic", unexpected)
    result = rp.resolve_runtime_provider(requested="auto", target_model=MODEL, explicit_base_url=URL)
    assert result["api_key"] != POOL_KEY
    assert not result.get("credential_pool")


def test_explicit_official_url_overrides_proxy_config(isolated_pool):
    (isolated_pool / "config.yaml").write_text(
        "model:\n  provider: anthropic\n  default: claude-opus-5-5\n  base_url: https://relay.invalid/anthropic\n", encoding="utf-8")
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert result["base_url"] == URL
    assert result["api_key"] == POOL_KEY


def test_oauth_pool_entry_remains_oauth(isolated_pool):
    import time
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    entry = store["credential_pool"]["anthropic"][0]
    token = "sk-ant-oat01-test-fixture-not-real"
    entry.update(auth_type="oauth", access_token=token, expires_at=time.time() + 3600)
    path.write_text(json.dumps(store), encoding="utf-8")
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert result["api_key"] == token
    assert result["credential_pool"].current().auth_type == "oauth"


def test_model_cooldown_without_fallback_raises_specific_error(isolated_pool, monkeypatch):
    pool = rp.load_pool("anthropic")
    pool.select(model=MODEL)
    pool.mark_exhausted_and_rotate(status_code=429, api_key_hint=POOL_KEY, model=MODEL)
    monkeypatch.setattr("agent.anthropic_credentials.resolve_anthropic_token",
                        lambda model=None: None if model else LEGACY_KEY)
    with pytest.raises(rp.AuthError, match="rate-limited for"):
        rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)


def test_owning_pool_scopes_selection_and_sees_peer_removal(isolated_pool):
    # restrict_base_urls was the 0.23 mechanism; the 1.0.2 port scopes select(endpoint_url=...) in the owning pool.
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    relay = {**store["credential_pool"]["anthropic"][0], "id": "relay-key", "priority": 0,
             "access_token": "test-only-relay-key", "base_url": "https://relay.invalid/anthropic"}
    store["credential_pool"]["anthropic"][0]["priority"] = 1
    store["credential_pool"]["anthropic"].insert(0, relay)
    path.write_text(json.dumps(store), encoding="utf-8")
    ordinary_ids = {e.id for e in rp.load_pool("anthropic").entries()}
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL + "/v1")
    assert result["api_key"] == POOL_KEY and result["base_url"] == URL + "/v1"
    assert result["source"] == "manual"  # the selected row's provenance, not "explicit"
    pool = result["credential_pool"]
    assert {e.id for e in pool.entries()} == ordinary_ids == {"test-key", "relay-key"}  # owning pool, no detached view
    # A peer removing the native row is seen by the owning pool: nothing serving the URL remains.
    store = json.loads(path.read_text(encoding="utf-8"))
    store["credential_pool"]["anthropic"] = [e for e in store["credential_pool"]["anthropic"] if e["id"] != "test-key"]
    path.write_text(json.dumps(store), encoding="utf-8")
    again = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert again["api_key"] == LEGACY_KEY and not again.get("credential_pool")


@pytest.mark.parametrize("launch", [URL, URL + "/v1", URL + "/v1/"])
@pytest.mark.parametrize("console_form", [URL + "/v1", URL + "/v1/", URL + "/"])
def test_priority_holds_across_both_official_forms(isolated_pool, launch, console_form):
    # A Console row recorded with the /v1 form (``hermes auth add`` stores the
    # configured URL) must outrank a lower-priority URL-less OAuth row for either official launch form.
    import time
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    console = store["credential_pool"]["anthropic"][0]
    console.update(base_url=console_form, priority=0)
    oauth = {"id": "sub-oauth", "label": "claude_code", "auth_type": "oauth", "priority": 1,
             "source": "claude_code", "access_token": "sk-ant-" + "oat01-fixture-subscription",
             "expires_at": time.time() + 3600}
    store["credential_pool"]["anthropic"].append(oauth)
    path.write_text(json.dumps(store), encoding="utf-8")
    ordinary = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL)
    explicit = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=launch)
    assert ordinary["api_key"] == explicit["api_key"] == POOL_KEY
    assert explicit["base_url"] == launch.rstrip("/")
    assert explicit["credential_pool"].current().id == "test-key"


def test_mixed_form_console_rows_keep_priority(isolated_pool):
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    bare = store["credential_pool"]["anthropic"][0]
    bare.update(priority=1)
    v1 = {**bare, "id": "v1-key", "priority": 0, "access_token": "test-only-v1-console", "base_url": URL + "/v1"}
    store["credential_pool"]["anthropic"].append(v1)
    path.write_text(json.dumps(store), encoding="utf-8")
    for launch in (URL, URL + "/v1"):
        result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=launch)
        assert result["api_key"] == "test-only-v1-console"


def _two_console_rows(home, *, strategy=None, extra=()):
    path = home / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    a = store["credential_pool"]["anthropic"][0]
    a.update(id="a-v1", priority=0, base_url=URL + "/v1", access_token="test-only-console-a")
    b = {**a, "id": "b-bare", "priority": 1, "base_url": URL, "access_token": "test-only-console-b"}
    store["credential_pool"]["anthropic"] += [b, *extra]
    path.write_text(json.dumps(store), encoding="utf-8")
    if strategy:
        (home / "config.yaml").write_text("model:\n  provider: anthropic\n  default: claude-opus-5-5\n"
                                          f"credential_pool_strategies:\n  anthropic: {strategy}\n", encoding="utf-8")
    return path


def test_round_robin_rotates_across_both_official_forms(isolated_pool):
    # Repeated explicit launches must rotate like ordinary selection.
    _two_console_rows(isolated_pool, strategy="round_robin")
    keys = [rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL + "/v1")["api_key"]
            for _ in range(4)]
    assert keys == ["test-only-console-a", "test-only-console-b"] * 2


@pytest.mark.parametrize("strategy", [None, "round_robin", "least_used"])
def test_removed_console_row_falls_to_console_sibling_not_oauth(isolated_pool, monkeypatch, strategy):
    # A held pool sees a peer remove the
    # first-ranked /v1 Console row right before the counted pick; the bare-origin Console sibling
    # (priority 1) must still outrank a surviving OAuth row (priority 2).
    import time
    oauth = {"id": "sub-oauth", "label": "subscription", "auth_type": "oauth", "priority": 2, "source": "manual",
             "access_token": "sk-ant-" + "oat01-fixture-subscription", "expires_at": time.time() + 3600}
    path = _two_console_rows(isolated_pool, strategy=strategy, extra=(oauth,))
    pool = rp.load_pool("anthropic")
    assert {e.id for e in pool.entries()} == {"a-v1", "b-bare", "sub-oauth"}  # all three survive loading
    store = json.loads(path.read_text(encoding="utf-8"))
    store["credential_pool"]["anthropic"] = [e for e in store["credential_pool"]["anthropic"] if e["id"] != "a-v1"]
    path.write_text(json.dumps(store), encoding="utf-8")
    monkeypatch.setattr(rp, "load_pool", lambda _: pool)
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL + "/v1")
    assert result["api_key"] == "test-only-console-b"
    assert result["credential_pool"] is pool
    assert {e.id for e in pool.entries()} == {"b-bare", "sub-oauth"}  # reconciliation ran; OAuth was eligible


@pytest.mark.parametrize("recorded", [URL + ":443", URL + "#fragment", URL + "/v1#x", "https://API.anthropic.com:443/v1"])
def test_recorded_url_must_be_an_exact_official_form(isolated_pool, recorded):
    # The shared normalizer folds :443 and fragments; this route does not.
    path = isolated_pool / "auth.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    store["credential_pool"]["anthropic"][0]["base_url"] = recorded
    path.write_text(json.dumps(store), encoding="utf-8")
    result = rp.resolve_runtime_provider(requested="anthropic", target_model=MODEL, explicit_base_url=URL)
    assert result["api_key"] == LEGACY_KEY and not result.get("credential_pool")
