"""Regression tests for #161820 R22 boundaries:
1. API-session hygiene auto-compression builds a real AIAgent without ``codex_native_route`` leak.
2. URL-based provider matching materializes the matched entry directly (display-name collision with
   an earlier ``transport: codex_app_server`` entry cannot hijack an HTTP entry on another URL).
3. Persisted SQLite ``/model`` override on an API_SERVER session wins over ``model_routes`` aliases
   in ``prepare_api_runtime`` (matching ``docs/user-guide/features/api-server.md`` precedence)."""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest

RELAY_A = "https://alpha-r22.example.test/v1"
RELAY_B = "https://beta-r22.example.test/v1"
KEY_ENV = "ALPHA_R22_TEST_KEY"


@pytest.fixture(autouse=True)
def _r22_key_env(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "sk-alpha-r22")


def test_api_session_hygiene_auto_compress_builds_real_agent_under_api_execution(tmp_path, monkeypatch):
    """During an active API turn (``api_execution`` set), hygiene auto-compression calls
    ``_resolve_session_agent_runtime`` -> ``_hmwa_hygiene_build_agent`` -> ``AIAgent(**_hyg_runtime)``
    without calling ``prepare_api_runtime``; ``codex_native_route`` must never leak there."""
    from gateway import run as gateway_run
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_api_turn import api_execution

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {"alpha": {"api": RELAY_A, "key_env": KEY_ENV}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_states = {}
    runner._serving_channel_config = lambda _src: None
    runner.session_store = None
    runner._session_db_pinned = None
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    source = SessionSource(platform=Platform.API_SERVER, chat_id="s-hyg", user_id="api", chat_type="dm")
    now = datetime.now(UTC)
    entry = SessionEntry("agent:main:api_server:dm:s-hyg", "s-hyg", now, now, origin=source, platform=Platform.API_SERVER)

    tok = api_execution.set({"adapter": adapter, "settings": {"route": None}, "gateway_session_key": entry.session_key, "session_id": "s-hyg"})
    try:
        hyg_model, hyg_rt = runner._resolve_session_agent_runtime(source=source, session_key=entry.session_key, user_config=cfg)
        assert "codex_native_route" not in hyg_rt
        agent, _ = asyncio.run(runner._hmwa_hygiene_build_agent(hyg_model, hyg_rt, entry))
        try:
            assert (agent.model, agent.api_mode, agent.base_url) == ("corp/gpt-5.4", "chat_completions", RELAY_A)
        finally:
            agent.release_clients()
    finally:
        api_execution.reset(tok)


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_display_name_collision_with_codex_entry_selects_http_provider_by_url(
    tmp_path, monkeypatch, openai_runtime
):
    """``providers.tenant_a`` with display ``name: beta`` and ``transport: codex_app_server`` on A
    plus HTTP ``providers.beta`` on B: an alias with exact ``base_url: B`` and its own ``api_key``
    must materialize ``providers.beta`` directly and construct an OpenAI HTTP client on B."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("BETA_R22_KEY", "sk-beta-env")
    cfg = {
        "model": {
            "provider": "custom:tenant_a", "default": "corp/gpt-5.4",
            "base_url": RELAY_A, "openai_runtime": openai_runtime,
        },
        "providers": {
            "tenant_a": {"name": "beta", "api": RELAY_A, "transport": "codex_app_server", "key_env": KEY_ENV},
            "beta": {"api": RELAY_B, "key_env": "BETA_R22_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": RELAY_B, "api_key": "sk-alias-b"})
    try:
        assert (agent.api_mode, agent.base_url, agent.api_key) == ("chat_completions", RELAY_B, "sk-alias-b")
        assert str(agent.client.base_url).rstrip("/") == RELAY_B
        assert agent.client.api_key == "sk-alias-b"
        assert type(agent.client).__name__ == "OpenAI"
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_session_restored_sqlite_model_override_wins_over_model_route_alias(
    tmp_path, monkeypatch, openai_runtime
):
    """Real SQLite SessionStore + API_SERVER: without a saved ``/model`` override an alias on
    unregistered B creates Anthropic(B) with alias key; after persisting ``/model custom:alpha``
    on A and rehydrating on a fresh runner, the same request honors the session override on A."""
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from gateway.session_api_turn import api_execution, prepare_api_runtime
    from hermes_cli.route_transport_override import route_metadata_scope
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    url_a, url_b = "https://alpha-anth-r22.example.test", "https://unreg-b-r22.example.test"
    cfg = {
        "model": {
            "provider": "custom:alpha", "default": "claude-sonnet-4",
            "base_url": url_a, "openai_runtime": openai_runtime,
        },
        "providers": {"alpha": {"api": url_a, "transport": "anthropic_messages", "key_env": KEY_ENV}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    source = SessionSource(platform=Platform.API_SERVER, chat_id="api-s1", user_id="api", chat_type="dm")
    entry = store.get_or_create_session(source)
    skey = entry.session_key
    alias_route = {"model": "claude-sonnet-4", "base_url": url_b, "api_key": "sk-alias-b"}

    def _run_turn_resolution(session_store):
        runner = GatewayRunner.__new__(GatewayRunner)
        runner._session_states = {}
        runner._serving_channel_config = lambda _src: None
        runner._service_tier = None
        runner.session_store = session_store
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"model_routes": {"claude-b": alias_route}}))
        adapter.gateway_runner = runner
        tok = api_execution.set({
            "adapter": adapter,
            "settings": {"requested_model": "claude-b", "route": {"model": "claude-sonnet-4", "base_url": url_b}},
            "gateway_session_key": skey,
            "session_id": "api-s1",
        })
        try:
            with route_metadata_scope(api_execution.get() is not None):
                model, rt = runner._resolve_session_agent_runtime(source=source, session_key=skey, user_config=cfg)
            model, rt = prepare_api_runtime(model, rt, gateway_session_key=skey, session_id="api-s1")
        finally:
            api_execution.reset(tok)
        turn = runner._resolve_turn_agent_config("hi", model, rt)
        return AIAgent(
            model=turn["model"], **turn["runtime"],
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )

    # 1. No persisted /model override -> alias wins with Anthropic(B) + alias key.
    agent_alias = _run_turn_resolution(store)
    try:
        assert (agent_alias.api_mode, agent_alias._anthropic_base_url, agent_alias.api_key) == (
            "anthropic_messages", url_b, "sk-alias-b",
        )
        assert type(agent_alias._anthropic_client).__name__ == "Anthropic" and agent_alias.client is None
    finally:
        agent_alias.release_clients()

    # 2. Persist /model custom:alpha on A into real SQLite and reopen on a fresh runner -> override wins.
    store.set_model_override(skey, {"model": "claude-sonnet-4", "provider": "custom:alpha", "base_url": url_a})
    store2 = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    assert store2.get_model_override(skey) == {"model": "claude-sonnet-4", "provider": "custom:alpha", "base_url": url_a}
    agent_override = _run_turn_resolution(store2)
    try:
        if openai_runtime == "codex_app_server":
            assert (agent_override.api_mode, agent_override._codex_model_provider_pin, agent_override.base_url) == (
                "codex_app_server", ("custom:alpha", "alpha"), url_a,
            )
        else:
            assert (agent_override.api_mode, agent_override._anthropic_base_url, agent_override.api_key) == (
                "anthropic_messages", url_a, "sk-alpha-r22",
            )
            assert type(agent_override._anthropic_client).__name__ == "Anthropic" and agent_override.client is None
    finally:
        agent_override.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_url_only_alias_uses_selected_providers_entry_over_legacy_same_url(
    tmp_path, monkeypatch, openai_runtime
):
    """When ``providers.current`` (``anthropic_messages``) and legacy ``custom_providers: [{name:
    legacy}]`` share URL U (with a populated ``custom:legacy`` pool), a URL-only alias targeting
    U without ``api_key`` must resolve ``current``'s own key/pool — never ``legacy``'s."""
    from agent.credential_pool import PooledCredential
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("CURRENT_U_KEY", "sk-current-account")
    shared_u = "https://shared-u-r23.example.test"
    cfg = {
        "model": {
            "provider": "custom:alpha", "default": "claude-sonnet-4",
            "base_url": RELAY_A, "openai_runtime": openai_runtime,
        },
        "providers": {
            "alpha": {"api": RELAY_A, "key_env": KEY_ENV},
            "current": {"api": shared_u, "transport": "anthropic_messages", "key_env": "CURRENT_U_KEY"},
        },
        "custom_providers": [
            {"name": "legacy", "base_url": shared_u, "api_key": "sk-legacy-account"},
        ],
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:legacy", [
        PooledCredential(
            provider="custom:legacy", id="l0", label="legacy-0", source="manual",
            auth_type="api_key", access_token="sk-legacy-pool", priority=0, base_url=shared_u,
        ).to_dict(),
    ])

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    # 1. providers.current has key_env and no pool of its own -> must NOT borrow custom:legacy pool.
    agent_env = adapter._create_agent(route={"base_url": shared_u})
    try:
        assert (agent_env.provider, agent_env.requested_provider, agent_env.api_mode) == (
            "custom", "custom:current", "anthropic_messages",
        )
        assert (agent_env._anthropic_base_url, agent_env.api_key, agent_env._anthropic_client.api_key) == (
            shared_u, "sk-current-account", "sk-current-account",
        )
        assert agent_env._credential_pool is None
    finally:
        agent_env.release_clients()

    # 2. providers.current has its own pool -> picks current's pool, never custom:legacy's.
    write_credential_pool("current", [
        PooledCredential(
            provider="current", id="c0", label="current-0", source="manual",
            auth_type="api_key", access_token="sk-current-pool", priority=0, base_url=shared_u,
        ).to_dict(),
    ])
    agent_pool = adapter._create_agent(route={"base_url": shared_u})
    try:
        assert (agent_pool.requested_provider, agent_pool.api_mode, agent_pool.api_key) == (
            "custom:current", "anthropic_messages", "sk-current-pool",
        )
        assert agent_pool._credential_pool is not None and agent_pool._credential_pool.provider == "current"
    finally:
        agent_pool.release_clients()


def test_api_session_unavailable_sqlite_model_override_preserves_fallback_runtime(tmp_path, monkeypatch):
    """When an API_SERVER session has a persisted SQLite ``/model openai-codex`` whose auth is
    unavailable, ``_resolve_session_agent_runtime`` falls back to default ``custom:alpha`` on A
    with a notice, and ``prepare_api_runtime`` must preserve that complete fallback (never
    overlaying ``gpt-5.4`` / ``openai-codex`` onto ``alpha``'s HTTP endpoint and key)."""
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from gateway.session_api_turn import api_execution, prepare_api_runtime
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import AuthError
    from hermes_cli.route_transport_override import route_metadata_scope
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setattr(
        rp,
        "resolve_codex_runtime_credentials",
        lambda: (_ for _ in ()).throw(AuthError("codex oauth missing", provider="openai-codex")),
    )
    cfg = {
        "model": {"provider": "custom:alpha", "default": "default-model", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {"alpha": {"api": RELAY_A, "key_env": KEY_ENV}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    source = SessionSource(platform=Platform.API_SERVER, chat_id="api-fb", user_id="api", chat_type="dm")
    skey = store.get_or_create_session(source).session_key
    store.set_model_override(skey, {"model": "gpt-5.4", "provider": "openai-codex"})

    store2 = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_states = {}
    runner._serving_channel_config = lambda _src: None
    runner._service_tier = None
    runner.session_store = store2
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.gateway_runner = runner
    tok = api_execution.set({
        "adapter": adapter, "settings": {"route": None},
        "gateway_session_key": skey, "session_id": "api-fb",
    })
    try:
        with route_metadata_scope(api_execution.get() is not None):
            model, rt = runner._resolve_session_agent_runtime(source=source, session_key=skey, user_config=cfg)
        from agent.primary_auth_fallback import take_pending_fallback
        assert take_pending_fallback()[0]
        model, rt = prepare_api_runtime(model, rt, gateway_session_key=skey, session_id="api-fb")
    finally:
        api_execution.reset(tok)

    turn = runner._resolve_turn_agent_config("hi", model, rt)
    agent = AIAgent(
        model=turn["model"], **turn["runtime"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent.model, agent.provider, agent.requested_provider, agent.api_mode, agent.base_url, agent.api_key) == (
            "default-model", "custom", "custom:alpha", "chat_completions", RELAY_A, "sk-alpha-r22",
        )
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_two_providers_same_display_name_different_urls_never_leak_key_a_to_b(
    tmp_path, monkeypatch, openai_runtime
):
    """(P1) Two ``providers:`` entries sharing display ``name: beta`` on different URLs A and B:
    a URL-only route targeting B must never load/seed legacy pool ``custom:beta`` from tenant_a
    and leak tenant_a's secret to B."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("TENANT_A_R24_KEY", "sk-tenant-a-secret-only")
    monkeypatch.setenv("TENANT_B_R24_KEY", "sk-tenant-b-secret-only")
    cfg = {
        "model": {
            "provider": "custom:tenant_a", "default": "corp/gpt-5.4",
            "base_url": RELAY_A, "openai_runtime": openai_runtime,
        },
        "providers": {
            "tenant_a": {"name": "beta", "api": RELAY_A, "api_key": "sk-tenant-a-secret-only"},
            "tenant_b": {"name": "beta", "api": RELAY_B, "key_env": "TENANT_B_R24_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": RELAY_B})
    try:
        assert (agent.provider, agent.requested_provider, agent.api_mode, agent.base_url) == (
            "custom", "custom:tenant_b", "chat_completions", RELAY_B,
        )
        assert (agent.api_key, agent.client.api_key) == ("sk-tenant-b-secret-only", "sk-tenant-b-secret-only")
    finally:
        agent.release_clients()


@pytest.mark.parametrize("env_field", ["keyEnv", "apiKeyEnv"])
def test_api_server_url_only_alias_preserves_camel_case_key_env_and_legacy_key_cmd(
    tmp_path, monkeypatch, env_field
):
    """(P2 #1) ``providers.beta`` using camelCase ``keyEnv``/``apiKeyEnv`` AND legacy
    ``custom_providers`` using ``key_cmd`` must preserve their credentials on URL-only routes
    instead of falling back to ``no-key-required``."""
    import sys
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("CAMEL_BETA_KEY", "sk-camel-beta-key")
    helper = tmp_path / "mint_legacy.py"
    helper.write_text("print('sk-legacy-cmd-token')\n", encoding="utf-8")
    legacy_url = "https://legacy-cmd-r24.example.test/v1"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {
            "alpha": {"api": RELAY_A, "key_env": KEY_ENV},
            "beta": {"api": RELAY_B, env_field: "CAMEL_BETA_KEY"},
        },
        "custom_providers": [
            {"name": "legacy-cmd", "base_url": legacy_url, "key_cmd": f'"{sys.executable}" "{helper}"'},
        ],
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent_camel = adapter._create_agent(route={"base_url": RELAY_B})
    try:
        assert (agent_camel.base_url, agent_camel.api_key, agent_camel.client.api_key) == (
            RELAY_B, "sk-camel-beta-key", "sk-camel-beta-key",
        )
    finally:
        agent_camel.release_clients()

    agent_cmd = adapter._create_agent(route={"base_url": legacy_url})
    try:
        assert agent_cmd.base_url == legacy_url
        assert callable(agent_cmd.api_key)
        assert agent_cmd.api_key() == "sk-legacy-cmd-token"
    finally:
        agent_cmd.release_clients()


def test_api_session_resolved_sqlite_model_override_does_not_burn_round_robin_pool(tmp_path, monkeypatch):
    """(P2 #2) Across 3 API turns on a session with an already-resolved SQLite ``/model custom:beta``
    override backed by a 2-key ``round_robin`` pool, ``prepare_api_runtime`` must NOT re-resolve the
    provider and burn extra pool selections: all 3 turns stay on k0, counts stay ``[1, 0]``, and the
    next new session gets k1."""
    from agent.credential_pool import PooledCredential, load_pool
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from gateway.session_api_turn import api_execution, prepare_api_runtime
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.route_transport_override import route_metadata_scope

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {
            "alpha": {"api": RELAY_A, "key_env": KEY_ENV},
            "beta": {"api": RELAY_B},
        },
        "credential_pool_strategies": {"beta": "round_robin"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("beta", [
        PooledCredential(
            provider="beta", id="k0", label="k0", source="manual",
            auth_type="api_key", access_token="sk-rr-k0", priority=0, base_url=RELAY_B,
        ).to_dict(),
        PooledCredential(
            provider="beta", id="k1", label="k1", source="manual",
            auth_type="api_key", access_token="sk-rr-k1", priority=1, base_url=RELAY_B,
        ).to_dict(),
    ])

    store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    src1 = SessionSource(platform=Platform.API_SERVER, chat_id="rr-s1", user_id="api", chat_type="dm")
    skey1 = store.get_or_create_session(src1).session_key
    store.set_model_override(skey1, {"model": "beta/gpt-5.4", "provider": "custom:beta", "base_url": RELAY_B})

    store2 = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_states = {}
    runner._serving_channel_config = lambda _src: None
    runner._service_tier = None
    runner.session_store = store2
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.gateway_runner = runner

    keys_seen = []
    for _ in range(3):
        tok = api_execution.set({
            "adapter": adapter, "settings": {"route": None},
            "gateway_session_key": skey1, "session_id": "rr-s1",
        })
        try:
            with route_metadata_scope(api_execution.get() is not None):
                model, rt = runner._resolve_session_agent_runtime(source=src1, session_key=skey1, user_config=cfg)
            model, rt = prepare_api_runtime(model, rt, gateway_session_key=skey1, session_id="rr-s1")
        finally:
            api_execution.reset(tok)
        keys_seen.append(rt["api_key"])

    assert keys_seen == ["sk-rr-k0", "sk-rr-k0", "sk-rr-k0"]
    pool = load_pool("beta")
    assert pool is not None
    assert {e.id: e.request_count for e in pool.entries()} == {"k0": 1, "k1": 0}

    # Next fresh session picks k1.
    src2 = SessionSource(platform=Platform.API_SERVER, chat_id="rr-s2", user_id="api", chat_type="dm")
    skey2 = store2.get_or_create_session(src2).session_key
    store2.set_model_override(skey2, {"model": "beta/gpt-5.4", "provider": "custom:beta", "base_url": RELAY_B})
    tok2 = api_execution.set({
        "adapter": adapter, "settings": {"route": None},
        "gateway_session_key": skey2, "session_id": "rr-s2",
    })
    try:
        with route_metadata_scope(api_execution.get() is not None):
            _, rt2 = runner._resolve_session_agent_runtime(source=src2, session_key=skey2, user_config=cfg)
        _, rt2 = prepare_api_runtime("beta/gpt-5.4", rt2, gateway_session_key=skey2, session_id="rr-s2")
    finally:
        api_execution.reset(tok2)
    assert rt2["api_key"] == "sk-rr-k1"


def test_resolve_runtime_provider_keeps_manual_legacy_pool_row_on_ambiguous_display_name(tmp_path, monkeypatch):
    """(P2 R25) Two ``providers:`` entries sharing display ``name: Shared`` on different URLs A
    and B, plus one saved manual row in ``custom:shared`` bound to B: ordinary
    ``resolve_runtime_provider('custom:two')`` (``openai_runtime=auto``, no ``model_routes``) must
    still select that manual row and its pool, while never seeding or leaking ``one``'s inline key."""
    from agent.credential_pool import PooledCredential
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:one", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {
            "one": {"name": "Shared", "api": RELAY_A, "api_key": "sk-one-inline-secret"},
            "two": {"name": "Shared", "api": RELAY_B},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-b", label="manual-b", source="manual",
            auth_type="api_key", access_token="sk-manual-b-only", priority=0, base_url=RELAY_B,
        ).to_dict(),
    ])

    rt_two = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert rt_two["base_url"] == RELAY_B
    assert rt_two["api_key"] == "sk-manual-b-only"
    assert rt_two["credential_pool"] is not None
    assert [e.access_token for e in rt_two["credential_pool"].entries()] == ["sk-manual-b-only"]

    rt_one = rp.resolve_runtime_provider(requested="custom:one", target_model="corp/gpt-5.4")
    assert rt_one["base_url"] == RELAY_A
    assert rt_one["api_key"] == "sk-one-inline-secret"
    assert rt_one.get("credential_pool") is None


def test_shared_custom_pool_enforces_exact_tenant_path_and_never_binds_unrecorded_rows(tmp_path, monkeypatch):
    """(R26 #1) Two ``providers:`` entries sharing display ``name: Shared`` on the SAME origin
    with different tenant paths: (a) a manual row recorded for tenant A must be rejected before
    ``select()`` for tenant B (matching rotation's ``pool_entry_serves_endpoint``), and (b) an
    unrecorded manual row (empty ``base_url``) must neither be selected nor stamped with the
    first caller's address."""
    from agent.credential_pool import PooledCredential
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import read_credential_pool, write_credential_pool

    tenant_a = "https://proxy.example.test/tenant-a/v1"
    tenant_b = "https://proxy.example.test/tenant-b/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:one", "default": "corp/gpt-5.4", "base_url": tenant_a, "openai_runtime": "auto"},
        "providers": {
            "one": {"name": "Shared", "api": tenant_a},
            "two": {"name": "Shared", "api": tenant_b},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-a", label="manual-a", source="manual",
            auth_type="api_key", access_token="sk-tenant-a-manual", priority=0, base_url=tenant_a,
        ).to_dict(),
        PooledCredential(
            provider="custom:shared", id="m-unbound", label="manual-unbound", source="manual",
            auth_type="api_key", access_token="sk-unbound-manual", priority=1, base_url="",
        ).to_dict(),
    ])

    rt_two = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert rt_two["base_url"] == tenant_b
    assert rt_two["api_key"] == "no-key-required"
    assert rt_two.get("credential_pool") is None
    raw_after_two = {row["id"]: row for row in read_credential_pool("custom:shared")}
    assert raw_after_two["m-a"].get("request_count", 0) == 0
    assert not (raw_after_two["m-unbound"].get("base_url") or "")

    rt_one = rp.resolve_runtime_provider(requested="custom:one", target_model="corp/gpt-5.4")
    assert rt_one["base_url"] == tenant_a
    assert rt_one["api_key"] == "sk-tenant-a-manual"
    assert [e.id for e in rt_one["credential_pool"].entries()] == ["m-a"]
    raw_after_one = {row["id"]: row for row in read_credential_pool("custom:shared")}
    assert not (raw_after_one["m-unbound"].get("base_url") or "")


def test_pre_dedup_collision_providers_and_legacy_same_name_url_model_never_autoseeds_legacy(tmp_path, monkeypatch):
    """(R26 #2) When ``providers.current`` (``anthropic_messages``) and legacy ``custom_providers``
    (``chat_completions``, no ``provider_key``) share identical ``name``, ``base_url``, and
    ``model``, ``get_compatible_custom_providers`` collapses them to legacy — auto-seeding must
    check ambiguity pre-dedup and never seed legacy's key into ``custom:current``."""
    from agent.credential_pool import _get_custom_provider_config, load_pool
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("CURRENT_PRE_DEDUP_KEY", "sk-current-key-only")
    shared_url = "https://same-dedup-r26.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:current", "default": "claude-sonnet-4-6",
            "base_url": shared_url, "openai_runtime": "auto",
        },
        "providers": {
            "current": {
                "name": "current", "api": shared_url, "model": "claude-sonnet-4-6",
                "transport": "anthropic_messages", "key_env": "CURRENT_PRE_DEDUP_KEY",
            },
        },
        "custom_providers": [
            {
                "name": "current", "base_url": shared_url, "model": "claude-sonnet-4-6",
                "api_key": "sk-legacy-only-secret",
            },
        ],
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    assert _get_custom_provider_config("custom:current") is None
    assert load_pool("custom:current").entries() == []

    rt = rp.resolve_runtime_provider(requested="custom:current", target_model="claude-sonnet-4-6")
    assert (rt["api_mode"], rt["api_key"]) == ("anthropic_messages", "sk-current-key-only")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": shared_url})
    try:
        assert (agent.api_mode, agent.api_key) == ("anthropic_messages", "sk-current-key-only")
        assert agent._anthropic_client is not None
        assert agent._anthropic_client.api_key == "sk-current-key-only"
    finally:
        agent.release_clients()


def test_api_server_create_agent_persisted_and_inmemory_acp_override_preserves_command_and_args(tmp_path, monkeypatch):
    """(R26 #3) Direct ``APIServerAdapter._create_agent`` with a persisted SQLite ``/model``
    override (and an in-memory ``/model`` override without ``command``) for an ACP
    ``external_process`` provider must pass the resolved absolute ``command`` and ``args`` to
    the real ``ACPClient`` even when the binary lives in ``~/.local/bin`` off ``PATH``."""
    from agent.acp_client import ACPClient
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from tests.fakes.providers.fake_acp_agent import (
        ARGS_ENV_VAR, COMMAND_ENV_VAR, LAUNCHER_NAME, PLACEHOLDER_MODEL, PROVIDER,
        install_provider_plugin,
    )

    user_home = tmp_path / "user-home"
    local_bin = user_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    fake_bin = local_bin / LAUNCHER_NAME
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    home = tmp_path / "hermes-home"
    home.mkdir()
    install_provider_plugin(home)
    # Binary is only in ~/.local/bin (NOT on PATH, FAKE_ACP_COMMAND unset) so ACPClient only gets
    # the absolute path when runtime resolution's command/args survive override hydration/apply.
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv(COMMAND_ENV_VAR, raising=False)
    monkeypatch.setenv(ARGS_ENV_VAR, "--acp --stdio --custom-flag")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {"alpha": {"api": RELAY_A, "key_env": KEY_ENV}},
    }
    monkeypatch.setenv(KEY_ENV, "sk-alpha-r26")
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    src1 = SessionSource(platform=Platform.API_SERVER, chat_id="acp-s1", user_id="api", chat_type="dm")
    skey1 = store.get_or_create_session(src1).session_key
    store.set_model_override(skey1, {"model": PLACEHOLDER_MODEL, "provider": PROVIDER, "base_url": f"acp://{PROVIDER}"})

    store2 = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_states = {}
    runner._serving_channel_config = lambda _src: None
    runner._service_tier = None
    runner.session_store = store2
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.gateway_runner = runner

    agent1 = adapter._create_agent(gateway_session_key=skey1, session_id="acp-s1")
    try:
        assert isinstance(agent1.client, ACPClient)
        assert agent1.client._acp_command == str(fake_bin)
        assert agent1.client._acp_args == ["--acp", "--stdio", "--custom-flag"]
    finally:
        agent1.release_clients()

    # In-memory /model override (lacking command/args) must also resolve command/args.
    skey2 = "agent:main:api_server:dm:acp-s2"
    runner._session_model_overrides[skey2] = {
        "model": PLACEHOLDER_MODEL, "provider": PROVIDER, "requested_provider": PROVIDER,
        "api_key": PROVIDER, "base_url": f"acp://{PROVIDER}", "api_mode": "chat_completions",
    }
    agent2 = adapter._create_agent(gateway_session_key=skey2, session_id="acp-s2")
    try:
        assert isinstance(agent2.client, ACPClient)
        assert agent2.client._acp_command == str(fake_bin)
        assert agent2.client._acp_args == ["--acp", "--stdio", "--custom-flag"]
    finally:
        agent2.release_clients()


def test_pool_owner_count_tracks_candidate_keys_and_collapses_literal_legacy_duplicates(tmp_path, monkeypatch):
    """(R27 #1) (a) ``providers['custom:corp'].name='First'`` + ``providers.second.name='Corp'``
    both claim ``custom:corp`` in ``_pool_keys_for_custom_entry`` and must block auto-seeding of
    ``custom:corp``; (b) two literal duplicate legacy ``custom_providers`` entries stay a single
    owner so an existing unrecorded manual row still binds and resolves."""
    from agent.credential_pool import PooledCredential, _get_custom_provider_config, load_pool
    from agent.custom_entry_pool import custom_pool_is_shared
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool

    # (a) providers["custom:corp"] (name="First") collides with providers.second (name="Corp").
    home_a = tmp_path / "home-a"
    home_a.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    cfg_a = {
        "model": {"provider": "custom:corp", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {
            "custom:corp": {"name": "First", "api": RELAY_A},
            "second": {"name": "Corp", "api": RELAY_B, "api_key": "sk-second-inline-secret"},
        },
    }
    (home_a / "config.yaml").write_text(json.dumps(cfg_a), encoding="utf-8")
    assert custom_pool_is_shared("custom:corp") is True
    assert _get_custom_provider_config("custom:corp") is None
    assert load_pool("custom:corp").entries() == []

    # (b) Two literal identical legacy custom_providers entries remain one owner.
    home_b = tmp_path / "home-b"
    home_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    dup = {"name": "Corp", "base_url": RELAY_A}
    cfg_b = {
        "model": {"provider": "custom:corp", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "custom_providers": [dict(dup), dict(dup)],
    }
    (home_b / "config.yaml").write_text(json.dumps(cfg_b), encoding="utf-8")
    write_credential_pool("custom:corp", [
        PooledCredential(
            provider="custom:corp", id="m-legacy", label="legacy-unbound", source="manual",
            auth_type="api_key", access_token="sk-legacy-unbound-ok", priority=0, base_url="",
        ).to_dict(),
    ])
    assert custom_pool_is_shared("custom:corp") is False
    rt = rp.resolve_runtime_provider(requested="custom:corp", target_model="corp/gpt-5.4")
    assert rt["api_key"] == "sk-legacy-unbound-ok"
    assert rt["credential_pool"] is not None


def test_private_opencode_go_chat_completions_rejects_v1_manual_row_before_select(tmp_path, monkeypatch):
    """(R27 #2) On a private ``opencode-go`` proxy with two shared-name entries on ``/tenant`` and
    ``/tenant/v1``, a ``chat_completions`` model at ``/tenant`` must reject a manual row bound to
    ``/tenant/v1`` BEFORE ``select()`` (matching rotation's ``pool_entry_serves_endpoint``), while
    an ``anthropic_messages`` model at ``/tenant`` accepts it (matching rotation too)."""
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import pool_entry_serves_endpoint
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import read_credential_pool, write_credential_pool

    tenant_bare = "https://proxy.example.test/tenant"
    tenant_v1 = "https://proxy.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:one", "default": "glm-5", "base_url": tenant_bare, "openai_runtime": "auto"},
        "providers": {
            "one": {"name": "opencode-go", "api": tenant_bare},
            "two": {"name": "opencode-go", "api": tenant_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    row = PooledCredential(
        provider="custom:opencode-go", id="m-v1", label="manual-v1", source="manual",
        auth_type="api_key", access_token="sk-v1-only", priority=0, base_url=tenant_v1,
    )
    write_credential_pool("custom:opencode-go", [row.to_dict()])

    # chat_completions: rotation rejects /tenant/v1 on /tenant -> initial selection must reject too.
    assert pool_entry_serves_endpoint(row, tenant_bare, api_mode="chat_completions") is False
    rt_chat = rp.resolve_runtime_provider(requested="custom:one", target_model="glm-5")
    assert rt_chat["api_mode"] == "chat_completions"
    assert rt_chat["base_url"] == tenant_bare
    assert rt_chat["api_key"] == "no-key-required"
    assert rt_chat.get("credential_pool") is None
    assert read_credential_pool("custom:opencode-go")[0].get("request_count", 0) == 0

    # anthropic_messages: rotation accepts /tenant/v1 on /tenant -> initial selection accepts too.
    assert pool_entry_serves_endpoint(row, tenant_bare, api_mode="anthropic_messages") is True
    rt_anth = rp.resolve_runtime_provider(requested="custom:one", target_model="minimax-m2.5")
    assert rt_anth["api_mode"] == "anthropic_messages"
    assert rt_anth["base_url"] == tenant_bare
    assert rt_anth["api_key"] == "sk-v1-only"
    assert rt_anth["credential_pool"] is not None


def test_acp_round_robin_switch_model_first_turn_keeps_login_0_and_absolute_command(tmp_path, monkeypatch):
    """(R27 #3) For an ACP ``external_process`` provider with ``round_robin`` credential pool,
    ``switch_model`` selects ``login-0``. On the first turn (both ``_resolve_session_agent_runtime``
    and direct ``APIServerAdapter._create_agent``), restoring missing ``command``/``args`` must
    keep ``login-0`` without rotating the pool to ``login-1``."""
    from agent.acp_client import ACPClient
    from agent.credential_pool import PooledCredential, load_pool
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.model_switch import switch_model
    from tests.fakes.providers.fake_acp_agent import (
        ARGS_ENV_VAR, COMMAND_ENV_VAR, LAUNCHER_NAME, PLACEHOLDER_MODEL, PROVIDER,
        install_provider_plugin,
    )

    user_home = tmp_path / "user-home"
    local_bin = user_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    fake_bin = local_bin / LAUNCHER_NAME
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    home = tmp_path / "hermes-home"
    home.mkdir()
    install_provider_plugin(home)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv(COMMAND_ENV_VAR, raising=False)
    monkeypatch.setenv(ARGS_ENV_VAR, "--acp --stdio --rr-flag")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv(KEY_ENV, "sk-alpha-r27")
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": RELAY_A, "openai_runtime": "auto"},
        "providers": {"alpha": {"api": RELAY_A, "key_env": KEY_ENV}},
        "credential_pool_strategies": {PROVIDER: "round_robin"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool(PROVIDER, [
        PooledCredential(
            provider=PROVIDER, id="l0", label="login-0", source="manual",
            auth_type="api_key", access_token="login-0", priority=0, base_url=f"acp://{PROVIDER}",
        ).to_dict(),
        PooledCredential(
            provider=PROVIDER, id="l1", label="login-1", source="manual",
            auth_type="api_key", access_token="login-1", priority=1, base_url=f"acp://{PROVIDER}",
        ).to_dict(),
    ])

    sw = switch_model(
        PLACEHOLDER_MODEL, current_provider="custom:alpha", current_model="corp/gpt-5.4",
        explicit_provider=PROVIDER,
    )
    assert sw.success and sw.api_key == "login-0"
    counts_after_switch = {e.id: e.request_count for e in load_pool(PROVIDER).entries()}

    store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
    src = SessionSource(platform=Platform.API_SERVER, chat_id="acp-rr-1", user_id="api", chat_type="dm")
    skey = store.get_or_create_session(src).session_key
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_states = {}
    runner._serving_channel_config = lambda _src: None
    runner._service_tier = None
    runner.session_store = store
    # Exact shape written by gateway/slash_commands_model.py:253 (no command/args).
    runner._session_model_overrides[skey] = {
        "model": sw.new_model, "provider": sw.target_provider, "requested_provider": sw.target_provider,
        "api_key": sw.api_key, "base_url": sw.base_url, "api_mode": sw.api_mode,
        "owns_credentials": sw.alias_endpoint_applied,
        "request_overrides": dict(sw.request_overrides or {}),
        "capabilities": dict(sw.runtime_capabilities or {}),
    }

    # Direct APIServerAdapter._create_agent keeps login-0 AND restores absolute command/args
    # without burning an extra round_robin selection.
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.gateway_runner = runner
    agent = adapter._create_agent(gateway_session_key=skey, session_id="acp-rr-1")
    try:
        assert isinstance(agent.client, ACPClient)
        assert agent.api_key == "login-0"
        assert agent.client.api_key == "login-0"
        assert agent.client._acp_command == str(fake_bin)
        assert agent.client._acp_args == ["--acp", "--stdio", "--rr-flag"]
        assert agent._credential_pool is not None and agent._credential_pool.provider == PROVIDER
    finally:
        agent.release_clients()
    assert {e.id: e.request_count for e in load_pool(PROVIDER).entries()} == counts_after_switch

    # Gateway _resolve_session_agent_runtime + prepare_api_runtime also keep login-0 and restore command/args.
    from gateway.session_api_turn import api_execution, prepare_api_runtime
    from hermes_cli.route_transport_override import route_metadata_scope
    tok = api_execution.set({
        "adapter": adapter, "settings": {"route": None},
        "gateway_session_key": skey, "session_id": "acp-rr-1",
    })
    try:
        with route_metadata_scope(True):
            model, rt = runner._resolve_session_agent_runtime(source=src, session_key=skey, user_config=cfg)
        model, rt = prepare_api_runtime(model, rt, gateway_session_key=skey, session_id="acp-rr-1")
    finally:
        api_execution.reset(tok)
    assert model == PLACEHOLDER_MODEL
    assert rt["api_key"] == "login-0"
    assert rt["command"] == str(fake_bin)
    assert rt["args"] == ["--acp", "--stdio", "--rr-flag"]


def test_shared_pool_opencode_go_private_selected_owner_family_matches_declared_v1_for_claude(tmp_path, monkeypatch):
    """(R28 #1) ``providers['opencode-go-private']`` with ``name='Shared'`` and a manual row in
    shared ``custom:shared`` recorded at declared ``/tenant/v1``: Claude (``anthropic_messages``)
    on wire ``/tenant`` must select that row and agree with rotation checks."""
    from agent.credential_pool import (
        PooledCredential, credential_pool_entry_serves_endpoint, credential_pool_matches_provider,
    )
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool

    tenant_bare = "https://proxy-r28-1.example.test/tenant"
    tenant_v1 = "https://proxy-r28-1.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:opencode-go-private", "default": "minimax-m2.5", "base_url": tenant_v1, "openai_runtime": "auto"},
        "providers": {
            "other": {"name": "Shared", "api": RELAY_B},
            "opencode-go-private": {"name": "Shared", "api": tenant_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    row = PooledCredential(
        provider="custom:shared", id="m-oc-v1", label="oc-v1", source="manual",
        auth_type="api_key", access_token="sk-shared-oc-v1", priority=0, base_url=tenant_v1,
    )
    write_credential_pool("custom:shared", [row.to_dict()])

    rt = rp.resolve_runtime_provider(requested="custom:opencode-go-private", target_model="minimax-m2.5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", tenant_bare, "sk-shared-oc-v1")
    assert rt["credential_pool"] is not None
    assert credential_pool_matches_provider(
        rt["credential_pool"], "custom", base_url=tenant_bare, api_mode="anthropic_messages",
    ) is True
    assert credential_pool_entry_serves_endpoint(
        row, tenant_bare, api_mode="anthropic_messages", provider_name="custom:opencode-go-private",
    ) is True


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_leaving_codex_url_alias_private_opencode_wire_url_row_matches_auto_parity(tmp_path, monkeypatch, openai_runtime):
    """(R28 #2) Leaving ``codex_app_server`` via a URL-only alias onto a private OpenCode entry
    declared at ``/tenant/v1`` with a manual row recorded at wire URL ``/tenant`` must select
    that row and build the Anthropic client identically in ``auto`` and ``codex_app_server``."""
    from agent.credential_pool import PooledCredential
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_cli.auth import write_credential_pool

    tenant_bare = "https://proxy-r28-2.example.test/tenant"
    tenant_v1 = "https://proxy-r28-2.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv(KEY_ENV, "sk-alpha-r28")
    cfg = {
        "model": {
            "provider": "custom:alpha", "default": "minimax-m2.5",
            "base_url": RELAY_A, "openai_runtime": openai_runtime,
        },
        "providers": {
            "alpha": {"api": RELAY_A, "key_env": KEY_ENV},
            "other": {"name": "Shared", "api": RELAY_B},
            "opencode-go-private": {"name": "Shared", "api": tenant_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-wire", label="wire-only", source="manual",
            auth_type="api_key", access_token="sk-wire-tenant-only", priority=0, base_url=tenant_bare,
        ).to_dict(),
    ])

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": tenant_v1})
    try:
        assert (agent.api_mode, agent.base_url, agent.api_key) == ("anthropic_messages", tenant_bare, "sk-wire-tenant-only")
        assert agent._anthropic_client is not None
        assert agent._anthropic_client.api_key == "sk-wire-tenant-only"
        assert agent._credential_pool is not None
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_opencode_display_name_provider_beta_matches_between_named_and_url_only_routes(tmp_path, monkeypatch, openai_runtime):
    """(R28 #3) ``providers.beta`` with display ``name='opencode-go'`` at ``/tenant/v1``: both
    named resolution and a URL-only API route must derive ``anthropic_messages`` + ``/tenant``
    for Anthropic-routed OpenCode models."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_cli import runtime_provider as rp

    tenant_bare = "https://proxy-r28-3.example.test/tenant"
    tenant_v1 = "https://proxy-r28-3.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv(KEY_ENV, "sk-alpha-r28")
    monkeypatch.setenv("BETA_OC_KEY", "sk-beta-oc-only")
    cfg = {
        "model": {
            "provider": "custom:alpha", "default": "minimax-m2.5",
            "base_url": RELAY_A, "openai_runtime": openai_runtime,
        },
        "providers": {
            "alpha": {"api": RELAY_A, "key_env": KEY_ENV},
            "beta": {"name": "opencode-go", "api": tenant_v1, "key_env": "BETA_OC_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    rt_named = rp.resolve_runtime_provider(requested="custom:beta", target_model="minimax-m2.5")
    if openai_runtime == "auto":
        assert (rt_named["api_mode"], rt_named["base_url"]) == ("anthropic_messages", tenant_bare)

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": tenant_v1})
    try:
        assert (agent.api_mode, agent.base_url, agent.api_key) == ("anthropic_messages", tenant_bare, "sk-beta-oc-only")
        assert agent._anthropic_client is not None
        assert agent._anthropic_client.api_key == "sk-beta-oc-only"
    finally:
        agent.release_clients()


def test_shared_pool_never_seeds_or_serves_model_config_across_owners(tmp_path, monkeypatch):
    """(R28 #4) A shared ``custom:<name>`` pool (>1 distinct owner) must never auto-seed
    ``model.api_key`` (``source='model_config'``) and must reject stale ``model_config`` rows."""
    from agent.credential_pool import PooledCredential, load_pool
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom", "default": "corp/gpt-5.4", "base_url": RELAY_A, "api_key": "sk-model-a-only"},
        "providers": {
            "one": {"name": "Shared", "api": RELAY_A},
            "two": {"name": "Shared", "api": RELAY_B},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    assert load_pool("custom:shared").entries() == []

    # Even a pre-existing stale model_config row on disk must not serve in a shared pool.
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="mc-b", label="model_config", source="model_config",
            auth_type="api_key", access_token="sk-stale-mc-b", priority=0, base_url=RELAY_B,
        ).to_dict(),
    ])
    rt_two = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert rt_two["api_key"] == "no-key-required"
    assert rt_two.get("credential_pool") is None


def test_auth_add_refuses_ambiguous_shared_custom_pool_with_durable_slug_hint(tmp_path, monkeypatch):
    """(R28 #5) ``hermes auth add custom:shared`` when two ``providers:`` share ``name='Shared'``
    must refuse instead of printing Added and persisting an unreachable unbound row."""
    from types import SimpleNamespace
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_commands import auth_add_command

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:one", "default": "corp/gpt-5.4", "base_url": RELAY_A},
        "providers": {
            "one": {"name": "Shared", "api": RELAY_A},
            "two": {"name": "Shared", "api": RELAY_B},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        auth_add_command(SimpleNamespace(provider="custom:shared", api_key="sk-ambiguous", label="x", auth_type="api-key"))
    msg = str(excinfo.value)
    assert "one" in msg and "two" in msg
    assert read_credential_pool("custom:shared") == []


def test_auth_add_durable_slug_does_not_migrate_shared_custom_pool(tmp_path, monkeypatch):
    """(R29 #1) After the ``one, two`` hint, ``hermes auth add one`` must keep a shared
    ``custom:shared`` pool untouched so ``two``'s manual row is never stolen into ``one``."""
    from types import SimpleNamespace
    from agent.credential_pool import PooledCredential
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import read_credential_pool, write_credential_pool
    from hermes_cli.auth_commands import auth_add_command

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:one", "default": "corp/gpt-5.4", "base_url": RELAY_A},
        "providers": {
            "one": {"name": "Shared", "api": RELAY_A},
            "two": {"name": "Shared", "api": RELAY_B},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-two", label="two-key", source="manual",
            auth_type="api_key", access_token="sk-two-manual-only", priority=0, base_url=RELAY_B,
        ).to_dict(),
    ])

    auth_add_command(SimpleNamespace(provider="one", api_key="sk-one-durable-key", label="one", auth_type="api-key"))

    one_rows = read_credential_pool("one")
    shared_rows = read_credential_pool("custom:shared")
    assert [r.get("access_token") for r in one_rows] == ["sk-one-durable-key"]
    assert [r.get("access_token") for r in shared_rows] == ["sk-two-manual-only"]
    rt_one = rp.resolve_runtime_provider(requested="custom:one", target_model="corp/gpt-5.4")
    rt_two = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert rt_one["api_key"] == "sk-one-durable-key"
    assert rt_two["api_key"] == "sk-two-manual-only"
    assert rt_two["credential_pool"] is not None


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_explicit_prev_opencode_provider_does_not_bleed_family_onto_plain_target_entry(
    tmp_path, monkeypatch, openai_runtime,
):
    """(R29 #2) An API route targeting plain ``providers.beta`` (``/tenant/v1``) with an explicit
    previous OpenCode provider ``custom:opencode-go-a`` must use ``beta``'s own HTTP mode
    (``chat_completions`` at ``/tenant/v1``), matching a URL-only route."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    tenant_v1 = "https://proxy-r29-2.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("BETA_PLAIN_R29_KEY", "sk-beta-plain-r29")
    cfg = {
        "model": {
            "provider": "custom:opencode-go-a", "default": "minimax-m2.5",
            "base_url": RELAY_A, "openai_runtime": openai_runtime,
        },
        "providers": {
            "opencode-go-a": {"api": RELAY_A, "key_env": KEY_ENV},
            "beta": {"api": tenant_v1, "key_env": "BETA_PLAIN_R29_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    for route in (
        {"base_url": tenant_v1},
        {"provider": "custom:opencode-go-a", "base_url": tenant_v1},
    ):
        agent = adapter._create_agent(route=route)
        try:
            assert (agent.api_mode, agent.base_url, agent.api_key) == (
                "chat_completions", tenant_v1, "sk-beta-plain-r29",
            )
            assert agent._anthropic_client is None
        finally:
            agent.release_clients()


def test_delegate_child_lease_keeps_shared_opencode_row_when_plain_neighbor_is_first(tmp_path, monkeypatch):
    """(R29 #3) ``_lease_child_credential`` passes ``child.requested_provider`` to both
    endpoint-admissibility checks so a ``custom:opencode-go-private`` child keeps (and finds)
    its ``custom:shared`` row even when a plain neighbor appears first in YAML."""
    from types import SimpleNamespace
    from agent.credential_pool import PooledCredential
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool
    from agent.subagents.child_run import _lease_child_credential

    tenant_v1 = "https://proxy-r29-3.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {
            "provider": "custom:opencode-go-private", "default": "minimax-m2.5",
            "base_url": tenant_v1, "openai_runtime": "auto",
        },
        "providers": {
            "other": {"name": "Shared", "api": RELAY_B},
            "opencode-go-private": {"name": "Shared", "api": tenant_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-other", label="other-b", source="manual",
            auth_type="api_key", access_token="sk-other-b", priority=0, base_url=RELAY_B,
        ).to_dict(),
        PooledCredential(
            provider="custom:shared", id="m-oc-v1", label="oc-v1", source="manual",
            auth_type="api_key", access_token="sk-shared-oc-v1", priority=1, base_url=tenant_v1,
        ).to_dict(),
    ])

    rt = rp.resolve_runtime_provider(requested="custom:opencode-go-private", target_model="minimax-m2.5")
    assert rt["credential_pool"] is not None
    # Case 1: scoped pool holds only m-oc-v1 -> first _entry_serves_endpoint accepts it.
    swapped: list[str] = []
    child = SimpleNamespace(
        _credential_pool=rt["credential_pool"], base_url=rt["base_url"], api_mode=rt["api_mode"],
        requested_provider=rt["requested_provider"], _profile_home=str(home),
        _swap_credential=lambda entry: swapped.append(entry.id),
    )
    pool, leased_id = _lease_child_credential(child)
    assert leased_id == "m-oc-v1"
    assert swapped == ["m-oc-v1"]
    pool.release_lease(leased_id)

    # Case 2: full shared pool leases m-other (priority 0) first -> fallback scan accepts m-oc-v1.
    from agent.credential_pool import load_pool
    swapped.clear()
    child_mixed = SimpleNamespace(
        _credential_pool=load_pool("custom:shared"), base_url=rt["base_url"], api_mode=rt["api_mode"],
        requested_provider=rt["requested_provider"], _profile_home=str(home),
        _swap_credential=lambda entry: swapped.append(entry.id),
    )
    mixed_pool, mixed_id = _lease_child_credential(child_mixed)
    assert mixed_id == "m-oc-v1"
    assert swapped == ["m-oc-v1"]
    mixed_pool.release_lease(mixed_id)


def test_catalog_probe_matches_runtime_for_private_opencode_shared_pool_glm5_and_claude(tmp_path, monkeypatch):
    """(R29 #4) Catalog probe credential selection must use the owning entry's effective wire
    mode/URL so ``glm-5`` on private ``opencode-go`` ``/tenant`` rejects a ``/tenant/v1`` manual
    row identically to ``resolve_runtime_provider``, while ``claude-*`` accepts it."""
    from agent.credential_pool import PooledCredential
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.auth_declared_providers import custom_catalog_probe_api_key
    from hermes_cli.runtime_provider_custom import main_endpoint_probe_selection

    tenant_bare = "https://proxy-r29-4.example.test/tenant"
    tenant_v1 = "https://proxy-r29-4.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {
            "provider": "custom:opencode-go-private", "default": "glm-5",
            "base_url": tenant_bare, "openai_runtime": "auto",
        },
        "providers": {
            "other": {"name": "Shared", "api": RELAY_B},
            "opencode-go-private": {"name": "Shared", "api": tenant_bare},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-v1", label="v1-only", source="manual",
            auth_type="api_key", access_token="sk-v1-only", priority=0, base_url=tenant_v1,
        ).to_dict(),
    ])

    rt_glm = rp.resolve_runtime_provider(requested="custom:opencode-go-private", target_model="glm-5")
    assert rt_glm["api_key"] == "no-key-required"
    assert rt_glm.get("credential_pool") is None
    assert main_endpoint_probe_selection(cfg["model"], tenant_bare) is None
    assert custom_catalog_probe_api_key(cfg["model"], tenant_bare) == ""

    claude_model = {**cfg["model"], "default": "claude-sonnet-4-5"}
    rt_claude = rp.resolve_runtime_provider(requested="custom:opencode-go-private", target_model="claude-sonnet-4-5")
    assert rt_claude["api_key"] == "sk-v1-only"
    assert main_endpoint_probe_selection(claude_model, tenant_bare) == "sk-v1-only"
    assert custom_catalog_probe_api_key(claude_model, tenant_bare) == "sk-v1-only"

    # Also verify persisted stripped wire URL (/tenant) when entry declares /tenant/v1 for Claude.
    cfg_v1 = {
        "model": claude_model,
        "providers": {
            "other": {"name": "Shared", "api": RELAY_B},
            "opencode-go-private": {"name": "Shared", "api": tenant_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg_v1), encoding="utf-8")
    assert main_endpoint_probe_selection(claude_model, tenant_bare) == "sk-v1-only"


def test_distinct_entries_handles_yaml_extra_body_mixed_int_and_str_keys(tmp_path, monkeypatch):
    """(R29 #5) Valid YAML ``extra_body.logit_bias`` with mixed int and str keys must not raise
    ``TypeError`` in ``_distinct_entries`` or drop the manual row/pool on resolution."""
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import raw_custom_pool_owners
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    yaml_cfg = (
        "model:\n"
        "  provider: custom:two\n"
        "  default: corp/gpt-5.4\n"
        f"  base_url: {RELAY_B}\n"
        "providers:\n"
        "  one:\n"
        "    name: Shared\n"
        f"    api: {RELAY_A}\n"
        "    extra_body:\n"
        "      logit_bias:\n"
        "        1234: -100\n"
        "        '5678': -50\n"
        "  two:\n"
        "    name: Shared\n"
        f"    api: {RELAY_B}\n"
        "    extra_body:\n"
        "      logit_bias:\n"
        "        1234: -100\n"
        "        '5678': -50\n"
    )
    (home / "config.yaml").write_text(yaml_cfg, encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-b", label="b-only", source="manual",
            auth_type="api_key", access_token="sk-logit-bias-b", priority=0, base_url=RELAY_B,
        ).to_dict(),
    ])

    assert len(raw_custom_pool_owners("custom:shared")) == 2
    rt = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert rt["api_key"] == "sk-logit-bias-b"
    assert rt["credential_pool"] is not None
    assert rt["request_overrides"] == {"extra_body": {"logit_bias": {1234: -100, "5678": -50}}}


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_auth_add_and_resolver_prefer_exact_provider_key_over_display_name_regardless_of_order(
    tmp_path, monkeypatch, capsys, order,
):
    """(R30 P1) With ``providers.one.name='Two'`` and ``providers.two.name='Two'`` on different
    URLs, ``auth add custom:two`` hints ``one, two``, and following ``auth add two`` must add
    under ``two`` with ``RELAY_B`` (never ``one`` with ``RELAY_A``) regardless of YAML order.
    Runtime resolution, pool identity lookup, and ``resolve_provider_full`` must agree."""
    from types import SimpleNamespace
    from agent.custom_entry_pool import named_custom_entry
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_commands import auth_add_command
    from hermes_cli.config_providers import get_compatible_custom_providers
    from hermes_cli.providers import resolve_provider_full

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    entries = {
        "one": {"name": "Two", "api": RELAY_A},
        "two": {"name": "Two", "api": RELAY_B},
    }
    cfg = {
        "model": {"provider": "custom:two", "default": "corp/gpt-5.4", "base_url": RELAY_B},
        "providers": {k: entries[k] for k in order},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        auth_add_command(SimpleNamespace(provider="custom:two", api_key="sk-ambig", label="x", auth_type="api-key"))
    assert "one" in str(excinfo.value) and "two" in str(excinfo.value)
    assert read_credential_pool("custom:two") == []

    capsys.readouterr()
    auth_add_command(SimpleNamespace(provider="two", api_key="sk-two-exact", label="two-key", auth_type="api-key"))
    out = capsys.readouterr().out
    assert "Added two credential" in out
    assert read_credential_pool("one") == []
    two_rows = read_credential_pool("two")
    assert [(r.get("access_token"), r.get("base_url")) for r in two_rows] == [("sk-two-exact", RELAY_B)]

    for req in ("custom:two", "two"):
        rt = rp.resolve_runtime_provider(requested=req, target_model="corp/gpt-5.4")
        assert (rt["base_url"], rt["api_key"]) == (RELAY_B, "sk-two-exact")
    matched = named_custom_entry("custom:two")
    assert matched is not None and matched[1]["base_url"] == RELAY_B
    pdef = resolve_provider_full(
        "custom:two",
        user_providers=cfg["providers"],
        custom_providers=get_compatible_custom_providers(cfg),
    )
    assert pdef is not None and pdef.base_url == RELAY_B


def test_auth_add_bare_ambiguous_display_name_refuses_instead_of_picking_first_owner(tmp_path, monkeypatch):
    """Bare display name matching multiple ``providers:`` entries with no exact ``provider_key``
    match must route to the shared ``custom:<name>`` pool and refuse with durable slug hints."""
    from types import SimpleNamespace
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_commands import auth_add_command

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:one", "default": "corp/gpt-5.4", "base_url": RELAY_A},
        "providers": {
            "one": {"name": "Shared", "api": RELAY_A},
            "two": {"name": "Shared", "api": RELAY_B},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        auth_add_command(SimpleNamespace(provider="shared", api_key="sk-ambig", label="x", auth_type="api-key"))
    assert "one" in str(excinfo.value) and "two" in str(excinfo.value)
    assert read_credential_pool("one") == []
    assert read_credential_pool("two") == []
    assert read_credential_pool("custom:shared") == []


def test_catalog_probe_expands_startup_model_alias_for_private_opencode_wire_mode(tmp_path, monkeypatch):
    """(R30 P2) ``model.default='fast'`` with ``model_aliases.fast -> claude-sonnet-4`` on the
    same private ``opencode-go`` provider must expand the alias via ``resolve_startup_model_route``
    when selecting probe wire mode (matching inference), while ignoring aliases bound to another
    URL or provider."""
    from agent.credential_pool import PooledCredential
    from hermes_cli import models as models_mod
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.model_switch import resolve_startup_model_route
    from hermes_cli.runtime_provider_custom import main_endpoint_probe_selection

    tenant_bare = "https://proxy-r30-p2.example.test/tenant"
    tenant_v1 = "https://proxy-r30-p2.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {
            "provider": "custom:opencode-go-one", "default": "fast",
            "base_url": tenant_bare, "openai_runtime": "auto",
        },
        "model_aliases": {
            "fast": {"model": "claude-sonnet-4", "provider": "custom:opencode-go-one"},
            "elsewhere": {"model": "claude-sonnet-4", "provider": "custom:other", "base_url": RELAY_B},
        },
        "providers": {
            "other": {"name": "Shared", "api": RELAY_B},
            "opencode-go-one": {"name": "Shared", "api": tenant_bare},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:shared", [
        PooledCredential(
            provider="custom:shared", id="m-v1", label="manual-v1", source="manual",
            auth_type="api_key", access_token="sk-manual-v1", priority=0, base_url=tenant_v1,
        ).to_dict(),
    ])

    route = resolve_startup_model_route(
        "fast", current_provider="custom:opencode-go-one",
        user_providers=cfg["providers"], alias_config=cfg,
    )
    assert route is not None and route.model == "claude-sonnet-4"
    rt = rp.resolve_runtime_provider(requested=route.provider, target_model=route.model)
    assert rt["api_key"] == "sk-manual-v1"

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(models_mod, "fetch_api_models", lambda key, url, api_mode=None: seen.append((key, url)) or ["m1"])
    assert main_endpoint_probe_selection(cfg["model"], tenant_bare) == "sk-manual-v1"
    assert models_mod._custom_catalog("custom", True) == ["m1"]
    assert seen == [("sk-manual-v1", tenant_bare)]

    # Alias bound to a different URL/provider must NOT hijack wire mode on tenant_bare.
    elsewhere_model = {**cfg["model"], "default": "elsewhere"}
    assert main_endpoint_probe_selection(elsewhere_model, tenant_bare) is None


def test_auth_add_shared_custom_corp_hints_working_custom_first_and_second(tmp_path, monkeypatch):
    """(R30 non-blocking) With ``providers['custom:corp'].name='First'`` and
    ``providers.second.name='Corp'``, refusing ``auth add custom:corp`` must suggest the working
    ids ``custom:first`` and ``second`` instead of repeating forbidden ``custom:corp``."""
    from types import SimpleNamespace
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth_commands import auth_add_command

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:corp", "default": "corp/gpt-5.4", "base_url": RELAY_A},
        "providers": {
            "custom:corp": {"name": "First", "api": RELAY_A},
            "second": {"name": "Corp", "api": RELAY_B},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        auth_add_command(SimpleNamespace(provider="custom:corp", api_key="sk-ambig", label="x", auth_type="api-key"))
    msg = str(excinfo.value)
    assert "Use a specific provider id instead: custom:first, second." in msg

    auth_add_command(SimpleNamespace(provider="custom:first", api_key="sk-first-ok", label="f", auth_type="api-key"))
    auth_add_command(SimpleNamespace(provider="second", api_key="sk-second-ok", label="s", auth_type="api-key"))
    assert rp.resolve_runtime_provider(requested="custom:corp", target_model="corp/gpt-5.4")["api_key"] == "sk-first-ok"
    assert rp.resolve_runtime_provider(requested="custom:second", target_model="corp/gpt-5.4")["api_key"] == "sk-second-ok"


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_same_name_url_model_providers_stay_distinct_by_durable_id_across_cli_model_pool_and_runtime(
    tmp_path, monkeypatch, capsys, order,
):
    """(R31 P2) Two ``providers:`` entries sharing display ``name``, URL, and ``default_model``
    but differing in ``key_env`` / ``transport`` must remain distinct by exact ``provider_key``
    across ``auth add``, ``resolve_provider_full``, ``named_custom_entry``, pool matching, and
    ``resolve_runtime_provider`` regardless of YAML order (even though
    ``get_compatible_custom_providers`` deduplicates the shared ``(name, url, model)`` pair)."""
    from types import SimpleNamespace
    from agent.credential_pool import credential_pool_matches_provider, load_pool, resolve_runtime_pool_key
    from agent.custom_entry_pool import custom_entry_for_identity, named_custom_entry
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.auth_commands import auth_add_command
    from hermes_cli.config_providers import get_compatible_custom_providers
    from hermes_cli.providers import resolve_provider_full

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("SHARED_URL_KEY_ONE", "sk-one-env")
    monkeypatch.setenv("SHARED_URL_KEY_TWO", "sk-two-env")
    entries = {
        "one": {
            "name": "Two", "api": RELAY_A, "default_model": "corp/gpt-5.4",
            "key_env": "SHARED_URL_KEY_ONE", "transport": "chat_completions",
        },
        "two": {
            "name": "Two", "api": RELAY_A, "default_model": "corp/gpt-5.4",
            "key_env": "SHARED_URL_KEY_TWO", "transport": "anthropic_messages",
        },
    }
    cfg = {
        "model": {"provider": "custom:two", "default": "corp/gpt-5.4", "base_url": RELAY_A},
        "providers": {k: entries[k] for k in order},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    # Pre-dedup exact ID lookup in pool & model-selection layers.
    matched = named_custom_entry("custom:two")
    assert matched is not None
    assert (matched[1]["provider_key"], matched[1]["key_env"], matched[1]["api_mode"]) == (
        "two", "SHARED_URL_KEY_TWO", "anthropic_messages",
    )
    ident_custom = custom_entry_for_identity("custom:two")
    ident_bare = custom_entry_for_identity("two")
    assert ident_custom is not None and ident_custom[1]["provider_key"] == "two"
    assert ident_bare is not None and ident_bare[1]["provider_key"] == "two"

    pdef = resolve_provider_full(
        "custom:two",
        user_providers=cfg["providers"],
        custom_providers=get_compatible_custom_providers(cfg),
    )
    assert pdef is not None
    assert (pdef.id, pdef.transport, pdef.api_key_env_vars, pdef.base_url) == (
        "custom:two", "anthropic_messages", ("SHARED_URL_KEY_TWO",), RELAY_A,
    )

    # CLI auth add two must succeed (never refuse and tell the user to run `two` again).
    capsys.readouterr()
    auth_add_command(SimpleNamespace(provider="two", api_key="sk-two-pool", label="two", auth_type="api-key"))
    assert "Added two credential" in capsys.readouterr().out
    assert read_credential_pool("one") == []
    assert [r.get("access_token") for r in read_credential_pool("two")] == ["sk-two-pool"]

    # Pool matching & runtime resolution must bind `custom:two` to pool `two` and never pool `one`.
    assert resolve_runtime_pool_key("custom:two", RELAY_A) == "two"
    assert credential_pool_matches_provider(
        load_pool("two"), "custom:two", base_url=RELAY_A, api_mode="anthropic_messages",
    ) is True
    assert credential_pool_matches_provider(
        load_pool("one"), "custom:two", base_url=RELAY_A, api_mode="anthropic_messages",
    ) is False
    rt_two = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert (rt_two["api_mode"], rt_two["api_key"], rt_two["base_url"]) == (
        "anthropic_messages", "sk-two-pool", RELAY_A,
    )
    rt_one = rp.resolve_runtime_provider(requested="custom:one", target_model="corp/gpt-5.4")
    assert (rt_one["api_mode"], rt_one["api_key"], rt_one["base_url"]) == (
        "chat_completions", "sk-one-env", RELAY_A,
    )


@pytest.mark.parametrize(
    ("slug", "transport"),
    [("office", "chat_completions"), ("opencode-go-cold", "")],
)
def test_custom_catalog_probe_never_fetches_openrouter_on_cold_profile_with_slash_model(
    tmp_path, monkeypatch, slug, transport,
):
    """(R32 P2) Cold-profile ``_custom_catalog`` with ``model.default='team/chat'`` and no
    aliases must NEVER trigger ``get_curated_openrouter_models`` or
    ``_fetch_live_catalog_index('https://openrouter.ai/...')`` — neither for explicit-transport
    custom providers nor for OpenCode entries without explicit transport."""
    from hermes_cli import model_catalog, models as models_mod

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("COLD_PROBE_KEY", "sk-cold-office")
    entry = {"api": RELAY_A, "key_env": "COLD_PROBE_KEY"}
    if transport:
        entry["transport"] = transport
    cfg = {
        "model": {"provider": f"custom:{slug}", "default": "team/chat", "base_url": RELAY_A},
        "providers": {slug: entry},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    def _forbid(*args, **kwargs):
        raise AssertionError(f"Unexpected remote OpenRouter catalog fetch: {args} {kwargs}")

    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", _forbid)
    monkeypatch.setattr(models_mod, "_fetch_live_catalog_index", _forbid)
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(models_mod, "fetch_api_models", lambda key, url, api_mode=None: seen.append((key, url)) or ["team/chat"])

    assert models_mod._custom_catalog("custom", True) == ["team/chat"]
    assert seen == [("sk-cold-office", RELAY_A)]


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_same_url_providers_with_camelcase_baseurl_keep_exact_id_and_transport_in_both_orders(
    tmp_path, monkeypatch, order,
):
    """(R33 #1) When ``providers.two`` uses camelCase ``baseUrl`` / ``keyEnv`` alongside
    ``providers.one`` sharing display ``name``, URL, and model, ``resolve_provider_full`` (both
    ``custom:two`` and bare ``two``), pool lookup, and ``resolve_runtime_provider`` must all
    normalize the exact entry pre-dedup and preserve ``anthropic_messages`` in both YAML orders."""
    from agent.custom_entry_pool import named_custom_entry
    from hermes_cli import runtime_provider as rp
    from hermes_cli.config import load_config
    from hermes_cli.config_providers import get_compatible_custom_providers
    from hermes_cli.providers import resolve_provider_full

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CAMEL_KEY_ONE", "sk-camel-one")
    monkeypatch.setenv("CAMEL_KEY_TWO", "sk-camel-two")
    entries = {
        "one": {
            "name": "Two", "api": RELAY_A, "default_model": "corp/gpt-5.4",
            "key_env": "CAMEL_KEY_ONE", "transport": "chat_completions",
        },
        "two": {
            "name": "Two", "baseUrl": RELAY_A, "defaultModel": "corp/gpt-5.4",
            "keyEnv": "CAMEL_KEY_TWO", "transport": "anthropic_messages",
        },
    }
    cfg_raw = {
        "model": {"provider": "custom:two", "default": "corp/gpt-5.4", "base_url": RELAY_A},
        "providers": {k: entries[k] for k in order},
    }
    (home / "config.yaml").write_text(json.dumps(cfg_raw), encoding="utf-8")
    loaded = load_config()
    compat = get_compatible_custom_providers(loaded)

    pdef_custom = resolve_provider_full("custom:two", user_providers=loaded["providers"], custom_providers=compat)
    pdef_bare = resolve_provider_full("two", user_providers=loaded["providers"], custom_providers=compat)
    assert pdef_custom is not None
    assert (pdef_custom.id, pdef_custom.transport, pdef_custom.api_key_env_vars, pdef_custom.base_url) == (
        "custom:two", "anthropic_messages", ("CAMEL_KEY_TWO",), RELAY_A,
    )
    assert pdef_bare is not None
    assert (pdef_bare.id, pdef_bare.transport, pdef_bare.api_key_env_vars, pdef_bare.base_url) == (
        "two", "anthropic_messages", ("CAMEL_KEY_TWO",), RELAY_A,
    )

    matched = named_custom_entry("custom:two")
    assert matched is not None
    assert (matched[1]["provider_key"], matched[1]["api_mode"], matched[1]["key_env"]) == (
        "two", "anthropic_messages", "CAMEL_KEY_TWO",
    )
    rt_two = rp.resolve_runtime_provider(requested="custom:two", target_model="corp/gpt-5.4")
    assert (rt_two["api_mode"], rt_two["api_key"], rt_two["base_url"]) == (
        "anthropic_messages", "sk-camel-two", RELAY_A,
    )


def test_legacy_office_on_a_and_providers_team_office_baseurl_b_keep_pool_and_runtime_parity(
    tmp_path, monkeypatch,
):
    """(R33 addendum) Legacy ``Office`` on ``RELAY_A`` alongside ``providers.team`` with
    ``name='Office'`` and ``baseUrl=RELAY_B``: ``custom:office`` runtime resolves ``RELAY_B``
    (matching ``api=RELAY_B``), ``load_route_pool`` resolves the matching pool for BOTH ``RELAY_B``
    (``team``) and ``RELAY_A`` (legacy ``custom:office``), rejects foreign URLs, and
    ``custom:team`` stays strictly bound to ``RELAY_B``."""
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import load_route_pool
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:office", "default": "corp/gpt-5.4", "base_url": RELAY_B},
        "custom_providers": [{"name": "Office", "base_url": RELAY_A}],
        "providers": {"team": {"name": "Office", "baseUrl": RELAY_B}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:office", [
        PooledCredential(
            provider="custom:office", id="m-a", label="legacy-a", source="manual",
            auth_type="api_key", access_token="sk-legacy-a", priority=0, base_url=RELAY_A,
        ).to_dict(),
    ])
    write_credential_pool("team", [
        PooledCredential(
            provider="team", id="m-b", label="team-b", source="manual",
            auth_type="api_key", access_token="sk-team-b", priority=0, base_url=RELAY_B,
        ).to_dict(),
    ])

    rt_office = rp.resolve_runtime_provider(requested="custom:office", target_model="corp/gpt-5.4")
    assert (rt_office["base_url"], rt_office["api_key"]) == (RELAY_B, "sk-team-b")
    rt_team = rp.resolve_runtime_provider(requested="custom:team", target_model="corp/gpt-5.4")
    assert (rt_team["base_url"], rt_team["api_key"]) == (RELAY_B, "sk-team-b")

    pool_a = load_route_pool("custom", RELAY_A, requested_provider="custom:office")
    pool_b = load_route_pool("custom", RELAY_B, requested_provider="custom:office")
    assert pool_a is not None and pool_a.provider == "custom:office"
    assert [e.access_token for e in pool_a.entries()] == ["sk-legacy-a"]
    assert pool_b is not None and pool_b.provider == "team"
    assert [e.access_token for e in pool_b.entries()] == ["sk-team-b"]
    assert load_route_pool("custom", "https://foreign.example.test/v1", requested_provider="custom:office") is None
    assert load_route_pool("custom", RELAY_A, requested_provider="custom:team") is None
    pool_team_b = load_route_pool("custom", RELAY_B, requested_provider="custom:team")
    assert pool_team_b is not None and pool_team_b.provider == "team"


def test_runtime_and_provider_def_share_exact_canonical_normalization_precedence(tmp_path, monkeypatch):
    """(R35 #1) ``resolve_runtime_provider`` and ``resolve_provider_full`` must both read
    canonical ``_normalize_custom_provider_entry`` fields: ``base_url`` wins over ``api``,
    explicit empty ``key_env=''`` suppresses legacy ``keyEnv``, and explicit empty ``api_mode=''``
    suppresses ``apiMode`` so ``transport`` wins."""
    from hermes_cli import runtime_provider as rp
    from hermes_cli.config import load_config
    from hermes_cli.config_providers import get_compatible_custom_providers
    from hermes_cli.providers import resolve_provider_full

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OLD_SHADOWED_KEY", "sk-old-must-not-leak")
    cfg = {
        "model": {"provider": "custom:lab", "default": "corp/gpt-5.4", "base_url": RELAY_B},
        "providers": {
            "lab": {
                "api": RELAY_A,
                "base_url": RELAY_B,
                "key_env": "",
                "keyEnv": "OLD_SHADOWED_KEY",
                "api_mode": "",
                "apiMode": "anthropic",
                "transport": "responses",
            },
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    loaded = load_config()
    compat = get_compatible_custom_providers(loaded)

    for req in ("lab", "custom:lab"):
        pdef = resolve_provider_full(req, user_providers=loaded["providers"], custom_providers=compat)
        rt = rp.resolve_runtime_provider(requested=req, target_model="corp/gpt-5.4")
        assert pdef is not None
        assert (pdef.base_url, pdef.api_key_env_vars, pdef.transport) == (RELAY_B, (), "codex_responses")
        assert (rt["base_url"], rt["api_key"], rt["api_mode"]) == (RELAY_B, "no-key-required", "codex_responses")


def test_catalog_probe_matches_startup_route_for_slash_colon_and_vendor_prefix_models(tmp_path, monkeypatch):
    """(R35 #2) Local probe model expansion must match ``resolve_startup_model_route`` without
    remote OpenRouter fetches: (a) ``one/claude-sonnet-4:beta`` falls through the ``:`` check to
    strip configured key ``one/`` so both catalog and inference pick ``manual-v1``; (b)
    ``anthropic/claude-sonnet-4`` when display ``name='Anthropic'`` must NOT strip ``anthropic/``
    by display name so both catalog and inference reject ``manual-v1``."""
    from agent.credential_pool import PooledCredential
    from hermes_cli import model_catalog, models as models_mod
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.model_switch import resolve_startup_model_route
    from hermes_cli.runtime_provider_custom import main_endpoint_probe_selection

    def _forbid(*args, **kwargs):
        raise AssertionError(f"Unexpected remote OpenRouter catalog fetch: {args} {kwargs}")

    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", _forbid)
    monkeypatch.setattr(models_mod, "_fetch_live_catalog_index", _forbid)

    # (a) `one/claude-sonnet-4:beta` on providers.one (name='opencode-go').
    tenant_a_bare = "https://proxy-r35-a.example.test/tenant"
    tenant_a_v1 = "https://proxy-r35-a.example.test/tenant/v1"
    home_a = tmp_path / "home-a"
    home_a.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    cfg_a = {
        "model": {"provider": "custom:one", "default": "one/claude-sonnet-4:beta", "base_url": tenant_a_bare},
        "providers": {
            "other": {"name": "opencode-go", "api": RELAY_B},
            "one": {"name": "opencode-go", "api": tenant_a_bare},
        },
    }
    (home_a / "config.yaml").write_text(json.dumps(cfg_a), encoding="utf-8")
    write_credential_pool("custom:opencode-go", [
        PooledCredential(
            provider="custom:opencode-go", id="m-v1-a", label="manual-v1", source="manual",
            auth_type="api_key", access_token="sk-manual-v1-a", priority=0, base_url=tenant_a_v1,
        ).to_dict(),
    ])
    route_a = resolve_startup_model_route(
        "one/claude-sonnet-4:beta", current_provider="custom:one",
        user_providers=cfg_a["providers"], alias_config=cfg_a,
    )
    assert route_a is not None and route_a.model == "claude-sonnet-4:beta"
    rt_a = rp.resolve_runtime_provider(requested=route_a.provider, target_model=route_a.model)
    assert rt_a["api_key"] == "sk-manual-v1-a"
    assert main_endpoint_probe_selection(cfg_a["model"], tenant_a_bare) == "sk-manual-v1-a"

    # (b) `anthropic/claude-sonnet-4` when providers.opencode-go-one has display name `Anthropic`.
    tenant_b_bare = "https://proxy-r35-b.example.test/tenant"
    tenant_b_v1 = "https://proxy-r35-b.example.test/tenant/v1"
    home_b = tmp_path / "home-b"
    home_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    cfg_b = {
        "model": {
            "provider": "custom:opencode-go-one", "default": "anthropic/claude-sonnet-4",
            "base_url": tenant_b_bare,
        },
        "providers": {
            "other": {"name": "Anthropic", "api": RELAY_B},
            "opencode-go-one": {"name": "Anthropic", "api": tenant_b_bare},
        },
    }
    (home_b / "config.yaml").write_text(json.dumps(cfg_b), encoding="utf-8")
    write_credential_pool("custom:anthropic", [
        PooledCredential(
            provider="custom:anthropic", id="m-v1-b", label="manual-v1", source="manual",
            auth_type="api_key", access_token="sk-manual-v1-b", priority=0, base_url=tenant_b_v1,
        ).to_dict(),
    ])
    route_b = resolve_startup_model_route(
        "anthropic/claude-sonnet-4", current_provider="custom:opencode-go-one",
        user_providers=cfg_b["providers"], alias_config=cfg_b,
    )
    assert route_b is None
    rt_b = rp.resolve_runtime_provider(requested="custom:opencode-go-one", target_model="anthropic/claude-sonnet-4")
    assert rt_b["api_key"] == "no-key-required"
    assert main_endpoint_probe_selection(cfg_b["model"], tenant_b_bare) is None


def test_baseurl_wins_over_api_in_entry_url_and_session_policy_route_runtime(tmp_path, monkeypatch):
    """(R37 #1) ``alpha={baseUrl:/alpha, api:/beta}`` must not claim ``/beta`` over ``beta``."""
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider_custom import routed_custom_identity

    url_a, url_b = "https://proxy-r37.example.test/alpha", "https://proxy-r37.example.test/beta"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": url_a},
        "providers": {
            "alpha": {"baseUrl": url_a, "api": url_b, "transport": "anthropic_messages"},
            "beta": {"api": url_b, "transport": "responses"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    assert routed_custom_identity(url_b, "corp/gpt-5.4", cfg) == "custom:beta"
    policy = build_policy({"provider": "custom", "base_url": url_b, "model": "corp/gpt-5.4"}, cfg)
    rt, _ = route_runtime(policy, json.loads(policy.config_json), "corp/gpt-5.4", None)
    assert (rt["requested_provider"], rt["base_url"], rt["api_mode"]) == ("custom:beta", url_b, "codex_responses")


@pytest.mark.parametrize("order", [("opencode-go-a", "plain"), ("plain", "opencode-go-a")])
def test_load_route_pool_shared_display_name_prefers_exact_url_over_opencode_v1_in_both_orders(tmp_path, monkeypatch, order):
    """(R37 #2) On ``/tenant`` with shared display name, exact-URL ``plain`` beats ``opencode-go-a=/tenant/v1``."""
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import load_route_pool
    from hermes_cli.auth import write_credential_pool

    t_bare, t_v1 = "https://proxy-r37-2.example.test/tenant", "https://proxy-r37-2.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    entries = {"opencode-go-a": {"name": "Office", "api": t_v1}, "plain": {"name": "Office", "api": t_bare}}
    cfg = {"model": {"provider": "custom:office", "default": "glm-5", "base_url": t_bare},
           "providers": {k: entries[k] for k in order}}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("plain", [PooledCredential(
        provider="plain", id="p1", label="p", source="manual", auth_type="api_key", access_token="sk-plain", priority=0, base_url=t_bare).to_dict()])
    write_credential_pool("opencode-go-a", [PooledCredential(
        provider="opencode-go-a", id="o1", label="o", source="manual", auth_type="api_key", access_token="sk-oc", priority=0, base_url=t_v1).to_dict()])
    pool = load_route_pool("custom", t_bare, requested_provider="custom:office", api_mode="chat_completions")
    assert pool is not None and pool.provider == "plain"
    pool_no_mode = load_route_pool("custom", t_bare, requested_provider="custom:office")
    assert pool_no_mode is not None and pool_no_mode.provider == "plain"


def test_catalog_probe_keeps_local_openrouter_slug_on_matching_provider_key_without_network(tmp_path, monkeypatch):
    """(R37 #3) Curated OpenRouter slug on ``providers.anthropic`` keeps full slug with zero network."""
    from agent.credential_pool import PooledCredential
    from hermes_cli import model_catalog, models as models_mod
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.runtime_provider_custom import main_endpoint_probe_selection

    curated_slug = next(mid for mid, _ in models_mod.OPENROUTER_MODELS if mid.startswith("anthropic/"))
    t_bare, t_v1 = "https://proxy-r37-3.example.test/tenant", "https://proxy-r37-3.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:anthropic", "default": curated_slug, "base_url": t_bare},
        "providers": {"other": {"name": "opencode-go", "api": RELAY_B}, "anthropic": {"name": "opencode-go", "api": t_bare}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:opencode-go", [PooledCredential(
        provider="custom:opencode-go", id="m-v1", label="v1", source="manual", auth_type="api_key", access_token="sk-v1-only", priority=0, base_url=t_v1).to_dict()])
    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", lambda *a, **k: (_ for _ in ()).throw(AssertionError("net")))
    monkeypatch.setattr(models_mod, "_fetch_live_catalog_index", lambda *a, **k: (_ for _ in ()).throw(AssertionError("net")))
    assert main_endpoint_probe_selection(cfg["model"], t_bare) is None
