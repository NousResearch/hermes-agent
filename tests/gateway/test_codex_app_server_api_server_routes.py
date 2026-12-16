"""Regression tests for #161820: ``api_server`` ``model_routes`` transport overrides on
``codex_app_server`` routes (native HTTP restoration, credential-origin isolation, ``key_cmd``
handling, official OpenCode pool retention/rotation, and early rejection of codex-only targets)."""
from __future__ import annotations

import json
import sys

import pytest

RELAY_URL = "https://relay.example.test/v1"
KEY_ENV = "ALPHA_TEST_KEY"


@pytest.fixture(autouse=True)
def _alpha_key_env(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "sk-frozen-secret")


def _new_adapter(model_routes: dict | None = None):
    from gateway.platforms.api_server import APIServerAdapter

    adapter = object.__new__(APIServerAdapter)
    adapter._model_routes = dict(model_routes or {})
    adapter._model_name = "hermes-agent"
    adapter._last_resolved_model = {}
    adapter._session_model_override_for = lambda _key: None
    return adapter


def _api_runtime_kwargs(runtime: dict) -> dict:
    from gateway.run import _runtime_agent_kwargs

    return _runtime_agent_kwargs(runtime, include_route_metadata=True)


def _seed_pool(provider: str, keys: list[str], base_url: str) -> None:
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import write_credential_pool

    rows = [
        PooledCredential(
            provider=provider, id=f"k{i}", label=f"key-{i}", source="manual",
            auth_type="api_key", access_token=key, priority=i, base_url=base_url,
        ).to_dict()
        for i, key in enumerate(keys)
    ]
    write_credential_pool(provider, rows)


def test_api_server_model_route_with_own_base_url_leaves_codex_app_server_for_http(tmp_path, monkeypatch):
    """A ``model_routes`` entry with its own ``base_url`` (and ``api_key``) on a ``custom:alpha``
    ``codex_app_server`` default must send HTTP to that URL instead of launching Codex with
    ``modelProvider='alpha'`` (which ignores ``base_url`` and routes to alpha's table)."""
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    route_url = "https://route-b.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter({"b-route": {"model": "b/model", "base_url": route_url, "api_key": "sk-b"}})
    runtime_kwargs = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    model, _, _, _ = adapter._select_agent_runtime(
        runtime_kwargs, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "b/model", "base_url": route_url, "api_key": "sk-b"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert model == "b/model"
    assert (runtime_kwargs["base_url"], runtime_kwargs["api_key"], runtime_kwargs["api_mode"]) == (
        route_url, "sk-b", "chat_completions",
    )
    assert "codex_model_provider" not in runtime_kwargs
    assert runtime_kwargs["requested_provider"] == "custom"

    agent = AIAgent(
        model=model, **runtime_kwargs,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert agent.api_mode == "chat_completions"
        assert agent.base_url == route_url
    finally:
        agent.release_clients()


def test_api_server_model_route_foreign_origin_without_api_key_never_leaks_alpha_secret(tmp_path, monkeypatch):
    """A ``model_routes`` entry targeting a foreign origin B without an ``api_key`` must never
    carry ``alpha``'s secret to B; it resolves a credential bound to B (or ``no-key-required``)
    and leaves ``codex_app_server``."""
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    foreign_url = "https://foreign-b.example.test/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()

    # Unowned foreign origin B without api_key: alpha's secret must never be attached to B.
    rt_unowned = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt_unowned, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "corp/gpt-5.4", "base_url": foreign_url},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert rt_unowned["base_url"] == foreign_url
    assert rt_unowned["api_key"] == "no-key-required"
    assert rt_unowned["api_mode"] == "chat_completions"
    assert "codex_model_provider" not in rt_unowned

    # Foreign origin B owned by providers.beta: picks beta's key bound to B, never alpha's.
    monkeypatch.setenv("FOREIGN_BETA_KEY", "sk-beta-bound-only")
    cfg["providers"]["beta"] = {"api": foreign_url, "key_env": "FOREIGN_BETA_KEY"}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    rt_owned = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt_owned, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "corp/gpt-5.4", "base_url": foreign_url},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert rt_owned["base_url"] == foreign_url
    assert rt_owned["api_key"] == "sk-beta-bound-only"
    assert rt_owned["api_mode"] == "chat_completions"
    assert "codex_model_provider" not in rt_owned


@pytest.mark.parametrize("route_base", [None, RELAY_URL])
def test_api_server_model_route_with_explicit_api_key_leaves_codex_app_server_to_honor_key(
    monkeypatch, route_base
):
    """A ``model_routes`` alias specifying its own ``api_key`` (with no URL or the same URL A)
    must leave ``codex_app_server`` so HTTP actually sends the alias's key rather than letting
    Codex ignore it."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setenv("CUSTOM_BASE_URL", "https://unrelated-custom.example.test/v1")
    monkeypatch.setenv("CUSTOM_API_KEY", "sk-unrelated")
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    route: dict = {"model": "corp/gpt-5.4-fast", "api_key": "sk-alias-key"}
    if route_base is not None:
        route["base_url"] = route_base
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None, route=route,
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["base_url"], rt["api_key"], rt["api_mode"]) == (RELAY_URL, "sk-alias-key", "chat_completions")
    assert "codex_model_provider" not in rt


@pytest.mark.parametrize("native_transport", ["anthropic_messages", "codex_responses"])
def test_api_server_model_route_leaving_codex_preserves_native_entry_transport(monkeypatch, native_transport):
    """Leaving ``codex_app_server`` for a ``model_routes`` explicit ``api_key`` (same URL A) or
    foreign ``base_url`` B owned by another entry must restore that entry's native transport
    (``anthropic_messages`` / ``codex_responses``), not collapse it to ``chat_completions``."""
    from hermes_cli import runtime_provider as rp

    beta_url = "https://beta-native.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/model",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV, "transport": native_transport},
            "beta": {"api": beta_url, "key_env": KEY_ENV, "transport": native_transport},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()

    # 1. Explicit api_key on the same URL A restores alpha's native transport.
    rt_same = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    assert rt_same["api_mode"] == "codex_app_server"
    adapter._select_agent_runtime(
        rt_same, "corp/model",
        requested_model=None, requested_provider=None,
        route={"model": "corp/model-2", "api_key": "sk-alias-a"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_same["base_url"], rt_same["api_key"], rt_same["api_mode"]) == (
        RELAY_URL, "sk-alias-a", native_transport,
    )
    assert "codex_model_provider" not in rt_same

    # 2. Explicit base_url=B + api_key on foreign B owned by beta restores beta's native transport.
    cfg["providers"]["alpha"]["transport"] = "chat_completions"
    rt_b = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt_b, "corp/model",
        requested_model=None, requested_provider=None,
        route={"model": "beta/model", "base_url": beta_url, "api_key": "sk-alias-b"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_b["base_url"], rt_b["api_key"], rt_b["api_mode"]) == (
        beta_url, "sk-alias-b", native_transport,
    )
    assert "codex_model_provider" not in rt_b


def test_api_server_model_route_leaving_codex_matches_native_opencode_and_anthropic_v1_resolution(
    tmp_path, monkeypatch
):
    """Leaving ``codex_app_server`` for a ``model_routes`` explicit key/URL must match the native
    resolver's ``(api_mode, base_url)`` pair: OpenCode-family per-model mode + ``/v1`` URL shaping
    and ``/anthropic/v1`` suffix detection."""
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    opencode_url = "https://opencode.ai/zen/go/v1"
    opencode_stripped = "https://opencode.ai/zen/go"
    anthro_v1_url = "https://proxy.example.test/anthropic/v1"
    foreign_anthro_v1_url = "https://other.example.test/anthropic/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:opencode-go-a",
            "default": "claude-sonnet-4",
            "base_url": opencode_url,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "opencode-go-a": {"api": opencode_url, "key_env": KEY_ENV},
            "anthro-proxy": {"api": anthro_v1_url, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()

    # 1. opencode-go-a + claude-sonnet-4 + alias api_key only -> anthropic_messages on /zen/go.
    rt_claude = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:opencode-go-a", target_model="claude-sonnet-4")
    )
    assert rt_claude["api_mode"] == "codex_app_server"
    model_c, _, _, _ = adapter._select_agent_runtime(
        rt_claude, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "api_key": "sk-alias-claude"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_claude["api_mode"], rt_claude["base_url"], rt_claude["api_key"]) == (
        "anthropic_messages", opencode_stripped, "sk-alias-claude",
    )
    assert "codex_model_provider" not in rt_claude
    agent_c = AIAgent(
        model=model_c, **rt_claude,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent_c.api_mode, agent_c._anthropic_base_url) == ("anthropic_messages", opencode_stripped)
    finally:
        agent_c.release_clients()

    # 2. opencode-go-a + gpt-5.4 + repeated /zen/go + alias api_key -> codex_responses on /zen/go/v1.
    rt_gpt = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:opencode-go-a", target_model="claude-sonnet-4")
    )
    model_g, _, _, _ = adapter._select_agent_runtime(
        rt_gpt, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "gpt-5.4", "base_url": opencode_stripped, "api_key": "sk-alias-gpt"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_gpt["api_mode"], rt_gpt["base_url"], rt_gpt["api_key"]) == (
        "codex_responses", opencode_url, "sk-alias-gpt",
    )
    assert "codex_model_provider" not in rt_gpt
    agent_g = AIAgent(
        model=model_g, **rt_gpt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent_g.api_mode, agent_g.base_url) == ("codex_responses", opencode_url)
    finally:
        agent_g.release_clients()

    # 3. Custom endpoint ending in /anthropic/v1 (no explicit transport) keeps anthropic_messages.
    cfg["model"].update(provider="custom:anthro-proxy", default="claude-sonnet-4", base_url=anthro_v1_url)
    rt_anthro = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:anthro-proxy", target_model="claude-sonnet-4")
    )
    assert rt_anthro["api_mode"] == "codex_app_server"
    adapter._select_agent_runtime(
        rt_anthro, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "api_key": "sk-alias-anthro"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_anthro["api_mode"], rt_anthro["base_url"], rt_anthro["api_key"]) == (
        "anthropic_messages", anthro_v1_url, "sk-alias-anthro",
    )

    # 4. Foreign /anthropic/v1 URL also detects anthropic_messages.
    rt_foreign = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:anthro-proxy", target_model="claude-sonnet-4")
    )
    adapter._select_agent_runtime(
        rt_foreign, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": foreign_anthro_v1_url, "api_key": "sk-foreign-anthro"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_foreign["api_mode"], rt_foreign["base_url"], rt_foreign["api_key"]) == (
        "anthropic_messages", foreign_anthro_v1_url, "sk-foreign-anthro",
    )


def test_api_server_model_route_rejects_explicit_key_when_entry_explicitly_uses_codex_app_server(monkeypatch):
    """When a ``providers.<name>`` entry explicitly configures ``transport: codex_app_server``,
    a ``model_routes`` override supplying ``api_key`` (or targeting another ``codex_app_server``
    entry) must fail explicitly instead of dropping ``codex_model_provider`` and running Codex's
    own provider while ignoring the alias key."""
    from hermes_cli import runtime_provider as rp

    beta_url = "https://beta-codex.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV, "transport": "codex_app_server"},
            "beta": {"api": beta_url, "key_env": KEY_ENV, "transport": "codex_app_server"},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()

    rt_same = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    with pytest.raises(ValueError, match="codex_app_server"):
        adapter._select_agent_runtime(
            rt_same, "corp/gpt-5.4",
            requested_model=None, requested_provider=None,
            route={"model": "corp/gpt-5.4", "api_key": "sk-alias-ignored"},
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
    assert rt_same.get("codex_model_provider") == "alpha"

    rt_beta = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    with pytest.raises(ValueError, match="codex_app_server"):
        adapter._select_agent_runtime(
            rt_beta, "corp/gpt-5.4",
            requested_model=None, requested_provider=None,
            route={"model": "beta/gpt-5.4", "base_url": beta_url, "api_key": "sk-beta-ignored"},
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
    assert rt_beta.get("codex_model_provider") == "alpha"


def test_api_server_model_route_never_hijacks_builtin_openai_or_edited_alpha_url(monkeypatch):
    """(P1) Built-in ``openai`` + unrelated ``providers.custom`` at B with an api_key-only alias
    must keep ``https://api.openai.com/v1`` (never hijack to B); likewise, editing ``providers.alpha``
    from A to B between resolutions must not overwrite A on an alias targeting A."""
    from hermes_cli import runtime_provider as rp

    unrelated_b = "https://unrelated-custom-b.example.test/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-builtin")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg: dict = {
        "model": {
            "provider": "openai",
            "default": "gpt-5.4",
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "custom": {"api": unrelated_b, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()

    rt_openai = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="openai", target_model="gpt-5.4"))
    assert (rt_openai["base_url"], rt_openai["api_mode"]) == ("https://api.openai.com/v1", "codex_app_server")
    adapter._select_agent_runtime(
        rt_openai, "gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "gpt-5.4", "api_key": "sk-alias-openai"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_openai["base_url"], rt_openai["api_key"], rt_openai["api_mode"]) == (
        "https://api.openai.com/v1", "sk-alias-openai", "codex_responses",
    )
    assert "codex_model_provider" not in rt_openai

    # Edited providers.alpha moved from A -> B between resolutions: alias targeting A must keep A.
    cfg_alpha: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {"alpha": {"api": RELAY_URL, "key_env": KEY_ENV}},
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg_alpha)
    rt_edited = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    cfg_alpha["providers"]["alpha"]["api"] = unrelated_b
    for route in (
        {"model": "corp/gpt-5.4", "api_key": "sk-alias-a"},
        {"model": "corp/gpt-5.4", "base_url": RELAY_URL, "api_key": "sk-alias-a"},
    ):
        rt_copy = dict(rt_edited)
        adapter._select_agent_runtime(
            rt_copy, "corp/gpt-5.4",
            requested_model=None, requested_provider=None, route=route,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt_copy["base_url"], rt_copy["api_key"], rt_copy["api_mode"]) == (
            RELAY_URL, "sk-alias-a", "chat_completions",
        )


def test_api_server_model_route_foreign_key_cmd_succeeds_without_strip_error(tmp_path, monkeypatch):
    """A foreign ``model_routes`` URL B whose owning ``providers.beta`` uses ``key_cmd`` returns a
    callable ``CommandTokenSource`` without crashing on ``.strip()`` during transport resolution."""
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    helper = tmp_path / "mint_key.py"
    helper.write_text("print('sk-from-key-cmd')\n", encoding="utf-8")
    beta_url = "https://keycmd-beta.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "key_cmd": f'"{sys.executable}" "{helper}"'},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "corp/gpt-5.4", "base_url": beta_url},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["base_url"], rt["api_mode"]) == (beta_url, "chat_completions")
    assert callable(rt["api_key"])
    assert rt["api_key"]() == "sk-from-key-cmd"


def test_api_server_model_route_third_party_opencode_bridge_preserves_family_for_claude(monkeypatch):
    """A foreign ``model_routes`` URL matching a third-party ``providers.opencode-go-bridge`` on
    ``/tenant/v1`` with ``claude-sonnet-4`` resolves ``anthropic_messages`` on ``/tenant`` without
    weakening third-party pool endpoint matching."""
    from agent.custom_entry_pool import same_custom_pool_endpoint
    from hermes_cli import runtime_provider as rp

    proxy_v1 = "https://proxy.example.test/tenant/v1"
    proxy_stripped = "https://proxy.example.test/tenant"
    assert not same_custom_pool_endpoint(proxy_v1, proxy_stripped)

    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "opencode-go-bridge": {"api": proxy_v1, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": proxy_v1, "api_key": "sk-bridge"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == (
        "anthropic_messages", proxy_stripped, "sk-bridge",
    )


@pytest.mark.parametrize("route_url", ["https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go"])
def test_api_server_model_route_official_opencode_pool_survives_anthropic_url_and_rotates_on_429(
    tmp_path, monkeypatch, route_url
):
    """Official OpenCode foreign route B (``/zen/go/v1`` or stripped ``/zen/go``) with a 2-key pool
    and ``claude-sonnet-4`` normalizes HTTP to ``/zen/go`` while keeping the pool attached on
    ``AIAgent`` and rotating to the second key on 429 without introducing a double ``/v1``."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    oc_v1 = "https://opencode.ai/zen/go/v1"
    oc_stripped = "https://opencode.ai/zen/go"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "opencode-go-b": {"api": oc_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("opencode-go-b", ["sk-oc-key-1", "sk-oc-key-2"], oc_v1)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    model, _, _, _ = adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": route_url},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", oc_stripped, "sk-oc-key-1")
    assert rt["credential_pool"] is not None

    agent = AIAgent(
        model=model, **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert agent._credential_pool is not None
        assert (agent.api_mode, agent._anthropic_base_url, agent.api_key) == (
            "anthropic_messages", oc_stripped, "sk-oc-key-1",
        )
        rotated, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True)
        assert rotated is True
        assert agent.api_key == "sk-oc-key-2"
        assert agent._anthropic_base_url == oc_stripped
        assert str(agent._anthropic_client.base_url).rstrip("/") == oc_stripped
    finally:
        agent.release_clients()


def test_api_server_model_route_codex_only_foreign_rejection_does_not_burn_round_robin_pool_or_key_cmd(
    tmp_path, monkeypatch
):
    """Rejecting a foreign ``model_routes`` URL B whose ``providers.beta`` explicitly uses
    ``transport: codex_app_server`` must happen BEFORE pool/key_cmd resolution so round-robin
    ``request_count`` stays ``[0, 0]`` and ``key_cmd`` is never invoked."""
    from agent.credential_pool import load_pool
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    marker = tmp_path / "key_cmd_invoked"
    helper = tmp_path / "mark_and_mint.py"
    helper.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\nprint('sk-never')\n",
        encoding="utf-8",
    )
    beta_url = "https://codex-only-b.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {
                "api": beta_url,
                "transport": "codex_app_server",
                "key_cmd": f'"{sys.executable}" "{helper}"',
            },
        },
        "credential_pool_strategies": {"beta": "round_robin"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("beta", ["sk-beta-1", "sk-beta-2"], beta_url)

    adapter = _new_adapter()
    for _ in range(2):
        rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
        with pytest.raises(ValueError, match="codex_app_server"):
            adapter._select_agent_runtime(
                rt, "corp/gpt-5.4",
                requested_model=None, requested_provider=None,
                route={"model": "corp/gpt-5.4", "base_url": beta_url},
                session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
            )

    pool = load_pool("beta")
    assert pool is not None
    assert [entry.request_count for entry in pool.entries()] == [0, 0]
    assert not marker.exists()


def test_exact_opencode_url_match_wins_over_v1_equivalent_when_both_configured(tmp_path, monkeypatch):
    """(P1) When YAML lists A=/zen/go/v1 before B=/zen/go on opencode.ai with distinct keys,
    direct resolution for URL B with openai_runtime=auto must pick B, never A."""
    from agent.custom_entry_pool import custom_entry_for_endpoint
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    oc_a = "https://opencode.ai/zen/go/v1"
    oc_b = "https://opencode.ai/zen/go"
    cfg = {
        "model": {"provider": "custom", "default": "gpt-5.4", "openai_runtime": "auto"},
        "providers": {
            "oc-a": {"api": oc_a, "api_key": "sk-entry-a"},
            "oc-b": {"api": oc_b, "api_key": "sk-entry-b"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("oc-a", ["sk-pool-a-1"], oc_a)
    _seed_pool("oc-b", ["sk-pool-b-1"], oc_b)

    matched = custom_entry_for_endpoint(oc_b)
    assert matched is not None
    assert matched[1].get("provider_key") == "oc-b"

    rt = rp.resolve_runtime_provider(requested="custom", explicit_base_url=oc_b, target_model="gpt-5.4")
    assert rt["api_key"] == "sk-pool-b-1"
    assert rt["base_url"] == oc_b


def test_api_server_model_route_same_origin_different_tenant_never_leaks_key_a_to_b(tmp_path, monkeypatch):
    """(P1) Two distinct providers on the SAME origin (tenant-a vs tenant-b): a model_routes
    entry targeting tenant-b without api_key must resolve tenant-b's key or pool, never leak
    tenant-a's secret."""
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TENANT_A_KEY", "sk-tenant-a-secret")
    monkeypatch.setenv("TENANT_B_KEY", "sk-tenant-b-secret")
    url_a = "https://shared-gw.example.test/tenant-a/v1"
    url_b = "https://shared-gw.example.test/tenant-b/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": url_a,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": url_a, "key_env": "TENANT_A_KEY"},
            "beta": {"api": url_b, "key_env": "TENANT_B_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    adapter = _new_adapter()

    # 1. Tenant B with declared key_env: picks TENANT_B_KEY, never TENANT_A_KEY.
    rt_key = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt_key, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "corp/gpt-5.4", "base_url": url_b},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_key["base_url"], rt_key["api_key"], rt_key["api_mode"]) == (
        url_b, "sk-tenant-b-secret", "chat_completions",
    )

    # 2. Tenant B with a 2-key pool: picks beta's pool, never TENANT_A_KEY.
    cfg["providers"]["beta"] = {"api": url_b}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("beta", ["sk-beta-pool-1", "sk-beta-pool-2"], url_b)
    rt_pool = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    adapter._select_agent_runtime(
        rt_pool, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "corp/gpt-5.4", "base_url": url_b},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_pool["base_url"], rt_pool["api_key"], rt_pool["api_mode"]) == (
        url_b, "sk-beta-pool-1", "chat_completions",
    )
    assert rt_pool["credential_pool"] is not None
    assert rt_pool["credential_pool"].provider == "beta"


@pytest.mark.parametrize(
    ("model_name", "expected_mode"),
    [("gpt-5.4", "codex_responses"), ("kimi-k2.5", "chat_completions")],
)
def test_opencode_zen_pool_rotation_preserves_v1_for_responses_and_chat(
    tmp_path, monkeypatch, model_name, expected_mode
):
    """On official OpenCode Zen configured as /zen (no /v1), 429 pool rotation must preserve
    /zen/v1 on the rebuilt OpenAI SDK client for both Responses and Chat modes."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    zen_bare = "https://opencode.ai/zen"
    zen_v1 = "https://opencode.ai/zen/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "zen-pool": {"api": zen_bare},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("zen-pool", ["sk-zen-1", "sk-zen-2"], zen_bare)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    model, _, _, _ = adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": model_name, "base_url": zen_bare},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == (expected_mode, zen_v1, "sk-zen-1")
    agent = AIAgent(
        model=model, **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert agent._credential_pool is not None
        assert str(agent.client.base_url).rstrip("/") == zen_v1
        rotated, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True)
        assert rotated is True
        assert agent.api_key == "sk-zen-2"
        assert agent.base_url == zen_v1
        assert str(agent.client.base_url).rstrip("/") == zen_v1
    finally:
        agent.release_clients()


def test_private_named_opencode_go_pool_survives_claude_strip_and_rotates_on_429(tmp_path, monkeypatch):
    """A named private ``providers.opencode-go-private`` on ``/tenant/v1`` with a 2-key pool and
    ``claude-sonnet-4`` strips to ``/tenant`` while keeping its pool attached on ``AIAgent`` and
    rotating to key #2 on 429."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    proxy_v1 = "https://proxy.example.test/tenant/v1"
    proxy_stripped = "https://proxy.example.test/tenant"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "opencode-go-private": {"api": proxy_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("opencode-go-private", ["sk-priv-1", "sk-priv-2"], proxy_v1)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    model, _, _, _ = adapter._select_agent_runtime(
        rt, "corp/gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": proxy_v1},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", proxy_stripped, "sk-priv-1")
    agent = AIAgent(
        model=model, **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert agent._credential_pool is not None
        assert (agent.api_mode, agent._anthropic_base_url, agent.api_key) == (
            "anthropic_messages", proxy_stripped, "sk-priv-1",
        )
        rotated, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True)
        assert rotated is True
        assert agent.api_key == "sk-priv-2"
        assert agent._anthropic_base_url == proxy_stripped
        assert str(agent._anthropic_client.base_url).rstrip("/") == proxy_stripped
    finally:
        agent.release_clients()


def test_api_server_model_route_explicit_provider_sharing_url_ignores_yaml_order(monkeypatch):
    """When two entries share literal URL U with different transports, an explicit provider
    ``opencode-go-active`` with Claude and repeated U=/zen/go/v1 keeps ``anthropic_messages``
    even when a ``codex_responses`` entry appears first in YAML."""
    from hermes_cli import runtime_provider as rp

    shared_u = "https://opencode.ai/zen/go/v1"
    stripped_u = "https://opencode.ai/zen/go"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "first-responses": {"api": shared_u, "transport": "codex_responses", "key_env": KEY_ENV},
            "opencode-go-active": {"api": shared_u, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    for req_prov, route_prov in (("custom:opencode-go-active", None), (None, "custom:opencode-go-active")):
        rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
        route: dict = {"model": "claude-sonnet-4", "base_url": shared_u, "api_key": "sk-alias-claude"}
        if route_prov:
            route["provider"] = route_prov
        adapter._select_agent_runtime(
            rt, "corp/gpt-5.4",
            requested_model=None, requested_provider=req_prov, route=route,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == (
            "anthropic_messages", stripped_u, "sk-alias-claude",
        )
        assert "codex_model_provider" not in rt


def test_api_server_model_route_saved_session_preserves_native_transport_after_live_alpha_moves(monkeypatch):
    """A saved session originally resolved with native ``anthropic_messages`` on A keeps
    ``anthropic_messages`` on A even after live ``providers.alpha`` moves A -> B and another
    entry claims A with a different wire (or no live entry owns A)."""
    from hermes_cli import runtime_provider as rp

    moved_b = "https://moved-b.example.test/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/claude",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "transport": "anthropic_messages", "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    saved_rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    assert saved_rt["api_mode"] == "codex_app_server"

    adapter = _new_adapter()
    # 1. Live alpha moves A -> B, nobody owns A.
    cfg["providers"]["alpha"]["api"] = moved_b
    # 2. Then a new entry claims A with codex_responses.
    for hijacker in (None, {"api": RELAY_URL, "transport": "codex_responses", "key_env": KEY_ENV}):
        if hijacker is not None:
            cfg["providers"]["new-owner"] = hijacker
        for route in (
            {"model": "corp/claude", "api_key": "sk-alias-a"},
            {"model": "corp/claude", "base_url": RELAY_URL, "api_key": "sk-alias-a"},
        ):
            rt_copy = dict(saved_rt)
            adapter._select_agent_runtime(
                rt_copy, "corp/claude",
                requested_model=None, requested_provider=None, route=route,
                session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
            )
            assert (rt_copy["api_mode"], rt_copy["base_url"], rt_copy["api_key"]) == (
                "anthropic_messages", RELAY_URL, "sk-alias-a",
            )


def test_api_server_model_route_explicit_codex_only_provider_with_api_key_does_not_burn_round_robin_pool(
    tmp_path, monkeypatch
):
    """Explicit ``provider=custom:beta`` (codex-only) + ``api_key`` must reject BEFORE
    ``_apply_provider_runtime`` so round-robin ``request_count`` stays ``[0, 0]`` across
    repeated rejections."""
    from agent.credential_pool import load_pool
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    beta_url = "https://codex-only-explicit.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "transport": "codex_app_server"},
        },
        "credential_pool_strategies": {"beta": "round_robin"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("beta", ["sk-beta-1", "sk-beta-2"], beta_url)

    adapter = _new_adapter()
    cases = [
        (None, {"provider": "custom:beta", "model": "beta/gpt-5.4", "api_key": "sk-alias"}),
        ("custom:beta", {"model": "beta/gpt-5.4", "api_key": "sk-alias"}),
    ]
    for req_prov, route in cases:
        for _ in range(2):
            rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
            with pytest.raises(ValueError, match="codex_app_server"):
                adapter._select_agent_runtime(
                    rt, "corp/gpt-5.4",
                    requested_model=None, requested_provider=req_prov, route=route,
                    session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
                )

    pool = load_pool("beta")
    assert pool is not None
    assert [entry.request_count for entry in pool.entries()] == [0, 0]


@pytest.mark.parametrize("beta_first", [False, True])
def test_api_server_url_only_alias_prefers_exact_literal_beta_over_default_opencode_equivalent(
    tmp_path, monkeypatch, beta_first
):
    """A URL-only alias targeting literal B=/zen/go (owned by beta with transport=anthropic_messages)
    while default custom:alpha is at /zen/go/v1 must pick beta in BOTH YAML orders, never
    matching alpha via OpenCode /v1 equivalence first."""
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ALPHA_GO_KEY", "sk-alpha-go")
    monkeypatch.setenv("BETA_GO_KEY", "sk-beta-go")
    url_a = "https://opencode.ai/zen/go/v1"
    url_b = "https://opencode.ai/zen/go"
    entries = (
        [("beta", {"api": url_b, "transport": "anthropic_messages", "key_env": "BETA_GO_KEY"}),
         ("alpha", {"api": url_a, "key_env": "ALPHA_GO_KEY"})]
        if beta_first else
        [("alpha", {"api": url_a, "key_env": "ALPHA_GO_KEY"}),
         ("beta", {"api": url_b, "transport": "anthropic_messages", "key_env": "BETA_GO_KEY"})]
    )
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "gpt-5.4",
            "base_url": url_a,
            "openai_runtime": "codex_app_server",
        },
        "providers": dict(entries),
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha", target_model="gpt-5.4"))
    adapter._select_agent_runtime(
        rt, "gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"model": "gpt-5.4", "base_url": url_b},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", url_b, "sk-beta-go")
    assert "codex_model_provider" not in rt


def test_api_server_saved_native_transport_beats_live_codex_only_mutation_on_unchanged_target(monkeypatch):
    """A saved session originally resolved as (anthropic_messages, A) must NOT raise ValueError
    on key-only or key+same-A alias after live alpha.transport becomes codex_app_server, or
    after live alpha moves A->B and a new codex-only entry claims A."""
    from hermes_cli import runtime_provider as rp

    moved_b = "https://moved-b.example.test/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/claude",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "transport": "anthropic_messages", "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    saved_rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
    assert saved_rt["api_mode"] == "codex_app_server"
    adapter = _new_adapter()

    # 1. Live alpha.transport mutates to codex_app_server in place.
    cfg["providers"]["alpha"]["transport"] = "codex_app_server"
    for route in (
        {"model": "corp/claude", "api_key": "sk-alias-1"},
        {"model": "corp/claude", "base_url": RELAY_URL, "api_key": "sk-alias-1"},
    ):
        rt_copy = dict(saved_rt)
        adapter._select_agent_runtime(
            rt_copy, "corp/claude",
            requested_model=None, requested_provider=None, route=route,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt_copy["api_mode"], rt_copy["base_url"], rt_copy["api_key"]) == (
            "anthropic_messages", RELAY_URL, "sk-alias-1",
        )

    # 2. Live alpha moves A -> B and a new codex-only entry claims A.
    cfg["providers"]["alpha"] = {"api": moved_b, "transport": "anthropic_messages", "key_env": KEY_ENV}
    cfg["providers"]["codex-squatter"] = {"api": RELAY_URL, "transport": "codex_app_server", "key_env": KEY_ENV}
    for route in (
        {"model": "corp/claude", "api_key": "sk-alias-2"},
        {"model": "corp/claude", "base_url": RELAY_URL, "api_key": "sk-alias-2"},
    ):
        rt_copy = dict(saved_rt)
        adapter._select_agent_runtime(
            rt_copy, "corp/claude",
            requested_model=None, requested_provider=None, route=route,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt_copy["api_mode"], rt_copy["base_url"], rt_copy["api_key"]) == (
            "anthropic_messages", RELAY_URL, "sk-alias-2",
        )


def test_api_server_pooled_opencode_zen_static_key_routes_per_model_wire_on_real_agent(tmp_path, monkeypatch):
    """With a real auto-seeded pool on ``providers.opencode-zen-example`` (static key, default
    ``deepseek-v4-flash``), per-model wire selection still runs on pool hits so alias-key overrides
    resolve ``codex_responses`` on ``/zen/v1`` for ``gpt-5.4`` and ``anthropic_messages`` on
    ``/zen`` for ``claude-sonnet-4``."""
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    zen_v1 = "https://opencode.ai/zen/v1"
    zen_bare = "https://opencode.ai/zen"
    cfg = {
        "model": {
            "provider": "custom:opencode-zen-example",
            "default": "deepseek-v4-flash",
            "base_url": zen_v1,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "opencode-zen-example": {"api": zen_v1, "api_key": "sk-zen-static"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = _new_adapter()
    for target_model, expected_mode, expected_url, alias_key in (
        ("gpt-5.4", "codex_responses", zen_v1, "sk-alias-gpt"),
        ("claude-sonnet-4", "anthropic_messages", zen_bare, "sk-alias-claude"),
    ):
        rt = _api_runtime_kwargs(
            rp.resolve_runtime_provider(requested="custom:opencode-zen-example", target_model="deepseek-v4-flash")
        )
        model, _, _, _ = adapter._select_agent_runtime(
            rt, "deepseek-v4-flash",
            requested_model=None, requested_provider=None,
            route={"model": target_model, "api_key": alias_key},
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == (expected_mode, expected_url, alias_key)
        agent = AIAgent(
            model=model, **rt,
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            assert agent.api_mode == expected_mode
            if expected_mode == "anthropic_messages":
                assert agent._anthropic_base_url == expected_url
            else:
                assert agent.base_url == expected_url
        finally:
            agent.release_clients()


def test_http_pool_rotation_rejects_mismatched_path_on_explicit_transport_and_keeps_zen_v1_after_config_edit(
    tmp_path, monkeypatch
):
    """(1) On HTTP ``openai_runtime=auto``, ``opencode-go-bridge`` with explicit
    ``transport: chat_completions`` on ``/tenant`` and pool rows ``/tenant`` + ``/tenant/v1`` must
    reject row #2 on 429 and keep SDK on ``/tenant``.
    (2) Active ``codex_responses`` on official Zen ``/zen/v1`` must keep SDK on ``/zen/v1`` when
    rotating to row #2 stored as ``/zen`` even after live config edits ``zen`` to ``/zen/v1`` +
    explicit ``chat_completions``."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    # Part 1: opencode-go-bridge with explicit transport=chat_completions on /tenant.
    proxy_bare = "https://proxy.example.test/tenant"
    proxy_v1 = "https://proxy.example.test/tenant/v1"
    cfg_bridge = {
        "model": {"provider": "opencode-go-bridge", "default": "qwen3", "openai_runtime": "auto"},
        "providers": {
            "opencode-go-bridge": {"api": proxy_bare, "transport": "chat_completions"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg_bridge), encoding="utf-8")
    write_credential_pool("opencode-go-bridge", [
        PooledCredential(
            provider="opencode-go-bridge", id="b0", label="row0", source="manual",
            auth_type="api_key", access_token="sk-b0", priority=0, base_url=proxy_bare,
        ).to_dict(),
        PooledCredential(
            provider="opencode-go-bridge", id="b1", label="row1", source="manual",
            auth_type="api_key", access_token="sk-b1", priority=1, base_url=proxy_v1,
        ).to_dict(),
    ])
    rt_bridge = _runtime_agent_kwargs(
        rp.resolve_runtime_provider(requested="opencode-go-bridge", target_model="qwen3")
    )
    agent_b = AIAgent(
        model="qwen3", **rt_bridge,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent_b.api_mode, agent_b.base_url, agent_b.api_key) == ("chat_completions", proxy_bare, "sk-b0")
        rotated, _ = recover_with_credential_pool(agent_b, status_code=429, has_retried_429=True)
        assert rotated is False
        assert agent_b.base_url == proxy_bare
        assert str(agent_b.client.base_url).rstrip("/") == proxy_bare
    finally:
        agent_b.release_clients()

    # Part 2: active codex_responses on official Zen /zen/v1 survives live config edit to chat_completions.
    zen_bare = "https://opencode.ai/zen"
    zen_v1 = "https://opencode.ai/zen/v1"
    cfg_zen: dict = {
        "model": {"provider": "zen-live", "default": "gpt-5.4", "openai_runtime": "auto"},
        "providers": {"zen-live": {"api": zen_bare}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg_zen), encoding="utf-8")
    _seed_pool("zen-live", ["sk-z0", "sk-z1"], zen_bare)
    rt_zen = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="zen-live", target_model="gpt-5.4"))
    agent_z = AIAgent(
        model="gpt-5.4", **rt_zen,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent_z.api_mode, agent_z.base_url, agent_z.api_key) == ("codex_responses", zen_v1, "sk-z0")
        # Live edit after agent init: move entry to /zen/v1 with explicit chat_completions.
        cfg_zen["providers"]["zen-live"] = {"api": zen_v1, "transport": "chat_completions"}
        (home / "config.yaml").write_text(json.dumps(cfg_zen), encoding="utf-8")
        rotated, _ = recover_with_credential_pool(agent_z, status_code=429, has_retried_429=True)
        assert rotated is True
        assert agent_z.api_key == "sk-z1"
        assert agent_z.base_url == zen_v1
        assert str(agent_z.client.base_url).rstrip("/") == zen_v1
    finally:
        agent_z.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
@pytest.mark.parametrize("explicit_req_provider", [None, "openai"])
def test_api_server_builtin_openai_with_repeated_official_url_never_hijacked_by_codex_only_sibling(
    monkeypatch, openai_runtime, explicit_req_provider
):
    """Built-in ``provider=openai`` + alias with repeated ``https://api.openai.com/v1`` and its
    own ``api_key`` must succeed even when an unrelated ``providers.sibling`` shares that URL
    with ``transport: codex_app_server`` — both with Codex off (auto) and on."""
    from hermes_cli import runtime_provider as rp

    official_url = "https://api.openai.com/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-main")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = {
        "model": {"provider": "openai", "default": "gpt-5.4", "openai_runtime": openai_runtime},
        "providers": {
            "sibling": {"api": official_url, "transport": "codex_app_server", "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="openai", target_model="gpt-5.4"))
    adapter._select_agent_runtime(
        rt, "gpt-5.4",
        requested_model=None, requested_provider=explicit_req_provider,
        route={"model": "gpt-5.4", "base_url": official_url, "api_key": "sk-alias-openai"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == (
        "codex_responses", official_url, "sk-alias-openai",
    )
    assert "codex_model_provider" not in rt


def test_api_server_claude_stripped_alpha_to_literal_beta_url_switches_owner_to_beta(tmp_path, monkeypatch):
    """When Claude strips default ``alpha=/zen/go/v1`` to ``/zen/go`` (which is ``beta``'s literal
    URL with ``transport: chat_completions``), a URL-only alias targeting ``/zen/go`` (with or
    without ``api_key``) switches owner to ``beta`` and gets ``chat_completions`` + ``beta``'s key."""
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ALPHA_GO_KEY", "sk-alpha-go")
    monkeypatch.setenv("BETA_GO_KEY", "sk-beta-go")
    url_a = "https://opencode.ai/zen/go/v1"
    url_b = "https://opencode.ai/zen/go"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "claude-sonnet-4",
            "base_url": url_a,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": url_a, "key_env": "ALPHA_GO_KEY"},
            "beta": {"api": url_b, "transport": "chat_completions", "key_env": "BETA_GO_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    adapter = _new_adapter()

    # 1. URL-only alias without key: leaves Codex alpha, resolves beta's chat_completions + key.
    rt_no_key = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:alpha", target_model="claude-sonnet-4")
    )
    assert rt_no_key["base_url"] == url_b
    adapter._select_agent_runtime(
        rt_no_key, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": url_b},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_no_key["api_mode"], rt_no_key["base_url"], rt_no_key["api_key"]) == (
        "chat_completions", url_b, "sk-beta-go",
    )
    assert "codex_model_provider" not in rt_no_key

    # 2. URL + alias key: also resolves beta's chat_completions (never alpha's anthropic_messages).
    rt_with_key = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:alpha", target_model="claude-sonnet-4")
    )
    adapter._select_agent_runtime(
        rt_with_key, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": url_b, "api_key": "sk-alias-b"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_with_key["api_mode"], rt_with_key["base_url"], rt_with_key["api_key"]) == (
        "chat_completions", url_b, "sk-alias-b",
    )


def test_api_server_keyless_alias_repeating_codex_only_alpha_url_stays_on_codex(monkeypatch):
    """A key-less alias repeating ``alpha``'s own URL on a ``transport: codex_app_server`` entry
    must stay on Codex (no ``ValueError``) both with and without explicit ``provider``."""
    from hermes_cli import runtime_provider as rp

    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "transport": "codex_app_server", "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    for req_prov in (None, "custom:alpha"):
        rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
        adapter._select_agent_runtime(
            rt, "corp/gpt-5.4",
            requested_model=None, requested_provider=req_prov,
            route={"model": "corp/gpt-5.4", "base_url": RELAY_URL},
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt["api_mode"], rt["base_url"], rt.get("codex_model_provider")) == (
            "codex_app_server", RELAY_URL, "alpha",
        )


def test_api_server_string_model_config_with_openai_provider_alias_succeeds(monkeypatch):
    """Supported string ``model: gpt-5.4`` in config.yaml must not crash with ``AttributeError``
    during codex-only route preflight for an alias with ``provider=openai`` and ``api_key``."""
    from hermes_cli import runtime_provider as rp

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-main")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = {"model": "gpt-5.4"}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="openai", target_model="gpt-5.4"))
    adapter._select_agent_runtime(
        rt, "gpt-5.4",
        requested_model=None, requested_provider=None,
        route={"provider": "openai", "model": "gpt-5.4", "api_key": "sk-alias-str"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == (
        "codex_responses", "https://api.openai.com/v1", "sk-alias-str",
    )


def test_api_server_openai_base_url_env_with_codex_only_sibling_allows_explicit_provider_openai(monkeypatch):
    """With ``OPENAI_BASE_URL=U``, ``openai_runtime=codex_app_server``, and an unrelated
    ``providers.sibling`` at ``U`` with ``transport: codex_app_server``, an alias with ``U`` and
    ``api_key`` must succeed both without and with explicit ``provider=openai``."""
    from hermes_cli import runtime_provider as rp

    env_u = "https://openai-env-proxy.example.test/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    monkeypatch.setenv("OPENAI_BASE_URL", env_u)
    cfg = {
        "model": {"provider": "openai", "default": "gpt-5.4", "openai_runtime": "codex_app_server"},
        "providers": {
            "sibling": {"api": env_u, "transport": "codex_app_server", "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    adapter = _new_adapter()
    for req_prov, route_prov in ((None, None), ("openai", None), (None, "openai")):
        rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="openai", target_model="gpt-5.4"))
        route: dict = {"model": "gpt-5.4", "base_url": env_u, "api_key": "sk-alias-env"}
        if route_prov:
            route["provider"] = route_prov
        adapter._select_agent_runtime(
            rt, "gpt-5.4",
            requested_model=None, requested_provider=req_prov, route=route,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt["base_url"], rt["api_key"]) == (env_u, "sk-alias-env")
        assert rt["api_mode"] != "codex_app_server"
        assert "codex_model_provider" not in rt


def test_zen_live_transport_only_edit_still_rotates_on_429_at_active_zen_v1(tmp_path, monkeypatch):
    """Changing ONLY ``transport`` on live ``providers.zen`` (keeping ``api: /zen``) must NOT
    block 429 rotation on an already-active ``codex_responses`` agent at ``/zen/v1``."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    zen_bare = "https://opencode.ai/zen"
    zen_v1 = "https://opencode.ai/zen/v1"
    cfg: dict = {
        "model": {"provider": "zen-only-transport", "default": "gpt-5.4", "openai_runtime": "auto"},
        "providers": {"zen-only-transport": {"api": zen_bare}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("zen-only-transport", ["sk-zt-0", "sk-zt-1"], zen_bare)

    rt = _runtime_agent_kwargs(rp.resolve_runtime_provider(requested="zen-only-transport", target_model="gpt-5.4"))
    agent = AIAgent(
        model="gpt-5.4", **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent.api_mode, agent.base_url, agent.api_key) == ("codex_responses", zen_v1, "sk-zt-0")
        # Edit ONLY transport in live config (api remains /zen).
        cfg["providers"]["zen-only-transport"]["transport"] = "chat_completions"
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        rotated, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True)
        assert rotated is True
        assert agent.api_key == "sk-zt-1"
        assert agent.base_url == zen_v1
        assert str(agent.client.base_url).rstrip("/") == zen_v1
    finally:
        agent.release_clients()


@pytest.mark.parametrize("explicit_transport", [None, "chat_completions"])
def test_lease_child_credential_rejects_mismatched_v1_row_on_chat_completions_bridge(
    tmp_path, monkeypatch, explicit_transport
):
    """When row0 (/tenant) is already leased and row1 is /tenant/v1, ``_lease_child_credential``
    on a ``chat_completions`` child at ``/tenant`` must reject row1 and keep SDK on ``/tenant``."""
    from agent.credential_pool import PooledCredential
    from gateway.run import _runtime_agent_kwargs
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent
    from agent.subagents.child_run import _lease_child_credential

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    proxy_bare = "https://proxy.example.test/tenant"
    proxy_v1 = "https://proxy.example.test/tenant/v1"
    entry_cfg: dict = {"api": proxy_bare}
    if explicit_transport:
        entry_cfg["transport"] = explicit_transport
    cfg = {
        "model": {"provider": "opencode-go-bridge", "default": "kimi-k2.5", "openai_runtime": "auto"},
        "providers": {"opencode-go-bridge": entry_cfg},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("opencode-go-bridge", [
        PooledCredential(
            provider="opencode-go-bridge", id="c0", label="row0", source="manual",
            auth_type="api_key", access_token="sk-c0", priority=0, base_url=proxy_bare,
        ).to_dict(),
        PooledCredential(
            provider="opencode-go-bridge", id="c1", label="row1", source="manual",
            auth_type="api_key", access_token="sk-c1", priority=1, base_url=proxy_v1,
        ).to_dict(),
    ])
    rt = _runtime_agent_kwargs(
        rp.resolve_runtime_provider(requested="opencode-go-bridge", target_model="kimi-k2.5")
    )
    child = AIAgent(
        model="kimi-k2.5", **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (child.api_mode, child.base_url, child.api_key) == ("chat_completions", proxy_bare, "sk-c0")
        # Hold a lease on c0 so acquire_lease() hands out c1 (/tenant/v1) first.
        held = child._credential_pool.acquire_lease("c0")
        assert held == "c0"
        try:
            _, leased_id = _lease_child_credential(child)
            assert leased_id == "c0"
            assert child.base_url == proxy_bare
            assert str(child.client.base_url).rstrip("/") == proxy_bare
        finally:
            child._credential_pool.release_lease("c0")
    finally:
        child.release_clients()


@pytest.mark.parametrize("openai_runtime", ["codex_app_server", "auto"])
@pytest.mark.parametrize("beta_transport", ["chat_completions", "codex_app_server"])
def test_api_server_frozen_alpha_literal_u_keeps_anthropic_even_after_live_alpha_moves_to_v1_and_beta_takes_u(
    monkeypatch, openai_runtime, beta_transport
):
    """(P2 #1) Frozen snapshot where alpha literally declared U=https://opencode.ai/zen/go for
    Claude: after live alpha changes to U/v1 and beta takes U (chat or codex-only), an alias for
    the same model with api_key and repeated U must keep anthropic_messages on U (no chat
    downgrade, no ValueError)."""
    from hermes_cli import runtime_provider as rp

    url_u = "https://opencode.ai/zen/go"
    url_u_v1 = "https://opencode.ai/zen/go/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "claude-sonnet-4",
            "base_url": url_u,
            "openai_runtime": openai_runtime,
        },
        "providers": {
            "alpha": {"api": url_u, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    saved_rt = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:alpha", target_model="claude-sonnet-4")
    )
    # Live config mutates after snapshot: alpha moves to U/v1 and beta claims literal U.
    cfg["providers"]["alpha"]["api"] = url_u_v1
    cfg["providers"]["beta"] = {"api": url_u, "transport": beta_transport, "key_env": KEY_ENV}

    adapter = _new_adapter()
    for route in (
        {"model": "claude-sonnet-4", "api_key": "sk-alias-u"},
        {"model": "claude-sonnet-4", "base_url": url_u, "api_key": "sk-alias-u"},
    ):
        rt_copy = dict(saved_rt)
        adapter._select_agent_runtime(
            rt_copy, "claude-sonnet-4",
            requested_model=None, requested_provider=None, route=route,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
        )
        assert (rt_copy["api_mode"], rt_copy["base_url"], rt_copy["api_key"]) == (
            "anthropic_messages", url_u, "sk-alias-u",
        )


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_url_only_switch_to_beta_transfers_coherent_http_protocol_and_request_overrides(
    tmp_path, monkeypatch, openai_runtime
):
    """(P2 #2) Static Claude alpha=/zen/go/v1 (extra_body.top_k=7) + beta=/zen/go
    (transport=chat_completions, extra_body.top_k=42): a URL-only alias targeting beta=/zen/go
    must transfer beta's key, protocol (chat_completions), AND request_overrides (top_k=42 on
    real AIAgent._build_api_kwargs) in BOTH auto and codex_app_server modes."""
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ALPHA_EX_KEY", "sk-alpha-ex")
    monkeypatch.setenv("BETA_EX_KEY", "sk-beta-ex")
    url_a = "https://opencode.ai/zen/go/v1"
    url_b = "https://opencode.ai/zen/go"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "claude-sonnet-4",
            "base_url": url_a,
            "openai_runtime": openai_runtime,
        },
        "providers": {
            "alpha": {"api": url_a, "key_env": "ALPHA_EX_KEY", "extra_body": {"top_k": 7}},
            "beta": {
                "api": url_b,
                "transport": "chat_completions",
                "key_env": "BETA_EX_KEY",
                "extra_body": {"top_k": 42},
            },
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = _new_adapter()
    rt = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:alpha", target_model="claude-sonnet-4")
    )
    model, _, _, _ = adapter._select_agent_runtime(
        rt, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": url_b},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("chat_completions", url_b, "sk-beta-ex")
    agent = AIAgent(
        model=model, **rt,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent.api_mode, agent.base_url, agent.api_key) == ("chat_completions", url_b, "sk-beta-ex")
        api_kwargs = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
        assert (api_kwargs.get("extra_body") or {}).get("top_k") == 42
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["codex_app_server", "auto"])
@pytest.mark.parametrize("beta_transport", ["chat_completions", "codex_app_server", "bedrock_converse"])
def test_api_server_frozen_alpha_declared_v1_repeat_keeps_anthropic_after_live_move_and_beta_takeover(
    tmp_path, monkeypatch, openai_runtime, beta_transport
):
    """(P2 #1) Snapshot Claude on alpha declaring U/v1 (normalized to native U=/zen/go): after
    live alpha moves away and beta claims U/v1 (chat, codex-only, or bedrock_converse), an alias
    repeating literal declared U/v1 with api_key keeps (anthropic_messages, U) on real AIAgent."""
    from hermes_cli import runtime_provider as rp
    from run_agent import AIAgent

    url_u = "https://opencode.ai/zen/go"
    url_u_v1 = "https://opencode.ai/zen/go/v1"
    moved_url = "https://moved-elsewhere.example.test/v1"
    cfg: dict = {
        "model": {
            "provider": "custom:alpha",
            "default": "claude-sonnet-4",
            "base_url": url_u_v1,
            "openai_runtime": openai_runtime,
        },
        "providers": {
            "alpha": {"api": url_u_v1, "key_env": KEY_ENV},
        },
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    saved_rt = _api_runtime_kwargs(
        rp.resolve_runtime_provider(requested="custom:alpha", target_model="claude-sonnet-4")
    )
    cfg["providers"]["alpha"]["api"] = moved_url
    cfg["providers"]["beta"] = {"api": url_u_v1, "transport": beta_transport, "key_env": KEY_ENV}

    adapter = _new_adapter()
    rt_copy = dict(saved_rt)
    model, _, _, _ = adapter._select_agent_runtime(
        rt_copy, "claude-sonnet-4",
        requested_model=None, requested_provider=None,
        route={"model": "claude-sonnet-4", "base_url": url_u_v1, "api_key": "sk-alias-v1"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_copy["api_mode"], rt_copy["base_url"], rt_copy["api_key"]) == (
        "anthropic_messages", url_u, "sk-alias-v1",
    )
    agent = AIAgent(
        model=model, **rt_copy,
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert (agent.api_mode, agent._anthropic_base_url, agent.api_key) == (
            "anthropic_messages", url_u, "sk-alias-v1",
        )
    finally:
        agent.release_clients()


@pytest.mark.parametrize("beta_transport", ["bedrock_converse", "codex_app_server"])
def test_api_server_auto_http_rejects_non_http_target_transport_before_touching_pool(
    tmp_path, monkeypatch, beta_transport
):
    """(P2 #2) Starting from plain HTTP alpha (openai_runtime=auto), a model_routes alias
    targeting B owned by a non-HTTP entry (bedrock_converse or codex_app_server) must fail
    closed BEFORE pool/credential selection (request_count stays [0, 0])."""
    from agent.credential_pool import load_pool
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    beta_url = "https://non-http-target.example.test/v1"
    cfg = {
        "model": {
            "provider": "custom:alpha",
            "default": "corp/gpt-5.4",
            "base_url": RELAY_URL,
            "openai_runtime": "auto",
        },
        "providers": {
            "alpha": {"api": RELAY_URL, "key_env": KEY_ENV},
            "beta": {"api": beta_url, "transport": beta_transport},
        },
        "credential_pool_strategies": {"beta": "round_robin"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _seed_pool("beta", ["sk-b1", "sk-b2"], beta_url)

    adapter = _new_adapter()
    for route in (
        {"model": "corp/gpt-5.4", "base_url": beta_url, "api_key": "sk-alias"},
        {"model": "corp/gpt-5.4", "base_url": beta_url},
    ):
        rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="custom:alpha"))
        assert rt["api_mode"] == "chat_completions"
        with pytest.raises(ValueError, match=beta_transport):
            adapter._select_agent_runtime(
                rt, "corp/gpt-5.4",
                requested_model=None, requested_provider=None, route=route,
                session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
            )

    pool = load_pool("beta")
    assert pool is not None
    assert [entry.request_count for entry in pool.entries()] == [0, 0]


def test_api_server_fallback_explicit_url_allows_alias_back_to_entry_declared_url(tmp_path, monkeypatch):
    """When fallback_providers launches custom:alpha on explicit base_url=B while providers.alpha
    declares A, codex_native_route must record pre-normalization input B (not A) so an alias
    explicitly setting base_url=A switches the real APIServerAdapter._create_agent HTTP SDK to A."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    url_a = "https://alpha-declared.example.test/v1"
    url_b = "https://alpha-fallback.example.test/v1"
    cfg = {
        "model": {"provider": "anthropic", "default": "claude-sonnet-4", "openai_runtime": "auto"},
        "providers": {"alpha": {"api": url_a}},
        "fallback_providers": [{"provider": "custom:alpha", "model": "corp/gpt-5.4", "base_url": url_b}],
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    rt, fb = rp.resolve_runtime_with_fallback(cfg, requested="anthropic", target_model="claude-sonnet-4")
    assert fb is not None and rt["base_url"] == url_b
    assert rt["codex_native_route"] == ("chat_completions", url_b, url_b)

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = adapter._create_agent(route={"base_url": url_a})
    try:
        assert agent.api_mode == "chat_completions"
        assert agent.base_url == url_a
        assert str(agent.client.base_url).rstrip("/") == url_a
    finally:
        agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_api_server_plugin_registered_http_transport_accepts_alias_api_key(tmp_path, monkeypatch, openai_runtime):
    """A plugin HTTP transport registered via agent.transports.register_transport (e.g.
    DialectTransport(ChatCompletionsTransport)) must be treated as HTTP-compatible for
    model_routes api_key overrides, while a BedrockTransport subclass stays rejected."""
    from agent.chat_completion_helpers import _build_api_kwargs_for_mode
    from agent.transports import _REGISTRY, register_transport
    from agent.transports.bedrock import BedrockTransport
    from agent.transports.chat_completions import ChatCompletionsTransport
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    class DialectTransport(ChatCompletionsTransport):
        api_mode = "example_dialect_r16"

    class CustomBedrockTransport(BedrockTransport):
        api_mode = "example_bedrock_r16"

    register_transport("example_dialect_r16", DialectTransport)
    register_transport("example_bedrock_r16", CustomBedrockTransport)
    try:
        home = tmp_path / "hermes-home"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        cfg = {
            "model": {
                "provider": "custom:bridge", "default": "example-model",
                "base_url": RELAY_URL, "openai_runtime": openai_runtime,
            },
            "providers": {
                "bridge": {"api": RELAY_URL, "transport": "example_dialect_r16", "key_env": KEY_ENV},
                "aws_custom": {"api": "https://aws-custom.example.test/v1", "transport": "example_bedrock_r16"},
            },
        }
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
        for route in ({"api_key": "sk-alias-dialect"}, {"provider": "bridge", "api_key": "sk-alias-dialect"}):
            agent = adapter._create_agent(route=route)
            try:
                assert agent.api_mode == "example_dialect_r16"
                assert agent.base_url == RELAY_URL
                assert str(agent.client.base_url).rstrip("/") == RELAY_URL
                assert agent.api_key == "sk-alias-dialect"
                assert agent.client.api_key == "sk-alias-dialect"
                built = _build_api_kwargs_for_mode(agent, [{"role": "user", "content": "hi"}], [])
                assert built["model"] == "example-model"
            finally:
                agent.release_clients()

        with pytest.raises(ValueError, match="example_bedrock_r16"):
            adapter._create_agent(route={"provider": "aws_custom", "api_key": "sk-ignored"})
    finally:
        _REGISTRY.pop("example_dialect_r16", None)
        _REGISTRY.pop("example_bedrock_r16", None)


def test_api_server_builtin_bedrock_rejects_alias_api_key_except_mantle(tmp_path, monkeypatch):
    """Built-in provider=bedrock on bedrock_converse rejects an alias api_key (which boto3 would
    silently ignore), while keyless Bedrock routes and Mantle HTTP bearer routes keep working."""
    from hermes_cli import runtime_provider as rp

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    cfg = {
        "model": {"provider": "bedrock", "default": "amazon.nova-pro-v1:0", "openai_runtime": "auto"},
        "bedrock": {"region": "us-east-1"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = _new_adapter()
    for route in (
        {"api_key": "sk-ignored"},
        {"provider": "bedrock", "model": "amazon.nova-pro-v1:0", "api_key": "sk-ignored"},
    ):
        rt = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="bedrock", target_model="amazon.nova-pro-v1:0"))
        with pytest.raises(ValueError, match="bedrock_converse"):
            adapter._select_agent_runtime(
                rt, "amazon.nova-pro-v1:0",
                requested_model=None, requested_provider=None, route=route,
                session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
            )

    rt_ok = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="bedrock", target_model="amazon.nova-pro-v1:0"))
    adapter._select_agent_runtime(
        rt_ok, "amazon.nova-pro-v1:0",
        requested_model=None, requested_provider=None, route={"provider": "bedrock", "model": "amazon.nova-pro-v1:0"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert rt_ok["api_mode"] == "bedrock_converse"

    rt_mantle = _api_runtime_kwargs(rp.resolve_runtime_provider(requested="bedrock", target_model="amazon.nova-pro-v1:0"))
    adapter._select_agent_runtime(
        rt_mantle, "amazon.nova-pro-v1:0",
        requested_model=None, requested_provider=None,
        route={"provider": "bedrock", "model": "openai.gpt-5.4", "api_key": "sk-mantle-bearer"},
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None,
    )
    assert (rt_mantle["api_mode"], rt_mantle["api_key"]) == ("codex_responses", "sk-mantle-bearer")


def test_api_server_bedrock_default_url_only_alias_to_custom_anthropic_transfers_provider(tmp_path, monkeypatch):
    """Default bedrock/openai.gpt-5.4 (Mantle) + URL-only alias targeting providers.beta
    (transport=anthropic_messages on B) must transfer runtime provider/requested_provider to
    custom/custom:beta BEFORE the key check and AIAgent creation, so both keyless and keyed
    aliases construct an Anthropic HTTP client on B instead of AnthropicBedrock or ValueError."""
    from gateway import run as gateway_run
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("BETA_ANTH_KEY", "sk-beta-anth")
    beta_url = "https://beta-anth.example.test"
    cfg = {
        "model": {"provider": "bedrock", "default": "openai.gpt-5.4", "openai_runtime": "auto"},
        "bedrock": {"region": "us-east-1"},
        "providers": {
            "beta": {"api": beta_url, "transport": "anthropic_messages", "key_env": "BETA_ANTH_KEY"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    for route, expected_key in (
        ({"base_url": beta_url}, "sk-beta-anth"),
        ({"base_url": beta_url, "api_key": "sk-alias-anth"}, "sk-alias-anth"),
        ({"provider": "custom:beta", "api_key": "sk-alias-anth"}, "sk-alias-anth"),
    ):
        agent = adapter._create_agent(route=route)
        try:
            assert (agent.provider, agent.requested_provider, agent.api_mode) == (
                "custom", "custom:beta", "anthropic_messages",
            )
            assert agent._anthropic_base_url == beta_url
            assert str(agent._anthropic_client.base_url).rstrip("/") == beta_url
            assert agent.api_key == expected_key
            assert type(agent._anthropic_client).__name__ == "Anthropic"
        finally:
            agent.release_clients()


@pytest.mark.parametrize("openai_runtime", ["auto", "codex_app_server"])
def test_boot_hook_direct_resolve_runtime_agent_kwargs_constructs_real_agent(tmp_path, monkeypatch, openai_runtime):
    """External callers like the official boot-md hook call ``AIAgent(**_resolve_runtime_agent_kwargs())``
    directly without going through APIServerAdapter._select_agent_runtime; both gateway resolvers
    must omit internal ``codex_native_route`` by default while ``include_route_metadata=True`` and
    ``route_metadata_scope()`` expose it for API route selectors."""
    from gateway import run as gateway_run
    from hermes_cli.route_transport_override import route_metadata_scope
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    cfg = {
        "model": {
            "provider": "custom:alpha", "default": "corp/gpt-5.4",
            "base_url": RELAY_URL, "openai_runtime": openai_runtime,
        },
        "providers": {"alpha": {"api": RELAY_URL, "key_env": KEY_ENV}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    for kwargs in (
        gateway_run._resolve_runtime_agent_kwargs(),
        gateway_run._resolve_runtime_agent_kwargs_for_provider("custom:alpha", target_model="corp/gpt-5.4"),
    ):
        assert "codex_native_route" not in kwargs
        agent = AIAgent(
            model="corp/gpt-5.4", **kwargs,
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            assert agent.api_mode == ("codex_app_server" if openai_runtime == "codex_app_server" else "chat_completions")
        finally:
            agent.release_clients()

    assert gateway_run._resolve_runtime_agent_kwargs(include_route_metadata=True).get("codex_native_route") is not None
    with route_metadata_scope():
        assert gateway_run._resolve_runtime_agent_kwargs().get("codex_native_route") is not None
        assert gateway_run._resolve_runtime_agent_kwargs_for_provider("custom:alpha").get("codex_native_route") is not None
