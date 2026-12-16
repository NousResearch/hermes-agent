"""Runtime provider resolution: model.openai_runtime overlay, the ``openai`` alias, and launch keys."""

from types import SimpleNamespace

import pytest

from hermes_cli import runtime_provider as rp


# ── model.openai_runtime: codex_app_server on every ladder rung (#115169) ─────────────────

_CODEX_STORE_CREDS = {"base_url": "https://chatgpt.com/backend-api/codex", "api_key": "tok",
                      "source": "hermes-auth-store", "last_refresh": 1}


def _codex_rung(monkeypatch, rung: str) -> dict:
    """Isolate one openai-codex ladder rung; returns the kwargs for resolve_runtime_provider."""
    monkeypatch.setattr(rp, "resolve_codex_runtime_credentials", lambda: dict(_CODEX_STORE_CREDS))
    if rung == "pool":
        entry = SimpleNamespace(api_key="tok", runtime_api_key="tok", base_url="", source="pool")
        monkeypatch.setattr(rp, "load_pool", lambda _p: SimpleNamespace(
            has_credentials=lambda: True, select=lambda model=None: entry))
        monkeypatch.setattr(rp, "credential_pool_matches_provider", lambda *a, **k: True)
        return {}
    monkeypatch.setattr(rp, "load_pool", lambda _p: SimpleNamespace(has_credentials=lambda: False))
    return {"explicit_api_key": "sk-explicit"} if rung == "explicit" else {}


@pytest.mark.parametrize("rung", ["pool", "oauth", "explicit"])
def test_openai_runtime_codex_app_server_applies_on_every_rung(monkeypatch, rung):
    """#115169: the opt-in was applied only inside the credential-pool rung, so the OAuth-store
    and explicit --api-key/--base-url rungs silently resolved codex_responses."""
    kwargs = _codex_rung(monkeypatch, rung)
    monkeypatch.setattr(rp, "_get_model_config", lambda: {
        "provider": "openai-codex", "default": "gpt-5.5", "openai_runtime": "codex_app_server"})

    resolved = rp.resolve_runtime_provider(requested="openai-codex", **kwargs)

    assert resolved["provider"] == "openai-codex"
    assert resolved["api_mode"] == "codex_app_server"


@pytest.mark.parametrize("rung", ["pool", "oauth", "explicit"])
@pytest.mark.parametrize("openai_runtime", [None, "auto"])
def test_openai_runtime_unset_keeps_wire_api_mode(monkeypatch, rung, openai_runtime):
    kwargs = _codex_rung(monkeypatch, rung)
    model_cfg = {"provider": "openai-codex", "default": "gpt-5.5"}
    if openai_runtime is not None:
        model_cfg["openai_runtime"] = openai_runtime
    monkeypatch.setattr(rp, "_get_model_config", lambda: model_cfg)

    assert rp.resolve_runtime_provider(requested="openai-codex", **kwargs)["api_mode"] == "codex_responses"


def test_openai_runtime_codex_app_server_survives_the_openai_to_custom_alias_expansion(monkeypatch):
    """``provider: openai`` expands to the anonymous ``custom`` runtime (#116055) before the overlay runs;
    the overlay must judge the name the user configured, or the documented ``openai`` opt-in is a silent no-op."""
    monkeypatch.setattr(rp, "load_pool", lambda _p: SimpleNamespace(has_credentials=lambda: False))
    monkeypatch.setattr(rp, "_get_model_config", lambda: {
        "provider": "openai", "default": "gpt-5.5-codex", "openai_runtime": "codex_app_server"})

    resolved = rp.resolve_runtime_provider(requested="openai", explicit_api_key="sk-explicit")

    assert resolved["provider"] == "custom"  # the alias expansion itself is unchanged
    assert resolved["api_mode"] == "codex_app_server"


@pytest.mark.parametrize("requested", ["alpha", "custom:alpha"])
def test_openai_runtime_codex_app_server_logs_once_and_pins_named_custom_provider(monkeypatch, caplog, requested):
    """Named custom providers use the shared post-ladder overlay: one INFO log on rewrite and a pinned
    codex modelProvider id; ``auto``/unset leaves wire api_mode untouched."""
    config = {
        "model": {"provider": requested, "default": "corp/gpt-5.4", "openai_runtime": "codex_app_server"},
        "providers": {"alpha": {"api": "https://relay.example/v1", "api_key": "sk-alpha"}},
    }
    monkeypatch.setattr(rp, "load_config", lambda: config)
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)

    with caplog.at_level("INFO", logger="hermes_cli.runtime_provider"):
        resolved = rp.resolve_runtime_provider(requested=requested)

    assert (resolved["provider"], resolved["requested_provider"], resolved["api_mode"]) == (
        "custom", requested, "codex_app_server",
    )
    assert resolved.get("codex_model_provider") == "alpha"
    override_logs = [r for r in caplog.records if "model.openai_runtime=codex_app_server overrides" in r.getMessage()]
    assert len(override_logs) == 1

    caplog.clear()
    config["model"]["openai_runtime"] = "auto"
    with caplog.at_level("INFO", logger="hermes_cli.runtime_provider"):
        auto_resolved = rp.resolve_runtime_provider(requested=requested)
    assert auto_resolved["api_mode"] == "chat_completions"
    assert "codex_model_provider" not in auto_resolved
    assert not [r for r in caplog.records if "model.openai_runtime=codex_app_server overrides" in r.getMessage()]


def test_named_custom_pool_hit_keeps_requested_provider_and_codex_overlay(monkeypatch):
    """A pooled named custom provider keeps requested_provider on the raw custom resolver and
    receives the codex_app_server overlay + pinned modelProvider id."""
    from hermes_cli.runtime_provider_custom import _resolve_named_custom_runtime

    config = {
        "model": {"provider": "alpha", "default": "gpt-5.4", "openai_runtime": "codex_app_server"},
        "providers": {"alpha": {"api": "https://relay.example/v1"}},
    }
    monkeypatch.setattr(rp, "load_config", lambda: config)
    monkeypatch.setattr(
        rp,
        "_try_resolve_from_custom_pool",
        lambda base_url, provider_label, api_mode=None, provider_name=None: {
            "provider": provider_label,
            "api_mode": api_mode or "chat_completions",
            "base_url": base_url,
            "api_key": "sk-pooled",
            "source": "pool:custom:alpha",
        },
    )

    raw = _resolve_named_custom_runtime(requested_provider="alpha", config=config)
    assert raw is not None and raw.get("requested_provider") == "alpha"

    resolved = rp.resolve_runtime_provider(requested="alpha")
    assert (resolved["provider"], resolved["requested_provider"], resolved["api_mode"]) == (
        "custom", "alpha", "codex_app_server",
    )
    assert resolved.get("codex_model_provider") == "alpha"


# ── #116055: ``provider: openai`` means the same thing on both auxiliary paths ──────────────────

def test_openai_alias_resolves_identically_on_runtime_and_aux_client_paths(monkeypatch):
    """background_review/curator/MoA (resolve_runtime_provider) and compression/vision/title
    (_resolve_task_provider_model) must land on the same endpoint for the same aux block."""
    from agent import auxiliary_client as aux
    block = {"provider": "openai", "model": "review-model", "base_url": "https://gateway.example/v1", "api_key": "gw-key"}
    monkeypatch.setattr(aux, "_get_auxiliary_task_config", lambda task: block if task == "background_review" else {})
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": "custom:mylocal", "default": "local-main"})

    aux_provider, _aux_model, aux_base, aux_key, _ = aux._resolve_task_provider_model("background_review")
    runtime = rp.resolve_runtime_provider(requested=block["provider"], target_model=block["model"],
                                          explicit_api_key=block["api_key"], explicit_base_url=block["base_url"])

    assert (aux_provider, aux_base, aux_key) == ("custom", "https://gateway.example/v1", "gw-key")
    assert (runtime["provider"], runtime["base_url"], runtime["api_key"]) == (aux_provider, aux_base, aux_key)


def test_openai_alias_without_base_url_pairs_openai_key_with_openai_base_url(monkeypatch):
    """No aux base_url: the alias lands on OPENAI_BASE_URL (the proxy the key was issued for) and the
    runtime path pairs OPENAI_API_KEY with it instead of sending a placeholder key to the proxy."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm-proxy.corp.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proxy-issued")
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": "custom:mylocal", "default": "local-main"})

    runtime = rp.resolve_runtime_provider(requested="openai", target_model="gpt-x")

    assert (runtime["provider"], runtime["base_url"], runtime["api_key"]) == ("custom", "https://llm-proxy.corp.example/v1", "sk-proxy-issued")


def test_bare_custom_explicit_launch_key_wins_over_custom_pool(monkeypatch):
    """R2-M1: on the bare-custom terminal rung a launch ``--api-key`` must not be replaced by a
    pooled credential for the same URL (named-custom and direct-alias already honour it)."""
    from hermes_cli.runtime_provider_backends import _resolve_openrouter_runtime

    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": "custom"})
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: {
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_key": "sk-pooled", "source": "pool"})
    resolved = _resolve_openrouter_runtime(requested_provider="custom", explicit_api_key="sk-launch-explicit",
                                           explicit_base_url="http://127.0.0.1:9/v1")
    assert resolved["api_key"] == "sk-launch-explicit"


def test_codex_overlay_looks_up_named_custom_provider_once(monkeypatch):
    """_apply_codex_app_server_overlay must read the named custom provider entry once (not 3x via
    codex_model_provider_id re-lookups) when pinning codex_model_provider."""
    url = "https://relay.example.test/v1"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": url, "openai_runtime": "codex_app_server"},
        "providers": {"alpha": {"api": url, "api_key": "sk-alpha"}},
    }
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    calls: list[str] = []
    real_get = rp._get_named_custom_provider

    def _counting_get(name, *args, **kwargs):
        calls.append(name)
        return real_get(name, *args, **kwargs)

    monkeypatch.setattr(rp, "_get_named_custom_provider", _counting_get)
    runtime = {
        "provider": "custom", "requested_provider": "custom:alpha",
        "base_url": url, "api_key": "sk-alpha", "api_mode": "chat_completions",
        "source": "custom_provider:alpha",
    }
    out = rp._apply_codex_app_server_overlay(runtime, model_cfg=cfg["model"], requested_provider="custom:alpha")
    assert (out["api_mode"], out["codex_model_provider"]) == ("codex_app_server", "alpha")
    assert calls == ["custom:alpha"]


def test_claude_opencode_snapshot_and_override_restore_keep_opencode_pool_over_chat_only_neighbor(
    tmp_path, monkeypatch,
):
    """(R38 #1) Claude on ``custom:office`` resolves ``opencode-go-a`` (``anthropic_messages``,
    ``/tenant`` from declared ``/tenant/v1``) alongside explicit ``chat_completions`` neighbor
    ``plain`` at ``/tenant``: both ``_snapshot_primary_runtime`` and ``_session_override_ready_for_api``
    must keep ``opencode-go-a`` instead of snapping to incompatible ``plain``."""
    import json
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, load_runtime_pool, runtime_entry_owner
    from gateway.run_turn_prepare import _session_override_ready_for_api
    from hermes_cli.auth import write_credential_pool

    t_bare = "https://proxy-r38-1.example.test/tenant"
    t_v1 = "https://proxy-r38-1.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:office", "default": "claude-sonnet-4-5", "base_url": t_bare},
        "providers": {
            "opencode-go-a": {"name": "Office", "api": t_v1},
            "plain": {"name": "Office", "api": t_bare, "transport": "chat_completions"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("opencode-go-a", [PooledCredential(
        provider="opencode-go-a", id="oc1", label="oc", source="manual",
        auth_type="api_key", access_token="sk-oc-a", priority=0, base_url=t_v1,
    ).to_dict()])
    write_credential_pool("plain", [PooledCredential(
        provider="plain", id="pl1", label="pl", source="manual",
        auth_type="api_key", access_token="sk-plain", priority=0, base_url=t_bare,
    ).to_dict()])

    rt = rp.resolve_runtime_provider(requested="custom:office", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", t_bare, "sk-oc-a")
    assert rt["credential_pool"] is not None and rt["credential_pool"].provider == "opencode-go-a"

    owner = runtime_entry_owner(
        "custom", "custom:office", t_bare,
        api_mode="anthropic_messages", pool_provider=rt["credential_pool"].provider,
    )
    assert owner is not None and owner["provider_key"] == "opencode-go-a"
    restored = load_runtime_pool(
        "custom", t_bare, "custom:office",
        snapshot={SNAPSHOT_OWNER_KEY: owner, "api_mode": "anthropic_messages"},
    )
    assert restored is not None and restored.provider == "opencode-go-a"

    override = {
        "provider": "custom", "requested_provider": "custom:office",
        "base_url": t_bare, "api_mode": "anthropic_messages", "api_key": "sk-oc-a",
        "credential_pool": None,
    }
    rk: dict = {}
    assert _session_override_ready_for_api(override, rk) is True
    assert rk["credential_pool"] is not None and rk["credential_pool"].provider == "opencode-go-a"


def test_cold_custom_catalog_bare_opencode_provider_never_fetches_models_dev(tmp_path, monkeypatch):
    """(R38 #2) Cold ``_custom_catalog`` with bare ``provider='office'``,
    ``name='opencode-go-local'``, and ``model.default='team/chat'`` must check aggregator status
    cache-only and never call ``models_dev.fetch_models_dev`` or OpenRouter catalog endpoints."""
    import json
    from agent import models_dev
    from hermes_cli import model_catalog, models as models_mod

    url = "https://proxy-r38-2.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("R38_OFFICE_KEY", "sk-r38-office")
    cfg = {
        "model": {"provider": "office", "default": "team/chat", "base_url": url},
        "providers": {"office": {"name": "opencode-go-local", "api": url, "key_env": "R38_OFFICE_KEY"}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    def _forbid(*a, **k):
        raise AssertionError(f"Unexpected network fetch: {a} {k}")

    monkeypatch.setattr(models_dev, "fetch_models_dev", _forbid)
    monkeypatch.setattr(model_catalog, "get_curated_openrouter_models", _forbid)
    monkeypatch.setattr(models_mod, "_fetch_live_catalog_index", _forbid)
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(models_mod, "fetch_api_models", lambda key, u, api_mode=None: seen.append((key, u)) or ["team/chat"])

    assert models_mod._custom_catalog("custom", True) == ["team/chat"]
    assert seen == [("sk-r38-office", url)]


def test_catalog_probe_uses_models_normalize_provider_for_kimi_prefix_parity(tmp_path, monkeypatch):
    """(R38 #3) ``kimi/claude-sonnet-4`` on ``providers['kimi-coding']`` (``name='opencode-go'``)
    must normalize ``kimi`` -> ``kimi-coding`` via ``models.normalize_provider`` (matching
    ``resolve_startup_model_route``) so both inference and catalog select ``manual-v1``."""
    import json
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import write_credential_pool
    from hermes_cli.model_switch import resolve_startup_model_route
    from hermes_cli.runtime_provider_custom import main_endpoint_probe_selection

    t_bare = "https://proxy-r38-3.example.test/tenant"
    t_v1 = "https://proxy-r38-3.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:kimi-coding", "default": "kimi/claude-sonnet-4", "base_url": t_bare},
        "providers": {
            "other": {"name": "opencode-go", "api": "https://other-r38-3.example.test/v1"},
            "kimi-coding": {"name": "opencode-go", "api": t_bare},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:opencode-go", [PooledCredential(
        provider="custom:opencode-go", id="m-v1", label="manual-v1", source="manual",
        auth_type="api_key", access_token="sk-kimi-oc-v1", priority=0, base_url=t_v1,
    ).to_dict()])

    route = resolve_startup_model_route(
        "kimi/claude-sonnet-4", current_provider="custom:kimi-coding",
        user_providers=cfg["providers"], alias_config=cfg,
    )
    assert route is not None and (route.provider, route.model) == ("kimi-coding", "claude-sonnet-4")
    rt = rp.resolve_runtime_provider(requested=route.provider, target_model=route.model)
    assert rt["api_key"] == "sk-kimi-oc-v1"
    assert main_endpoint_probe_selection(cfg["model"], t_bare) == "sk-kimi-oc-v1"


def test_invalid_baseurl_falls_back_to_valid_api_in_entry_url_and_session_policy(tmp_path, monkeypatch):
    """(R38 #4) With invalid ``baseUrl`` and valid ``api`` on ``alpha`` alongside ``beta`` on
    the same URL, ``_entry_url`` skips invalid ``baseUrl`` (matching ``_pick_provider_base_url``)
    so re-picking the same URL keeps ``custom:alpha`` / ``anthropic_messages``."""
    import json
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.runtime_provider_custom import _entry_url

    url_b = "https://proxy-r38-4.example.test/beta"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:alpha", "default": "corp/gpt-5.4", "base_url": url_b},
        "providers": {
            "alpha": {
                "name": "Shared", "baseUrl": "not-a-valid-url", "api": url_b,
                "default_model": "corp/gpt-5.4", "transport": "anthropic_messages",
            },
            "beta": {
                "name": "Shared", "api": url_b,
                "default_model": "corp/gpt-5.4", "transport": "responses",
            },
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    assert _entry_url(cfg["providers"]["alpha"]) == url_b

    policy = build_policy({"provider": "custom", "base_url": url_b, "model": "corp/gpt-5.4"}, cfg)
    rt, _ = route_runtime(policy, json.loads(policy.config_json), "corp/gpt-5.4", None)
    assert (rt["requested_provider"], rt["base_url"], rt["api_mode"]) == ("custom:alpha", url_b, "anthropic_messages")


@pytest.mark.parametrize("plain_transport", ["chat_completions", None], ids=["explicit-chat", "implicit-chat"])
@pytest.mark.parametrize("opencode_first", [True, False], ids=["opencode-first", "plain-first"])
def test_switch_model_and_restore_keep_opencode_pool_over_plain_neighbor(
    tmp_path, monkeypatch, plain_transport, opencode_first,
):
    """(R39 #1/#2) Real ``AIAgent.switch_model`` to Claude on ``custom:office`` (``/tenant``,
    ``anthropic_messages``) alongside ``plain`` on ``/tenant`` (with explicit or omitted
    ``transport``) must attach ``opencode-go-a``, record it in ``_primary_runtime``, and keep
    it across fallback + ``_restore_primary_runtime`` — including same-URL mode switches."""
    import json
    from agent.credential_pool import CredentialPool, PooledCredential
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://proxy-r39-sw.example.test/tenant"
    t_v1 = "https://proxy-r39-sw.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    plain_entry = {"name": "Office", "api": t_bare}
    if plain_transport:
        plain_entry["transport"] = plain_transport
    oc_entry = {"name": "Office", "api": t_v1}
    providers = (
        {"opencode-go-a": oc_entry, "plain": plain_entry}
        if opencode_first
        else {"plain": plain_entry, "opencode-go-a": oc_entry}
    )
    cfg = {
        "model": {"provider": "custom:office", "default": "claude-sonnet-4-5", "base_url": t_bare},
        "providers": providers,
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("opencode-go-a", [PooledCredential(
        provider="opencode-go-a", id="oc1", label="oc", source="manual",
        auth_type="api_key", access_token="sk-oc-switch", priority=0, base_url=t_v1,
    ).to_dict()])
    write_credential_pool("plain", [PooledCredential(
        provider="plain", id="pl1", label="pl", source="manual",
        auth_type="api_key", access_token="sk-plain-switch", priority=0, base_url=t_bare,
    ).to_dict()])

    agent = AIAgent(
        model="glm-5",
        provider="custom",
        requested_provider="custom:office",
        api_key="sk-plain-switch",
        base_url=t_bare,
        api_mode="chat_completions",
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        # Same URL (/tenant), same requested_provider (custom:office), only api_mode flips to anthropic_messages.
        agent.switch_model(
            new_model="claude-sonnet-4-5",
            new_provider="custom:office",
            api_key="sk-oc-switch",
            base_url=t_bare,
            api_mode="anthropic_messages",
            requested_provider="custom:office",
        )
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert agent._primary_runtime[SNAPSHOT_OWNER_KEY]["provider_key"] == "opencode-go-a"

        # Simulate cross-provider fallback turn onto OpenRouter, then restore primary runtime.
        agent._fallback_activated = True
        agent._rate_limited_until = 0
        agent.provider = "openrouter"
        agent.requested_provider = "openrouter"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_mode = "chat_completions"
        agent._credential_pool = CredentialPool("openrouter", [])
        assert agent._restore_primary_runtime() is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert (agent.api_key, agent.base_url, agent.api_mode) == ("sk-oc-switch", t_bare, "anthropic_messages")
    finally:
        agent.release_clients()


@pytest.mark.parametrize("opencode_first", [True, False], ids=["opencode-first", "plain-first"])
def test_session_override_ready_attaches_opencode_pool_when_plain_omits_transport(
    tmp_path, monkeypatch, opencode_first,
):
    """(R39 #2) Even when ``plain`` on ``/tenant`` omits ``transport`` (so its effective wire
    mode is ``chat_completions``), ``_session_override_ready_for_api`` with ``anthropic_messages``
    must attach ``opencode-go-a`` while ``chat_completions`` attaches ``plain``."""
    import json
    from agent.credential_pool import PooledCredential
    from gateway.run_turn_prepare import _session_override_ready_for_api
    from hermes_cli.auth import write_credential_pool

    t_bare = "https://proxy-r39-ov.example.test/tenant"
    t_v1 = "https://proxy-r39-ov.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    oc_entry = {"name": "Office", "api": t_v1}
    plain_entry = {"name": "Office", "api": t_bare}
    providers = (
        {"opencode-go-a": oc_entry, "plain": plain_entry}
        if opencode_first
        else {"plain": plain_entry, "opencode-go-a": oc_entry}
    )
    (home / "config.yaml").write_text(json.dumps({"providers": providers}), encoding="utf-8")
    write_credential_pool("opencode-go-a", [PooledCredential(
        provider="opencode-go-a", id="oc1", label="oc", source="manual",
        auth_type="api_key", access_token="sk-oc-ov", priority=0, base_url=t_v1,
    ).to_dict()])
    write_credential_pool("plain", [PooledCredential(
        provider="plain", id="pl1", label="pl", source="manual",
        auth_type="api_key", access_token="sk-plain-ov", priority=0, base_url=t_bare,
    ).to_dict()])

    rk_claude: dict = {}
    assert _session_override_ready_for_api({
        "provider": "custom", "requested_provider": "custom:office",
        "base_url": t_bare, "api_mode": "anthropic_messages", "api_key": "sk-oc-ov",
        "credential_pool": None,
    }, rk_claude) is True
    assert rk_claude["credential_pool"] is not None and rk_claude["credential_pool"].provider == "opencode-go-a"

    rk_chat: dict = {}
    assert _session_override_ready_for_api({
        "provider": "custom", "requested_provider": "custom:office",
        "base_url": t_bare, "api_mode": "chat_completions", "api_key": "sk-plain-ov",
        "credential_pool": None,
    }, rk_chat) is True
    assert rk_chat["credential_pool"] is not None and rk_chat["credential_pool"].provider == "plain"


def test_codex_app_server_opencode_init_switch_override_and_restore_keep_opencode_owner(
    tmp_path, monkeypatch,
):
    """(R39 codex/restore) Under ``model.openai_runtime: codex_app_server`` with ``opencode-go-a``
    (``/tenant/v1``) and ``plain`` (``/tenant``, no ``transport``) sharing ``Office``, ``AIAgent``
    init, ``switch_model``, ``_session_override_ready_for_api``, and ``_restore_primary_runtime``
    must keep ``opencode-go-a`` as pool owner, keep ``base_url=/tenant``, and restore the pin."""
    import json
    from agent.codex_runtime import _codex_model_provider
    from agent.credential_pool import CredentialPool, PooledCredential
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY
    from gateway.run_turn_prepare import _session_override_ready_for_api
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://proxy-r39-codex.example.test/tenant"
    t_v1 = "https://proxy-r39-codex.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {
            "provider": "custom:office", "default": "claude-sonnet-4-5",
            "base_url": t_bare, "openai_runtime": "codex_app_server",
        },
        "providers": {
            "opencode-go-a": {"name": "Office", "api": t_v1},
            "plain": {"name": "Office", "api": t_bare},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("opencode-go-a", [PooledCredential(
        provider="opencode-go-a", id="oc1", label="oc", source="manual",
        auth_type="api_key", access_token="sk-oc-codex", priority=0, base_url=t_v1,
    ).to_dict()])
    write_credential_pool("plain", [PooledCredential(
        provider="plain", id="pl1", label="pl", source="manual",
        auth_type="api_key", access_token="sk-plain-codex", priority=0, base_url=t_bare,
    ).to_dict()])

    rt = rp.resolve_runtime_provider(requested="custom:office", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["codex_model_provider"]) == (
        "codex_app_server", t_bare, "opencode-go-a",
    )
    assert rt["credential_pool"] is not None and rt["credential_pool"].provider == "opencode-go-a"

    agent = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt["provider"],
        requested_provider=rt["requested_provider"],
        codex_model_provider=rt["codex_model_provider"],
        api_key=rt["api_key"],
        base_url=rt["base_url"],
        api_mode=rt["api_mode"],
        credential_pool=rt["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert agent._primary_runtime[SNAPSHOT_OWNER_KEY]["provider_key"] == "opencode-go-a"
        assert agent._primary_runtime["codex_model_provider_pin"] == ("custom:office", "opencode-go-a")
        assert _codex_model_provider(agent) == "opencode-go-a"

        # Switch away to plain chat, then switch back to codex_app_server on opencode-go-a.
        agent.switch_model(
            new_model="glm-5", new_provider="custom", requested_provider="custom:office",
            api_key="sk-plain-codex", base_url=t_bare, api_mode="chat_completions",
        )
        assert agent._credential_pool is not None and agent._credential_pool.provider == "plain"

        agent.switch_model(
            new_model="claude-sonnet-4-5", new_provider="custom", requested_provider="custom:office",
            api_key="sk-oc-codex", base_url=t_bare, api_mode="codex_app_server",
            codex_model_provider="opencode-go-a",
        )
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert agent._primary_runtime[SNAPSHOT_OWNER_KEY]["provider_key"] == "opencode-go-a"
        assert _codex_model_provider(agent) == "opencode-go-a"

        # Cross-provider fallback -> restore keeps opencode-go-a pool, /tenant URL, and codex pin.
        agent._fallback_activated = True
        agent._rate_limited_until = 0
        agent.provider = "openrouter"
        agent.requested_provider = "openrouter"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_mode = "chat_completions"
        agent._codex_model_provider_pin = None
        agent._credential_pool = CredentialPool("openrouter", [])
        assert agent._restore_primary_runtime() is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert (agent.api_key, agent.base_url, agent.api_mode) == ("sk-oc-codex", t_bare, "codex_app_server")
        assert _codex_model_provider(agent) == "opencode-go-a"
    finally:
        agent.release_clients()

    rk_codex: dict = {}
    assert _session_override_ready_for_api({
        "provider": "custom", "requested_provider": "custom:office",
        "base_url": t_bare, "api_mode": "codex_app_server", "api_key": "sk-oc-codex",
        "codex_model_provider": "opencode-go-a", "credential_pool": None,
    }, rk_codex) is True
    assert rk_codex["credential_pool"] is not None and rk_codex["credential_pool"].provider == "opencode-go-a"


@pytest.mark.parametrize("requested", ["office", "custom:office"])
def test_codex_app_server_opencode_display_name_only_entry_pins_codex_model_provider(
    tmp_path, monkeypatch, requested,
):
    """(R40 #161820) A single ``providers.office`` entry whose OpenCode family comes only from
    its display ``name: opencode-go-local`` (private ``/tenant/v1``, Claude,
    ``model.openai_runtime: codex_app_server``, no launch URL) must resolve to
    ``api_mode='codex_app_server'`` + ``codex_model_provider='office'`` through BOTH
    ``resolve_runtime_provider`` and ``build_policy -> route_runtime`` for ``office`` and
    ``custom:office``."""
    import json
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import pool_entry_serves_endpoint
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.auth import write_credential_pool

    t_bare = "https://proxy-r41-oc.example.test/tenant"
    t_v1 = "https://proxy-r41-oc.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {
            "provider": requested, "default": "claude-sonnet-4-5",
            "openai_runtime": "codex_app_server",
        },
        "providers": {
            "office": {"name": "opencode-go-local", "api": t_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    row = PooledCredential(
        provider="office", id="of1", label="office", source="manual",
        auth_type="api_key", access_token="sk-office-oc", priority=0, base_url=t_v1,
    )
    write_credential_pool("office", [row.to_dict()])

    rt = rp.resolve_runtime_provider(requested=requested, target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["codex_model_provider"], rt["base_url"]) == (
        "codex_app_server", "office", t_bare,
    )
    assert rt["credential_pool"] is not None and rt["credential_pool"].provider == "office"

    policy = build_policy({"provider": requested, "model": "claude-sonnet-4-5"}, cfg)
    pol_rt, _ = route_runtime(policy, json.loads(policy.config_json), "claude-sonnet-4-5", None)
    assert (pol_rt["api_mode"], pol_rt["codex_model_provider"], pol_rt["base_url"]) == (
        "codex_app_server", "office", t_bare,
    )
    assert pool_entry_serves_endpoint(row, t_bare, provider_name=requested) is True
    assert pool_entry_serves_endpoint(row, t_bare, api_mode="codex_app_server", provider_name=requested) is True


def test_same_url_fallback_to_plain_then_restore_keeps_opencode_pool_and_anthropic_sdk_key(
    tmp_path, monkeypatch,
):
    """(R41 P1) Real ``AIAgent.switch_model`` to Claude on ``opencode-go-a`` (``/tenant``) ->
    real ``_try_activate_fallback`` onto ``custom:plain`` (another model on the same ``/tenant``)
    -> real ``_restore_primary_runtime`` must reject ``plain``'s pool against the snapshot owner
    ``opencode-go-a``, rebind ``opencode-go-a``'s pool, and restore ``opencode-go-a``'s key in
    the Anthropic SDK client."""
    import json
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://proxy-r42-p1.example.test/tenant"
    t_v1 = "https://proxy-r42-p1.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:office", "default": "claude-sonnet-4-5", "base_url": t_bare},
        "providers": {
            "opencode-go-a": {"name": "Office", "api": t_v1},
            "plain": {"name": "Office", "api": t_bare, "transport": "chat_completions"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("opencode-go-a", [PooledCredential(
        provider="opencode-go-a", id="oc1", label="oc", source="manual",
        auth_type="api_key", access_token="sk-oc-p1-secret", priority=0, base_url=t_v1,
    ).to_dict()])
    write_credential_pool("plain", [PooledCredential(
        provider="plain", id="pl1", label="pl", source="manual",
        auth_type="api_key", access_token="sk-plain-p1-secret", priority=0, base_url=t_bare,
    ).to_dict()])

    agent = AIAgent(
        model="glm-5",
        provider="custom",
        requested_provider="custom:office",
        api_key="sk-plain-p1-secret",
        base_url=t_bare,
        api_mode="chat_completions",
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        agent.switch_model(
            new_model="claude-sonnet-4-5",
            new_provider="custom",
            api_key="sk-oc-p1-secret",
            base_url=t_bare,
            api_mode="anthropic_messages",
            requested_provider="custom:office",
        )
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert agent._primary_runtime[SNAPSHOT_OWNER_KEY]["provider_key"] == "opencode-go-a"

        agent._fallback_chain = [{"provider": "custom:plain", "model": "glm-5-fallback"}]
        agent._fallback_model = agent._fallback_chain[0]
        agent._fallback_index = 0
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "plain"
        assert agent.api_key == "sk-plain-p1-secret"

        agent._rate_limited_until = 0
        assert agent._restore_primary_runtime() is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "opencode-go-a"
        assert (agent.api_key, agent._anthropic_api_key, agent.base_url) == (
            "sk-oc-p1-secret", "sk-oc-p1-secret", t_bare,
        )
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-oc-p1-secret"
    finally:
        agent.release_clients()


def test_same_url_implicit_first_beats_explicit_chat_plain_in_override_and_restore(
    tmp_path, monkeypatch,
):
    """(R41 P2) With ``first`` (omitted ``transport`` -> ``chat_completions``) before ``plain``
    (explicit ``transport: chat_completions``) sharing ``name: Office`` and the same URL,
    ``resolve_runtime_provider``, ``_session_override_ready_for_api``, and
    ``_try_activate_fallback(reserve) -> _restore_primary_runtime`` must all keep ``first``'s
    pool and SDK key (matching named-resolver YAML order)."""
    import json
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from gateway.run_turn_prepare import _session_override_ready_for_api
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://proxy-r42-p2.example.test/tenant"
    t_res = "https://reserve-r42-p2.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:office", "default": "glm-5", "base_url": t_bare},
        "providers": {
            "first": {"name": "Office", "api": t_bare},
            "plain": {"name": "Office", "api": t_bare, "transport": "chat_completions"},
            "reserve": {"name": "Reserve", "api": t_res},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    for key, tok, url in (
        ("first", "sk-first-p2-secret", t_bare),
        ("plain", "sk-plain-p2-secret", t_bare),
        ("reserve", "sk-reserve-p2-secret", t_res),
    ):
        write_credential_pool(key, [PooledCredential(
            provider=key, id=f"{key}-1", label=key, source="manual",
            auth_type="api_key", access_token=tok, priority=0, base_url=url,
        ).to_dict()])

    rt = rp.resolve_runtime_provider(requested="custom:office", target_model="glm-5")
    assert (rt["api_key"], rt["api_mode"], rt["base_url"]) == ("sk-first-p2-secret", "chat_completions", t_bare)
    assert rt["credential_pool"] is not None and rt["credential_pool"].provider == "first"

    rk: dict = {}
    assert _session_override_ready_for_api({
        "provider": "custom", "requested_provider": "custom:office",
        "base_url": t_bare, "api_mode": "chat_completions", "api_key": "sk-first-p2-secret",
        "credential_pool": None,
    }, rk) is True
    assert rk["credential_pool"] is not None and rk["credential_pool"].provider == "first"

    agent = AIAgent(
        model="glm-5",
        provider="custom",
        requested_provider="custom:office",
        api_key="sk-first-p2-secret",
        base_url=t_bare,
        api_mode="chat_completions",
        credential_pool=rk["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        for fb_prov, fb_key in (("custom:reserve", "sk-reserve-p2-secret"), ("custom:plain", "sk-plain-p2-secret")):
            agent._fallback_chain = [{"provider": fb_prov, "model": "glm-5-fb"}]
            agent._fallback_model = agent._fallback_chain[0]
            agent._fallback_index = 0
            assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
            assert agent.api_key == fb_key

            agent._rate_limited_until = 0
            assert agent._restore_primary_runtime() is True
            assert agent._credential_pool is not None and agent._credential_pool.provider == "first"
            assert agent.api_key == "sk-first-p2-secret"
            assert agent._client_kwargs.get("api_key") == "sk-first-p2-secret"
            assert getattr(agent.client, "api_key", None) == "sk-first-p2-secret"
    finally:
        agent.release_clients()


def test_delegate_child_opencode_family_is_scoped_to_entry_endpoint_only(tmp_path, monkeypatch):
    """(R42 #3) ``providers.deepseek`` with ``name: opencode-go-one`` on server A must NOT lend
    its OpenCode family to a built-in ``deepseek`` child running ``anthropic_messages`` on
    unrelated server B (fixed key must survive ``_build_child_agent`` + ``_lease_child_credential``
    even when the parent's pool has a row at ``B/lab/v1``). Control: on server A itself, the
    child DOES lease the pooled ``A/v1`` key while staying on ``A``."""
    import json
    from agent.credential_pool import CredentialPool, PooledCredential
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent
    from agent.subagents.spawn import _build_child_agent
    from agent.subagents.child_run import _lease_child_credential

    url_a_bare = "https://server-a-r43.example.test/lab"
    url_a_v1 = "https://server-a-r43.example.test/lab/v1"
    url_b_bare = "https://server-b-r43.example.test/lab"
    url_b_v1 = "https://server-b-r43.example.test/lab/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "providers": {
            "deepseek": {"name": "opencode-go-one", "api": url_a_v1},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    row_a = PooledCredential(
        provider="deepseek", id="ds-a", label="ds-a", source="manual",
        auth_type="api_key", access_token="sk-pool-server-a", priority=0, base_url=url_a_v1,
    )
    row_b = PooledCredential(
        provider="deepseek", id="ds-b", label="ds-b", source="manual",
        auth_type="api_key", access_token="sk-pool-server-b", priority=0, base_url=url_b_v1,
    )
    write_credential_pool("deepseek", [row_a.to_dict(), row_b.to_dict()])

    # Unrelated server B: child inherits fixed key on B/lab; parent pool's B/lab/v1 row must NOT
    # be treated as OpenCode-equivalent via providers.deepseek (which owns server A, not B).
    parent_b = AIAgent(
        model="claude-sonnet-4-5",
        provider="deepseek",
        requested_provider="deepseek",
        api_key="sk-fixed-server-b",
        base_url=url_b_bare,
        api_mode="anthropic_messages",
        credential_pool=CredentialPool("deepseek", [row_b]),
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    child_b = None
    try:
        child_b = _build_child_agent(
            0, "check", None, None, "claude-sonnet-4-5", 2, 1, parent_b,
            override_provider="deepseek", override_base_url=url_b_bare,
            override_api_key="sk-fixed-server-b", override_api_mode="anthropic_messages",
        )
        assert child_b._credential_pool is None
        # Even if a foreign pool were attached directly, _lease_child_credential must refuse B/lab/v1.
        child_b._credential_pool = CredentialPool("deepseek", [row_b])
        _lease_child_credential(child_b)
        assert child_b.api_key == "sk-fixed-server-b"
        assert child_b._anthropic_api_key == "sk-fixed-server-b"
        assert getattr(child_b._anthropic_client, "api_key", None) == "sk-fixed-server-b"
        assert child_b.base_url == url_b_bare
    finally:
        if child_b is not None:
            child_b.release_clients()
        parent_b.release_clients()

    # Control on server A itself: providers.deepseek owns A/v1 (opencode-go-one), so the child on
    # A/lab (anthropic_messages) leases A's pooled key while keeping base_url == url_a_bare.
    parent_a = AIAgent(
        model="claude-sonnet-4-5",
        provider="deepseek",
        requested_provider="deepseek",
        api_key="sk-fixed-server-a",
        base_url=url_a_bare,
        api_mode="anthropic_messages",
        credential_pool=CredentialPool("deepseek", [row_a]),
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    child_a = None
    try:
        child_a = _build_child_agent(
            0, "check", None, None, "claude-sonnet-4-5", 2, 1, parent_a,
            override_provider="deepseek", override_base_url=url_a_bare,
            override_api_key="sk-fixed-server-a", override_api_mode="anthropic_messages",
        )
        assert child_a._credential_pool is not None and child_a._credential_pool.provider == "deepseek"
        pool, lease_id = _lease_child_credential(child_a)
        assert pool is not None and lease_id == "ds-a"
        assert child_a.api_key == "sk-pool-server-a"
        assert child_a._anthropic_api_key == "sk-pool-server-a"
        assert getattr(child_a._anthropic_client, "api_key", None) == "sk-pool-server-a"
        assert child_a.base_url == url_a_bare
    finally:
        if child_a is not None:
            child_a.release_clients()
        parent_a.release_clients()


@pytest.mark.parametrize("row_uses_working_url", [True, False], ids=["working-bare-url", "declared-v1-url"])
def test_shared_legacy_opencode_pool_restores_after_fallback_for_working_and_declared_row_urls(
    tmp_path, monkeypatch, row_uses_working_url,
):
    """(R42 #2) Two legacy ``custom_providers`` entries named ``opencode-go-office`` on different
    hosts share ``custom:opencode-go-office``; primary is declared at ``/tenant/v1``, Claude
    runs on working ``/tenant`` (``anthropic_messages``). After real ``_try_activate_fallback``
    to ``custom:reserve`` -> ``_restore_primary_runtime``, ``agent._credential_pool`` must be
    restored whether the manual rows recorded working ``/tenant`` or declared ``/tenant/v1``."""
    import json
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    url_a_bare = "https://host-a-r44.example.test/tenant"
    url_a_v1 = "https://host-a-r44.example.test/tenant/v1"
    url_b_v1 = "https://host-b-r44.example.test/tenant/v1"
    url_res = "https://reserve-r44.example.test/v1"
    row_url = url_a_bare if row_uses_working_url else url_a_v1
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:opencode-go-office", "default": "claude-sonnet-4-5"},
        "custom_providers": [
            {"name": "opencode-go-office", "base_url": url_a_v1},
            {"name": "opencode-go-office", "base_url": url_b_v1},
        ],
        "providers": {
            "reserve": {"name": "Reserve", "api": url_res},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("custom:opencode-go-office", [
        PooledCredential(
            provider="custom:opencode-go-office", id="oc-1", label="oc-1", source="manual",
            auth_type="api_key", access_token="sk-oc-a-1", priority=0, base_url=row_url,
        ).to_dict(),
        PooledCredential(
            provider="custom:opencode-go-office", id="oc-2", label="oc-2", source="manual",
            auth_type="api_key", access_token="sk-oc-a-2", priority=1, base_url=row_url,
        ).to_dict(),
    ])
    write_credential_pool("reserve", [PooledCredential(
        provider="reserve", id="res-1", label="res", source="manual",
        auth_type="api_key", access_token="sk-reserve-r44", priority=0, base_url=url_res,
    ).to_dict()])

    rt = rp.resolve_runtime_provider(requested="custom:opencode-go-office", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", url_a_bare, "sk-oc-a-1")
    assert rt["credential_pool"] is not None and rt["credential_pool"].provider == "custom:opencode-go-office"

    agent = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt["provider"],
        requested_provider=rt["requested_provider"],
        api_key=rt["api_key"],
        base_url=rt["base_url"],
        api_mode=rt["api_mode"],
        credential_pool=rt["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        assert agent._credential_pool is not None and agent._credential_pool.provider == "custom:opencode-go-office"
        agent._fallback_chain = [{"provider": "custom:reserve", "model": "glm-5-res"}]
        agent._fallback_model = agent._fallback_chain[0]
        agent._fallback_index = 0
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "reserve"

        agent._rate_limited_until = 0
        assert agent._restore_primary_runtime() is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "custom:opencode-go-office"
        assert {e.access_token for e in agent._credential_pool.entries()} == {"sk-oc-a-1", "sk-oc-a-2"}
        assert (agent.api_key, agent._anthropic_api_key, agent.base_url) == ("sk-oc-a-1", "sk-oc-a-1", url_a_bare)
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-oc-a-1"

        # 429 recovery after restore must rotate to the second row in the Anthropic SDK.
        from agent.agent_runtime_helpers import recover_with_credential_pool
        recovered, _ = recover_with_credential_pool(
            agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is True
        assert (agent.api_key, agent._anthropic_api_key, agent.base_url) == ("sk-oc-a-2", "sk-oc-a-2", url_a_bare)
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-oc-a-2"
    finally:
        agent.release_clients()


def test_private_opencode_display_name_declared_bare_rotates_and_leases_v1_rows(tmp_path, monkeypatch):
    """(R43 #1) Private OpenCode entry whose family comes only from display ``name``, declared
    and active at bare ``/tenant``, with its own pool rows at ``/tenant/v1`` (Claude /
    ``anthropic_messages``): both regular ``AIAgent`` 429 rotation and delegated child
    ``_build_child_agent`` + ``_lease_child_credential`` must accept the ``/tenant/v1`` rows
    while staying on ``/tenant`` (and reject unrelated paths/origins)."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import CredentialPool, PooledCredential
    from agent.custom_entry_pool import pool_entry_serves_endpoint
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent
    from agent.subagents.spawn import _build_child_agent
    from agent.subagents.child_run import _lease_child_credential

    t_bare = "https://private-r45.example.test/tenant"
    t_v1 = "https://private-r45.example.test/tenant/v1"
    other_v1 = "https://private-r45.example.test/other/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {
        "model": {"provider": "custom:office", "default": "claude-sonnet-4-5"},
        "providers": {
            "office": {"name": "opencode-go-local", "api": t_bare},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    r1 = PooledCredential(
        provider="office", id="of-1", label="of-1", source="manual",
        auth_type="api_key", access_token="sk-r45-1", priority=0, base_url=t_v1,
    )
    r2 = PooledCredential(
        provider="office", id="of-2", label="of-2", source="manual",
        auth_type="api_key", access_token="sk-r45-2", priority=1, base_url=t_v1,
    )
    r_other = PooledCredential(
        provider="office", id="of-other", label="other", source="manual",
        auth_type="api_key", access_token="sk-r45-other", priority=2, base_url=other_v1,
    )
    write_credential_pool("office", [r1.to_dict(), r2.to_dict()])

    # Incompatible path on same origin stays rejected, and chat_completions rejects /v1 mismatch.
    assert pool_entry_serves_endpoint(r_other, t_bare, api_mode="anthropic_messages", provider_name="office") is False
    assert pool_entry_serves_endpoint(r1, t_bare, api_mode="chat_completions", provider_name="office") is False
    assert pool_entry_serves_endpoint(r1, t_bare, api_mode="anthropic_messages", provider_name="office") is True

    rt = rp.resolve_runtime_provider(requested="custom:office", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", t_bare, "sk-r45-1")
    agent = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt["provider"],
        requested_provider=rt["requested_provider"],
        api_key=rt["api_key"],
        base_url=rt["base_url"],
        api_mode=rt["api_mode"],
        credential_pool=rt["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    child = None
    try:
        recovered, _ = recover_with_credential_pool(
            agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is True
        assert (agent.api_key, agent._anthropic_api_key, agent.base_url) == ("sk-r45-2", "sk-r45-2", t_bare)
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-r45-2"

        # Delegated child with fixed key + /tenant/v1 pool row leases row and stays on /tenant.
        parent = AIAgent(
            model="claude-sonnet-4-5",
            provider="office",
            requested_provider="office",
            api_key="sk-r45-fixed",
            base_url=t_bare,
            api_mode="anthropic_messages",
            credential_pool=CredentialPool("office", [r1]),
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            child = _build_child_agent(
                0, "check", None, None, "claude-sonnet-4-5", 2, 1, parent,
                override_provider="office", override_base_url=t_bare,
                override_api_key="sk-r45-fixed", override_api_mode="anthropic_messages",
            )
            assert child._credential_pool is not None and child._credential_pool.provider == "office"
            pool, lease_id = _lease_child_credential(child)
            assert pool is not None and lease_id == "of-2"
            assert (child.api_key, child._anthropic_api_key, child.base_url) == ("sk-r45-2", "sk-r45-2", t_bare)
            assert getattr(child._anthropic_client, "api_key", None) == "sk-r45-2"
        finally:
            if child is not None:
                child.release_clients()
            parent.release_clients()
    finally:
        agent.release_clients()


@pytest.mark.parametrize("prov_key,display_name", [
    ("office", "opencode-go-local"),
    ("opencode-go-local", None),
])
def test_explicit_anthropic_transport_opencode_name_rejects_v1_row_and_keeps_exact_url(
    tmp_path, monkeypatch, prov_key, display_name
):
    """(R45 P2) Explicit ``transport: anthropic_messages`` on an OpenCode-named entry at ``/tenant``
    must enforce exact URL binding in BOTH admission and swap (rejecting ``/tenant/v1`` on 429
    without mutating ``agent.base_url``, and skipping ``/tenant/v1`` to reach ``/tenant`` on lease),
    while automatic OpenCode (no explicit transport) keeps ``/v1`` normalization across chained 429s."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import pool_entry_serves_endpoint, resolve_pool_entry_swap_url
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent
    from agent.subagents.child_run import _lease_child_credential

    t_bare = "https://private-r46.example.test/tenant"
    t_v1 = "https://private-r46.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    entry_cfg: dict = {"api": t_bare, "transport": "anthropic_messages"}
    if display_name:
        entry_cfg["name"] = display_name
    cfg = {
        "model": {"provider": prov_key, "default": "claude-sonnet-4-5"},
        "providers": {prov_key: entry_cfg},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    rows = [
        PooledCredential(
            provider=prov_key, id="e1", label="e1", source="manual",
            auth_type="api_key", access_token="sk-r46-1", priority=0, base_url=t_bare,
        ),
        PooledCredential(
            provider=prov_key, id="e2", label="e2", source="manual",
            auth_type="api_key", access_token="sk-r46-2", priority=1, base_url=t_v1,
        ),
        PooledCredential(
            provider=prov_key, id="e3", label="e3", source="manual",
            auth_type="api_key", access_token="sk-r46-3", priority=2, base_url=t_bare,
        ),
    ]
    write_credential_pool(prov_key, [r.to_dict() for r in rows])

    # Admission and swap use one rule: explicit transport rejects /tenant/v1 across all modes.
    for mode in ("anthropic_messages", "codex_app_server", None):
        assert pool_entry_serves_endpoint(rows[1], t_bare, api_mode=mode, provider_name=prov_key) is False
    for mode in ("anthropic_messages", "codex_app_server"):
        assert resolve_pool_entry_swap_url(t_v1, t_bare, active_api_mode=mode, provider_name=prov_key) is None

    rt = rp.resolve_runtime_provider(requested=prov_key, target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", t_bare, "sk-r46-1")
    agent = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt["provider"],
        requested_provider=rt["requested_provider"],
        api_key=rt["api_key"],
        base_url=rt["base_url"],
        api_mode=rt["api_mode"],
        credential_pool=rt["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        # 1st 429: /tenant/v1 row is rejected; agent.base_url and Anthropic SDK stay on /tenant.
        recovered, _ = recover_with_credential_pool(
            agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is False
        assert (agent.api_key, agent._anthropic_api_key, agent.base_url) == ("sk-r46-1", "sk-r46-1", t_bare)
        assert str(agent._anthropic_client.base_url).rstrip("/") == t_bare
        # Pool selection for /tenant skips exhausted e1 and incompatible /tenant/v1 row e2 to reach e3.
        selected = agent._credential_pool.select(endpoint_url=t_bare)
        assert selected is not None and selected.id == "e3"

        # Lease skips incompatible /tenant/v1 row (prio 0) and reaches the /tenant row e3 (prio 1).
        write_credential_pool(prov_key, [rows[1].to_dict(), rows[2].to_dict()], removed_ids=["e1"])
        rt_lease = rp.resolve_runtime_provider(requested=prov_key, target_model="claude-sonnet-4-5")
        lease_agent = AIAgent(
            model="claude-sonnet-4-5",
            provider=rt_lease["provider"],
            requested_provider=rt_lease["requested_provider"],
            api_key=rt_lease["api_key"],
            base_url=rt_lease["base_url"],
            api_mode=rt_lease["api_mode"],
            credential_pool=rt_lease["credential_pool"],
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            pool, leased_id = _lease_child_credential(lease_agent)
            assert pool is not None and leased_id == "e3"
            assert (lease_agent.api_key, lease_agent.base_url) == ("sk-r46-3", t_bare)
            assert str(lease_agent._anthropic_client.base_url).rstrip("/") == t_bare
        finally:
            lease_agent.release_clients()
    finally:
        agent.release_clients()

    # Control: removing explicit transport restores automatic OpenCode /v1 normalization across 429s.
    entry_cfg.pop("transport")
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool(prov_key, [r.to_dict() for r in rows], status_cleared_ids=["e1", "e2", "e3"])
    rt_auto = rp.resolve_runtime_provider(requested=prov_key, target_model="claude-sonnet-4-5")
    agent_auto = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt_auto["provider"],
        requested_provider=rt_auto["requested_provider"],
        api_key=rt_auto["api_key"],
        base_url=rt_auto["base_url"],
        api_mode=rt_auto["api_mode"],
        credential_pool=rt_auto["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        r1_ok, _ = recover_with_credential_pool(
            agent_auto, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert r1_ok is True
        assert (agent_auto.api_key, agent_auto.base_url) == ("sk-r46-2", t_bare)
        assert str(agent_auto._anthropic_client.base_url).rstrip("/") == t_bare
        r2_ok, _ = recover_with_credential_pool(
            agent_auto, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert r2_ok is True
        assert (agent_auto.api_key, agent_auto.base_url) == ("sk-r46-3", t_bare)
        assert str(agent_auto._anthropic_client.base_url).rstrip("/") == t_bare
    finally:
        agent_auto.release_clients()


@pytest.mark.parametrize("a_first", [True, False])
def test_shared_office_pool_explicit_neighbor_never_blocks_requested_auto_opencode_rotation(
    tmp_path, monkeypatch, a_first
):
    """(R46 #1) Two entries share ``name: Office`` and pool ``custom:office``: A has explicit
    ``transport: anthropic_messages`` at ``/tenant`` and B is auto OpenCode at ``/tenant/v1``.
    Requesting ``custom:opencode-go-b`` with B's rows at ``/tenant/v1`` must rotate on 429 in
    BOTH YAML orders (never letting shared ``custom:office`` pick A ahead of B)."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.custom_entry_pool import pool_entry_serves_endpoint
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://shared-r47.example.test/tenant"
    t_v1 = "https://shared-r47.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    entry_a = ("opencode-go-a", {"name": "Office", "api": t_bare, "transport": "anthropic_messages"})
    entry_b = ("opencode-go-b", {"name": "Office", "api": t_v1})
    providers = dict([entry_a, entry_b] if a_first else [entry_b, entry_a])
    cfg = {
        "model": {"provider": "custom:opencode-go-b", "default": "claude-sonnet-4-5"},
        "providers": providers,
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    r1 = PooledCredential(
        provider="custom:office", id="b1", label="b1", source="manual",
        auth_type="api_key", access_token="sk-b-1", priority=0, base_url=t_v1,
    )
    r2 = PooledCredential(
        provider="custom:office", id="b2", label="b2", source="manual",
        auth_type="api_key", access_token="sk-b-2", priority=1, base_url=t_v1,
    )
    write_credential_pool("custom:office", [r1.to_dict(), r2.to_dict()])

    # Standalone admission check (no agent snapshot) also resolves exact provider_key B over shared Office.
    assert pool_entry_serves_endpoint(r2, t_bare, api_mode="anthropic_messages", provider_name="custom:opencode-go-b") is True

    rt = rp.resolve_runtime_provider(requested="custom:opencode-go-b", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", t_bare, "sk-b-1")
    agent = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt["provider"],
        requested_provider=rt["requested_provider"],
        api_key=rt["api_key"],
        base_url=rt["base_url"],
        api_mode=rt["api_mode"],
        credential_pool=rt["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        recovered, _ = recover_with_credential_pool(
            agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is True
        assert (agent.api_key, agent._anthropic_api_key, agent.base_url) == ("sk-b-2", "sk-b-2", t_bare)
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-b-2"
        assert str(agent._anthropic_client.base_url).rstrip("/") == t_bare
    finally:
        agent.release_clients()


@pytest.mark.parametrize("live_transport", ["anthropic_messages", "chat_completions"])
def test_active_route_frozen_auto_and_strict_binding_survives_live_transport_edits(
    tmp_path, monkeypatch, live_transport
):
    """(R46 #2) An active route keeps its startup strict/auto binding across live ``config.yaml``
    transport edits in BOTH directions: (a) auto OpenCode on ``/tenant/v1`` running Claude at
    ``/tenant`` still rotates after adding ``transport: anthropic_messages`` or ``chat_completions``;
    (b) strict explicit ``transport: anthropic_messages`` at ``/tenant`` still rejects ``/tenant/v1``
    after removing ``transport`` from live config. Also verifies cold start on a non-shared strict
    pool skips a priority-0 ``/tenant/v1`` row and selects ``/tenant``."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://live-edit-r47.example.test/tenant"
    t_v1 = "https://live-edit-r47.example.test/tenant/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    # (a) Auto at startup -> live-adding transport=anthropic_messages (or chat_completions) still rotates.
    cfg_auto: dict = {
        "model": {"provider": "opencode-go-office", "default": "claude-sonnet-4-5"},
        "providers": {"opencode-go-office": {"api": t_v1}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg_auto), encoding="utf-8")
    write_credential_pool("opencode-go-office", [
        PooledCredential(
            provider="opencode-go-office", id="a1", label="a1", source="manual",
            auth_type="api_key", access_token="sk-auto-1", priority=0, base_url=t_v1,
        ).to_dict(),
        PooledCredential(
            provider="opencode-go-office", id="a2", label="a2", source="manual",
            auth_type="api_key", access_token="sk-auto-2", priority=1, base_url=t_v1,
        ).to_dict(),
    ])
    rt_auto = rp.resolve_runtime_provider(requested="opencode-go-office", target_model="claude-sonnet-4-5")
    assert (rt_auto["api_mode"], rt_auto["base_url"], rt_auto["api_key"]) == ("anthropic_messages", t_bare, "sk-auto-1")
    agent_auto = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt_auto["provider"],
        requested_provider=rt_auto["requested_provider"],
        api_key=rt_auto["api_key"],
        base_url=rt_auto["base_url"],
        api_mode=rt_auto["api_mode"],
        credential_pool=rt_auto["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        cfg_auto["providers"]["opencode-go-office"]["transport"] = live_transport
        (home / "config.yaml").write_text(json.dumps(cfg_auto), encoding="utf-8")
        recovered, _ = recover_with_credential_pool(
            agent_auto, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is True
        assert (agent_auto.api_key, agent_auto.base_url) == ("sk-auto-2", t_bare)
        assert getattr(agent_auto._anthropic_client, "api_key", None) == "sk-auto-2"
        assert str(agent_auto._anthropic_client.base_url).rstrip("/") == t_bare
    finally:
        agent_auto.release_clients()

    # (b) Strict at startup -> cold start skips priority-0 /tenant/v1 to pick /tenant,
    #     and live-removing transport still keeps the running strict agent rejecting /tenant/v1.
    cfg_strict: dict = {
        "model": {"provider": "office-strict", "default": "claude-sonnet-4-5"},
        "providers": {
            "office-strict": {"name": "opencode-go-local", "api": t_bare, "transport": "anthropic_messages"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg_strict), encoding="utf-8")
    write_credential_pool("office-strict", [
        PooledCredential(
            provider="office-strict", id="s-v1", label="s-v1", source="manual",
            auth_type="api_key", access_token="sk-strict-v1", priority=0, base_url=t_v1,
        ).to_dict(),
        PooledCredential(
            provider="office-strict", id="s-bare", label="s-bare", source="manual",
            auth_type="api_key", access_token="sk-strict-bare", priority=1, base_url=t_bare,
        ).to_dict(),
    ])
    rt_strict = rp.resolve_runtime_provider(requested="office-strict", target_model="claude-sonnet-4-5")
    assert (rt_strict["api_mode"], rt_strict["base_url"], rt_strict["api_key"]) == (
        "anthropic_messages", t_bare, "sk-strict-bare",
    )
    agent_strict = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt_strict["provider"],
        requested_provider=rt_strict["requested_provider"],
        api_key=rt_strict["api_key"],
        base_url=rt_strict["base_url"],
        api_mode=rt_strict["api_mode"],
        credential_pool=rt_strict["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        cfg_strict["providers"]["office-strict"].pop("transport")
        (home / "config.yaml").write_text(json.dumps(cfg_strict), encoding="utf-8")
        recovered, _ = recover_with_credential_pool(
            agent_strict, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is False
        assert (agent_strict.api_key, agent_strict.base_url) == ("sk-strict-bare", t_bare)
        assert str(agent_strict._anthropic_client.base_url).rstrip("/") == t_bare
    finally:
        agent_strict.release_clients()


@pytest.mark.parametrize("slug,builtin_env", [
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("actual", "ACTUAL_API_KEY"),
])
def test_custom_builtin_slug_own_env_row_rotation_and_lease_keep_private_sdk_host(
    tmp_path, monkeypatch, slug, builtin_env
):
    """(R47/R48 P1) ``custom:deepseek`` and ``custom:actual`` on a private endpoint with their
    own ``key_env``: ``load_pool`` stamps the built-in URL (``api.deepseek.com/v1`` /
    ``api.actual.inc/v1``) onto the ``env:<key_env>`` row. On 429 rotation and child lease,
    adopting that own env row must keep ``api_mode == 'anthropic_messages'``, ``agent.base_url``,
    and the Anthropic SDK host on the private endpoint — never flipping ``actual`` to
    ``chat_completions`` or moving requests to the built-in host."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent
    from agent.subagents.child_run import _lease_child_credential

    private_ep = f"https://private-r49-{slug}.example.test/tenant"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv(builtin_env, f"sk-builtin-{slug}-0123456789")
    monkeypatch.setenv("ENTRY_KEY_VAR", f"sk-entry-{slug}-env-0123456789")
    cfg = {
        "model": {"provider": f"custom:{slug}", "default": "claude-sonnet-4-5"},
        "providers": {
            slug: {
                "name": slug,
                "api": private_ep,
                "key_env": "ENTRY_KEY_VAR",
                "transport": "anthropic_messages",
            },
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    env_key = f"sk-entry-{slug}-env-0123456789"
    manual_key = f"sk-entry-{slug}-manual-0123456789"
    write_credential_pool(slug, [
        PooledCredential(
            provider=slug, id="m1", label="manual", source="manual",
            auth_type="api_key", access_token=manual_key, priority=0, base_url=private_ep,
        ).to_dict(),
        PooledCredential(
            provider=slug, id="e1", label="ENTRY_KEY_VAR", source="env:ENTRY_KEY_VAR",
            auth_type="api_key", access_token=env_key, priority=1, base_url=private_ep,
        ).to_dict(),
    ])

    rt = rp.resolve_runtime_provider(requested=f"custom:{slug}", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", private_ep, manual_key)
    agent = AIAgent(
        model="claude-sonnet-4-5",
        provider=rt["provider"],
        requested_provider=rt["requested_provider"],
        api_key=rt["api_key"],
        base_url=rt["base_url"],
        api_mode=rt["api_mode"],
        credential_pool=rt["credential_pool"],
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
        cwd=str(tmp_path),
    )
    try:
        recovered, _ = recover_with_credential_pool(
            agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit,
        )
        assert recovered is True
        assert (agent.api_mode, agent.api_key, agent._anthropic_api_key, agent.base_url) == (
            "anthropic_messages", env_key, env_key, private_ep,
        )
        assert getattr(agent._anthropic_client, "api_key", None) == env_key
        assert str(agent._anthropic_client.base_url).rstrip("/") == private_ep

        # Lease onto the same own env row also preserves api_mode and the private endpoint host.
        write_credential_pool(slug, [
            PooledCredential(
                provider=slug, id="e1", label="ENTRY_KEY_VAR", source="env:ENTRY_KEY_VAR",
                auth_type="api_key", access_token=env_key, priority=0, base_url=private_ep,
            ).to_dict(),
        ], removed_ids=["m1"], status_cleared_ids=["e1"])
        rt_child = rp.resolve_runtime_provider(requested=f"custom:{slug}", target_model="claude-sonnet-4-5")
        child = AIAgent(
            model="claude-sonnet-4-5",
            provider=rt_child["provider"],
            requested_provider=rt_child["requested_provider"],
            api_key=rt_child["api_key"],
            base_url=rt_child["base_url"],
            api_mode=rt_child["api_mode"],
            credential_pool=rt_child["credential_pool"],
            quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
            cwd=str(tmp_path),
        )
        try:
            pool, leased_id = _lease_child_credential(child)
            assert pool is not None and leased_id == "e1"
            assert (child.api_mode, child.api_key, child.base_url) == ("anthropic_messages", env_key, private_ep)
            assert str(child._anthropic_client.base_url).rstrip("/") == private_ep
        finally:
            child.release_clients()
    finally:
        agent.release_clients()


@pytest.mark.parametrize("live_transport", ["chat_completions", "anthropic_messages"])
@pytest.mark.parametrize("fallback_has_pool", [True, False])
def test_restore_primary_auto_opencode_pool_survives_live_transport_edit_during_fallback(
    tmp_path, monkeypatch, live_transport, fallback_has_pool
):
    """(R47 P2 + R48 pool=None restore) Primary auto OpenCode ``custom:office`` (Claude at
    ``/tenant``, rows at ``/tenant/v1``) activates fallback ``custom:reserve`` (both with its own
    pool and with an explicit key / no pool); while ``reserve`` is active, live config adds
    ``transport: chat_completions`` (or ``anthropic_messages``) to ``office``.
    ``_restore_primary_runtime()`` must restore the pool using the snapshot's frozen owner, keep
    ``/tenant``, and rotate on the next 429."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    t_bare = "https://restore-r48.example.test/tenant"
    t_v1 = "https://restore-r48.example.test/tenant/v1"
    reserve_url = "https://reserve-r48.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg: dict = {
        "model": {"provider": "custom:office", "default": "claude-sonnet-4-5"},
        "providers": {
            "office": {"name": "opencode-go-local", "api": t_v1},
            "reserve": {"api": reserve_url, "api_key": "sk-reserve-0123456789", "transport": "chat_completions"},
        },
        "fallback_model": {"provider": "custom:reserve", "model": "reserve-m"},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("office", [
        PooledCredential(provider="office", id=f"o{i}", label=f"o{i}", source="manual", auth_type="api_key",
                         access_token=f"sk-office-{i}", priority=i - 1, base_url=t_v1).to_dict()
        for i in (1, 2)
    ])
    if fallback_has_pool:
        write_credential_pool("reserve", [
            PooledCredential(provider="reserve", id="res1", label="res1", source="manual", auth_type="api_key",
                             access_token="sk-reserve-0123456789", priority=0, base_url=reserve_url).to_dict(),
        ])
    rt = rp.resolve_runtime_provider(requested="custom:office", target_model="claude-sonnet-4-5")
    assert (rt["api_mode"], rt["base_url"], rt["api_key"]) == ("anthropic_messages", t_bare, "sk-office-1")
    agent = AIAgent(
        model="claude-sonnet-4-5", **{k: rt.get(k) for k in ("provider", "requested_provider", "api_key", "base_url", "api_mode", "credential_pool")},
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path),
    )
    try:
        agent._fallback_chain = [{"provider": "custom:reserve", "model": "reserve-m"}]
        agent._fallback_model, agent._fallback_index = agent._fallback_chain[0], 0
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        if fallback_has_pool:
            assert agent._credential_pool is not None and agent._credential_pool.provider == "reserve"
        else:
            agent._credential_pool = None
        cfg["providers"]["office"]["transport"] = live_transport
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        agent._rate_limited_until = 0
        assert agent._restore_primary_runtime() is True
        assert agent._credential_pool is not None and agent._credential_pool.provider == "office"
        assert (agent.api_mode, agent.base_url, agent.api_key) == ("anthropic_messages", t_bare, "sk-office-1")
        assert str(agent._anthropic_client.base_url).rstrip("/") == t_bare
        recovered, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit)
        assert recovered is True and (agent.api_key, agent._anthropic_api_key, agent.base_url) == ("sk-office-2", "sk-office-2", t_bare)
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-office-2" and str(agent._anthropic_client.base_url).rstrip("/") == t_bare
    finally:
        agent.release_clients()


def test_voice_turn_route_preserves_fallback_auto_opencode_owner_across_temporary_transport_edit(tmp_path, monkeypatch):
    """(R48 P2) While running on a fallback auto OpenCode route (Claude at ``/tenant``, rows at
    ``/tenant/v1``), temporarily adding ``transport: anthropic_messages`` during a voice turn
    (``begin_voice_turn_route`` -> ``end_voice_turn_route``) must not overwrite the fallback's
    frozen auto owner with live config; subsequent 429 rotation must still swap to the next key."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    primary_url, fb_bare, fb_v1, voice_url = (
        "https://primary-voice-r49.example.test/v1", "https://fb-voice-r49.example.test/tenant",
        "https://fb-voice-r49.example.test/tenant/v1", "https://voice-r49.example.test/v1",
    )
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg: dict = {
        "model": {"provider": "custom:primary", "default": "primary-m"},
        "providers": {
            "primary": {"api": primary_url, "api_key": "sk-primary-0123456789", "transport": "chat_completions"},
            "opencode-go-fb": {"api": fb_bare},
            "voice-ep": {"api": voice_url, "api_key": "sk-voice-0123456789", "transport": "chat_completions"},
        },
        "auxiliary": {"voice_chat": {"provider": "custom:voice-ep", "model": "voice-fast"}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("opencode-go-fb", [
        PooledCredential(provider="opencode-go-fb", id=f"fb{i}", label=f"fb{i}", source="manual", auth_type="api_key",
                         access_token=f"sk-fb-{i}", priority=i - 1, base_url=fb_v1).to_dict()
        for i in (1, 2)
    ])
    rt = rp.resolve_runtime_provider(requested="custom:primary", target_model="primary-m")
    agent = AIAgent(
        model="primary-m", **{k: rt.get(k) for k in ("provider", "requested_provider", "api_key", "base_url", "api_mode", "credential_pool")},
        quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path),
    )
    try:
        agent._fallback_chain = [{"provider": "opencode-go-fb", "model": "claude-sonnet-4-5"}]
        agent._fallback_model, agent._fallback_index = agent._fallback_chain[0], 0
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        assert (agent.api_mode, agent.base_url.rstrip("/"), agent.api_key) == ("anthropic_messages", fb_bare, "sk-fb-1")
        cfg["providers"]["opencode-go-fb"]["transport"] = "anthropic_messages"
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        agent._voice_turn_pending = True
        begin_voice_turn_route(agent, [{"role": "user", "content": "hi"}], "sys")
        assert agent.model == "voice-fast"
        end_voice_turn_route(agent)
        assert (agent.api_mode, agent.base_url.rstrip("/"), agent.api_key) == ("anthropic_messages", fb_bare, "sk-fb-1")
        cfg["providers"]["opencode-go-fb"].pop("transport")
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        recovered, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit)
        assert recovered is True and (agent.api_key, agent._anthropic_api_key, agent.base_url.rstrip("/")) == ("sk-fb-2", "sk-fb-2", fb_bare)
        assert getattr(agent._anthropic_client, "api_key", None) == "sk-fb-2" and str(agent._anthropic_client.base_url).rstrip("/") == fb_bare
    finally:
        agent.release_clients()


@pytest.mark.parametrize("case", [
    "explicit_launch_inline_fb",
    "explicit_launch_pooled_fb",
    "pooled_primary_inline_fb",
])
def test_explicit_launch_key_survives_fallback_restore_while_pooled_primary_rebinds(
    tmp_path, monkeypatch, case
):
    """(R49 P2) Real ``build_policy -> route_runtime -> AIAgent`` on ``custom:office`` with saved
    ``office`` pool rows:
    - an explicit launch key must stay pinned in the Anthropic SDK with ``_credential_pool is None``
      after restore from both a pool-less inline fallback (direct AIAgent) and a pooled fallback
      (via ``_runtime_agent_kwargs``);
    - the same endpoint started from the profile pool must still restore ``office`` after a
      pool-less inline fallback and rotate to the second key on 429."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    office_url = "https://office-r50.example.test/tenant"
    fb_url = "https://fb-r50.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg: dict = {
        "model": {"provider": "custom:office", "default": "claude-sonnet-4-5"},
        "providers": {
            "office": {"api": office_url, "transport": "anthropic_messages"},
            "reserve": {"api": fb_url, "transport": "chat_completions"},
        },
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("office", [
        PooledCredential(provider="office", id=f"o{i}", label=f"o{i}", source="manual", auth_type="api_key",
                         access_token=f"sk-office-profile-{i}", priority=i - 1, base_url=office_url).to_dict()
        for i in (1, 2)
    ])
    if case == "explicit_launch_pooled_fb":
        write_credential_pool("reserve", [
            PooledCredential(provider="reserve", id="r1", label="r1", source="manual", auth_type="api_key",
                             access_token="sk-reserve-pool-1", priority=0, base_url=fb_url).to_dict(),
        ])
    is_explicit = case != "pooled_primary_inline_fb"
    launch_key = "sk-launch-explicit-0123456789" if is_explicit else None
    params: dict = {"provider": "custom:office", "model": "claude-sonnet-4-5", "cwd": str(tmp_path)}
    if launch_key:
        params["api_key"] = launch_key
    policy = build_policy(params, cfg, profile_terminal=False)
    rt, fb_entry = route_runtime(policy, json.loads(policy.config_json), "claude-sonnet-4-5", launch_key)
    assert fb_entry is None
    if is_explicit:
        assert rt["api_key"] == launch_key and rt.get("credential_pool") is None and rt.get("explicit_route_api_key") is True
    else:
        assert rt["api_key"] == "sk-office-profile-1" and rt.get("credential_pool") is not None and not rt.get("explicit_route_api_key")
    if case == "explicit_launch_pooled_fb":
        agent_kwargs = _runtime_agent_kwargs(rt)
        assert agent_kwargs.get("explicit_route_api_key") is True
    else:
        # Direct construction without explicit_route_api_key (exercises snapshot has_credential_pool).
        agent_kwargs = {k: rt.get(k) for k in ("provider", "requested_provider", "api_key", "base_url", "api_mode", "credential_pool")}
    agent = AIAgent(model="claude-sonnet-4-5", **agent_kwargs, quiet_mode=True, skip_context_files=True,
                    skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        agent._fallback_chain = (
            [{"provider": "custom:reserve", "model": "reserve-m"}] if case == "explicit_launch_pooled_fb"
            else [{"provider": "custom", "model": "inline-fb-m", "base_url": fb_url, "api_key": "sk-inline-fb-0123456789"}]
        )
        agent._fallback_model, agent._fallback_index = agent._fallback_chain[0], 0
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        assert (agent._credential_pool is not None and agent._credential_pool.provider == "reserve") if case == "explicit_launch_pooled_fb" else (agent._credential_pool is None)
        agent._rate_limited_until = 0
        assert agent._restore_primary_runtime() is True
        if is_explicit:
            assert agent._credential_pool is None and (agent.api_key, agent._anthropic_api_key) == (launch_key, launch_key)
            assert getattr(agent._anthropic_client, "api_key", None) == launch_key and str(agent._anthropic_client.base_url).rstrip("/") == office_url
        else:
            assert agent._credential_pool is not None and agent._credential_pool.provider == "office"
            assert getattr(agent._anthropic_client, "api_key", None) == "sk-office-profile-1"
            recovered, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit)
            assert recovered is True and (agent.api_key, agent._anthropic_api_key) == ("sk-office-profile-2", "sk-office-profile-2")
            assert getattr(agent._anthropic_client, "api_key", None) == "sk-office-profile-2" and str(agent._anthropic_client.base_url).rstrip("/") == office_url
    finally:
        agent.release_clients()


@pytest.mark.parametrize("case", ["explicit_launch_pooled_fb", "pooled_primary_inline_fb"])
def test_managed_worker_construct_agent_preserves_explicit_launch_key_and_pool(tmp_path, monkeypatch, case):
    """(R50 #1) Real ``_construct_agent(..., AIAgent, policy)`` via ``worker_route`` must match
    in-process behavior: keep explicit launch keys across pooled fallbacks and attach the real
    profile pool when no launch key was supplied."""
    import json
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import PooledCredential
    from agent.error_classifier import FailoverReason
    from agent.managed_worker import _construct_agent
    from gateway.session_policy import build_policy
    from hermes_cli.auth import write_credential_pool
    from run_agent import AIAgent

    office_url, fb_url = "https://office-w-r51.example.test/tenant", "https://fb-w-r51.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = {"model": {"provider": "custom:office", "default": "claude-sonnet-4-5"}, "providers": {
        "office": {"api": office_url, "transport": "anthropic_messages"},
        "reserve": {"api": fb_url, "transport": "chat_completions"}}}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    write_credential_pool("office", [PooledCredential(provider="office", id=f"o{i}", label=f"o{i}", source="manual", auth_type="api_key", access_token=f"sk-office-w-{i}", priority=i - 1, base_url=office_url).to_dict() for i in (1, 2)])
    is_explicit = case == "explicit_launch_pooled_fb"
    if is_explicit:
        write_credential_pool("reserve", [PooledCredential(provider="reserve", id="r1", label="r1", source="manual", auth_type="api_key", access_token="sk-reserve-w-1", priority=0, base_url=fb_url).to_dict()])
    launch_key = "sk-launch-worker-0123456789" if is_explicit else None
    params = {"provider": "custom:office", "model": "claude-sonnet-4-5", "cwd": str(tmp_path), **({"api_key": launch_key} if launch_key else {})}
    policy = build_policy(params, cfg, profile_terminal=False)
    fb = [{"provider": "custom:reserve", "model": "reserve-m"}] if is_explicit else [{"provider": "custom", "model": "inline-m", "base_url": fb_url, "api_key": "sk-inline-w-0123456789"}]
    agent = _construct_agent({"policy": {}}, AIAgent, policy, model=policy.model, provider=policy.provider, base_url=policy.base_url, api_key=launch_key, fallback_model=fb, quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        assert (agent._credential_pool is None and getattr(agent._anthropic_client, "api_key", None) == launch_key) if is_explicit else (agent._credential_pool is not None and agent._credential_pool.provider == "office")
        assert agent._try_activate_fallback(FailoverReason.rate_limit) is True
        agent._rate_limited_until = 0
        assert agent._restore_primary_runtime() is True
        if is_explicit:
            assert agent._credential_pool is None and getattr(agent._anthropic_client, "api_key", None) == launch_key
        else:
            assert agent._credential_pool is not None and agent._credential_pool.provider == "office"
            recovered, _ = recover_with_credential_pool(agent, status_code=429, has_retried_429=True, classified_reason=FailoverReason.rate_limit)
            assert recovered is True and getattr(agent._anthropic_client, "api_key", None) == "sk-office-w-2"
    finally:
        agent.release_clients()


@pytest.mark.parametrize("alias_key", [None, "sk-alias-pinned-0123456789"])
def test_url_only_model_route_alpha_to_beta_updates_explicit_key_pin(tmp_path, monkeypatch, alias_key):
    """(R50 #2) ``build_policy -> route_runtime -> prepare_api_runtime -> AIAgent``: a URL-only
    ``model_routes`` jump from launch-keyed ``alpha`` to ``beta`` (``key_env``) must drop ``alpha``'s
    explicit-key pin so env rotation updates the OpenAI SDK; an alias with its own ``api_key`` keeps it."""
    import json
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_api_turn import api_execution, prepare_api_runtime
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from run_agent import AIAgent

    alpha_url, beta_url = "https://alpha-r51.example.test/v1", "https://beta-r51.example.test/v1"
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("BETA_R51_KEY", "sk-beta-env-v1-0123456789")
    cfg = {"model": {"provider": "custom:alpha", "default": "gpt-5.4"}, "providers": {
        "alpha": {"api": alpha_url, "transport": "chat_completions"},
        "beta": {"api": beta_url, "key_env": "BETA_R51_KEY", "transport": "chat_completions"}}}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    launch_key = "sk-alpha-launch-0123456789"
    policy = build_policy({"provider": "custom:alpha", "model": "gpt-5.4", "api_key": launch_key, "cwd": str(tmp_path)}, cfg, private_secrets={}, profile_terminal=False)
    rt, _ = route_runtime(policy, json.loads(policy.config_json), "gpt-5.4", launch_key)
    rt_kwargs = _runtime_agent_kwargs(rt)
    assert rt_kwargs.get("explicit_route_api_key") is True
    route_cfg = {"base_url": beta_url, **({"api_key": alias_key} if alias_key else {})}
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    tok = api_execution.set({"adapter": adapter, "settings": {"route": route_cfg}, "session_id": "s-r51"})
    try:
        model, rt_kwargs = prepare_api_runtime("gpt-5.4", rt_kwargs, session_id="s-r51")
    finally:
        api_execution.reset(tok)
    assert bool(rt_kwargs.get("explicit_route_api_key")) is bool(alias_key)
    agent = AIAgent(model=model, **rt_kwargs, quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        expected_initial = alias_key or "sk-beta-env-v1-0123456789"
        assert agent.api_key == expected_initial and getattr(agent.client, "api_key", None) == expected_initial
        monkeypatch.setenv("BETA_R51_KEY", "sk-beta-env-v2-9876543210")
        refreshed = agent._try_refresh_env_client_credentials()
        assert (refreshed is False and getattr(agent.client, "api_key", None) == alias_key) if alias_key else (refreshed is True and getattr(agent.client, "api_key", None) == "sk-beta-env-v2-9876543210")
    finally:
        agent.release_clients()


def test_one_turn_and_permanent_model_switch_explicit_key_source_parity(tmp_path, monkeypatch):
    """(R51+R52) Switching from launch-keyed ``custom:alpha`` to ``deepseek`` drops the pin so
    ``.env`` refresh works; switching (``/model --once personal`` and permanent ``/model personal``)
    to a ``model_aliases`` entry with literal ``api_key`` on DeepSeek's default URL sets
    ``explicit_route_api_key=True`` so turn-1 env refresh never overwrites it with ``DEEPSEEK_API_KEY``."""
    import json
    from gateway.run import GatewayRunner, _runtime_agent_kwargs
    from gateway.session_cli_turn import one_turn_runtime
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli.model_switch import switch_model
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (home / ".env").write_text("DEEPSEEK_API_KEY=sk-deepseek-v1-0123456789\n", encoding="utf-8")
    alias_key, launch_key = "sk-personal-alias-0123456789", "sk-alpha-launch-r52-0123456789"
    cfg = {
        "model": {"provider": "custom:alpha", "default": "gpt-5.4"},
        "providers": {"alpha": {"api": "https://alpha-r52.example.test/v1", "transport": "chat_completions"}},
        "model_aliases": {"personal": {"provider": "deepseek", "model": "deepseek-chat",
                                       "base_url": "https://api.deepseek.com/v1", "api_key": alias_key}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    policy = build_policy({"provider": "custom:alpha", "model": "gpt-5.4", "api_key": launch_key, "cwd": str(tmp_path)}, cfg, private_secrets={}, profile_terminal=False)
    frozen = json.loads(policy.config_json)
    rt, _ = route_runtime(policy, frozen, "gpt-5.4", launch_key)
    rt_kwargs = _runtime_agent_kwargs(rt)
    assert rt_kwargs.get("explicit_route_api_key") is True
    _, same_rt = one_turn_runtime({"model": "gpt-5.4-mini"}, "gpt-5.4", rt_kwargs, frozen)
    assert same_rt.get("explicit_route_api_key") is True and same_rt["api_key"] == launch_key

    # 1) /model --once deepseek-reasoner drops alpha's pin so .env rotation updates SDK.
    m_ds, ds_rt = one_turn_runtime({"model": "deepseek-reasoner", "provider": "deepseek"}, "gpt-5.4", rt_kwargs, frozen)
    assert not ds_rt.get("explicit_route_api_key") and ds_rt["api_key"] == "sk-deepseek-v1-0123456789"
    a_ds = AIAgent(model=m_ds, **ds_rt, quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        (home / ".env").write_text("DEEPSEEK_API_KEY=sk-deepseek-v2-9876543210\n", encoding="utf-8")
        assert a_ds._try_refresh_env_client_credentials() is True and getattr(a_ds.client, "api_key", None) == "sk-deepseek-v2-9876543210"
    finally:
        a_ds.release_clients()

    # 2) /model --once personal preserves literal alias_key on turn-1 refresh (no .env edit).
    m_p, p_rt = one_turn_runtime({"model": "personal"}, "gpt-5.4", rt_kwargs, frozen)
    assert p_rt.get("explicit_route_api_key") is True and p_rt["api_key"] == alias_key
    a_once = AIAgent(model=m_p, **p_rt, quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        assert a_once._try_refresh_env_client_credentials() is False and getattr(a_once.client, "api_key", None) == alias_key
    finally:
        a_once.release_clients()

    # 3) Permanent /model personal preserves literal alias_key through session override + cached agent switch.
    sw = switch_model("personal", current_provider="custom:alpha", current_model="gpt-5.4",
                      current_base_url="https://alpha-r52.example.test/v1", current_api_key=launch_key)
    assert sw.success and sw.explicit_route_api_key is True and sw.api_key == alias_key
    runner = object.__new__(GatewayRunner)
    runner.config, runner.session_store, runner._session_model_overrides = None, None, {}
    runner._session_model_overrides["s-perm"] = {
        "model": sw.new_model, "provider": sw.target_provider, "requested_provider": sw.target_provider,
        "api_key": sw.api_key, "base_url": sw.base_url, "api_mode": sw.api_mode,
        "owns_credentials": sw.alias_endpoint_applied, "explicit_route_api_key": sw.explicit_route_api_key,
    }
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda *_: "gpt-5.4")
    perm_m, perm_rt = runner._resolve_session_agent_runtime(session_key="s-perm")
    assert perm_rt.get("explicit_route_api_key") is True and perm_rt.get("credential_pool") is None and perm_rt["api_key"] == alias_key
    a_perm = AIAgent(model=perm_m, **perm_rt, quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        assert a_perm._try_refresh_env_client_credentials() is False and getattr(a_perm.client, "api_key", None) == alias_key
    finally:
        a_perm.release_clients()


def test_builtin_deepseek_explicit_launch_key_parity_in_process_and_worker(tmp_path, monkeypatch):
    """(R52 #2) ``--provider deepseek --api-key`` with a different ``DEEPSEEK_API_KEY`` in ``.env``
    must keep the launch key on turn-1 refresh in BOTH in-process gateway and managed worker."""
    import json
    from agent.managed_worker import _construct_agent
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from run_agent import AIAgent

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (home / ".env").write_text("DEEPSEEK_API_KEY=sk-deepseek-profile-0123456789\n", encoding="utf-8")
    launch_key = "sk-deepseek-launch-9876543210"
    cfg = {"model": {"provider": "deepseek", "default": "deepseek-chat"}}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    policy = build_policy({"provider": "deepseek", "model": "deepseek-chat", "api_key": launch_key, "cwd": str(tmp_path)}, cfg, profile_terminal=False)
    rt, _ = route_runtime(policy, json.loads(policy.config_json), "deepseek-chat", launch_key)
    assert rt.get("explicit_route_api_key") is True and rt["api_key"] == launch_key
    inproc = AIAgent(model="deepseek-chat", **_runtime_agent_kwargs(rt), quiet_mode=True,
                     skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    worker = _construct_agent({"policy": {}}, AIAgent, policy, model=policy.model, provider=policy.provider,
                              base_url=policy.base_url, api_key=launch_key, quiet_mode=True,
                              skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        for agent in (inproc, worker):
            assert agent._pinned_route_api_key is True and agent._credential_pool is None
            assert agent._try_refresh_env_client_credentials() is False and getattr(agent.client, "api_key", None) == launch_key
    finally:
        inproc.release_clients()
        worker.release_clients()


def test_one_turn_url_only_alias_same_bytes_as_launch_key_tracks_source_not_value(tmp_path, monkeypatch):
    """(R53 P2) ``custom:alpha`` on DeepSeek's URL with explicit launch key equal by value to
    ``DEEPSEEK_API_KEY``: ``/model --once personal --provider deepseek`` (URL-only alias, no alias
    key) resolves from profile ``DEEPSEEK_API_KEY`` with ``explicit_route_api_key=False``, so
    rotating ``DEEPSEEK_API_KEY`` in ``.env`` updates the OpenAI SDK."""
    import json
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_cli_turn import one_turn_runtime
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from run_agent import AIAgent

    home, ds_url, shared_key = tmp_path / "hermes-home", "https://api.deepseek.com/v1", "sk-same-bytes-0123456789"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (home / ".env").write_text(f"DEEPSEEK_API_KEY={shared_key}\n", encoding="utf-8")
    cfg = {
        "model": {"provider": "custom:alpha", "default": "deepseek-chat"},
        "providers": {"alpha": {"api": ds_url, "transport": "chat_completions"}},
        "model_aliases": {"personal": {"provider": "deepseek", "model": "deepseek-chat", "base_url": ds_url}},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    policy = build_policy({"provider": "custom:alpha", "model": "deepseek-chat", "api_key": shared_key, "cwd": str(tmp_path)}, cfg, profile_terminal=False)
    frozen = json.loads(policy.config_json)
    rt, _ = route_runtime(policy, frozen, "deepseek-chat", shared_key)
    rt_kwargs = _runtime_agent_kwargs(rt)
    assert rt_kwargs.get("explicit_route_api_key") is True
    m, switched = one_turn_runtime({"model": "personal", "provider": "deepseek"}, "deepseek-chat", rt_kwargs, frozen)
    assert not switched.get("explicit_route_api_key") and switched["api_key"] == shared_key
    agent = AIAgent(model=m, **switched, quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True, cwd=str(tmp_path))
    try:
        (home / ".env").write_text("DEEPSEEK_API_KEY=sk-deepseek-rotated-9876543210\n", encoding="utf-8")
        assert agent._try_refresh_env_client_credentials() is True and getattr(agent.client, "api_key", None) == "sk-deepseek-rotated-9876543210"
    finally:
        agent.release_clients()
