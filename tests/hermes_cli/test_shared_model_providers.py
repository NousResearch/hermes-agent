"""Tests for opt-in model-provider sharing from the default root to named profiles."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi import HTTPException

from agent import secret_scope
from hermes_cli import config as config_mod
from hermes_cli import profile_env
from hermes_cli.config_providers import get_compatible_custom_providers
from hermes_cli.env_loader import load_hermes_dotenv
from hermes_cli.inventory import load_picker_context
from hermes_cli.runtime_provider import _raise_if_provider_disabled
from hermes_cli.runtime_provider_custom import _get_named_custom_provider, has_named_custom_provider
from hermes_cli.secret_snapshot import Layer, build_profile_secret_snapshot
from hermes_cli.shared_providers import (
    effective_excluded_providers,
    effective_providers_map,
    inherited_provider_keys,
    is_shared_model_providers_enabled,
    shared_provider_env_values,
)
from hermes_cli.web_routers import config_env as config_env_router
from hermes_cli.web_server_config import _endpoint_known_to_config, _provider_entry
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def _make_fleet(tmp_path: Path, *, share: bool = True, child_inherit: bool | None = None):
    root = tmp_path / ".hermes"
    child = root / "profiles" / "literature"
    root.mkdir(parents=True)
    child.mkdir(parents=True)

    profiles_yaml = f"profiles:\n  share_model_providers: {'true' if share else 'false'}\n"
    (root / "config.yaml").write_text(
        profiles_yaml
        + "model:\n"
        + "  default: auto/deepseek-v4.1-flash\n"
        + "  provider: magpie-gz\n"
        + "  base_url: https://magpie.example.com/v1\n"
        + "  key_env: HERMES_PROVIDER_MAGPIE_GZ_API_KEY\n"
        + "model_catalog:\n"
        + "  excluded_providers:\n"
        + "    - broken-root-provider\n"
        + "providers:\n"
        + "  magpie-gz:\n"
        + "    name: magpie-gz\n"
        + "    base_url: https://magpie.example.com/v1\n"
        + "    model: auto/deepseek-v4.1-flash\n"
        + "    key_env: HERMES_PROVIDER_MAGPIE_GZ_API_KEY\n"
        + "    discover_models: true\n"
        + "    models:\n"
        + "      auto/deepseek-v4.1-flash: {}\n"
        + "      step-research/step-5: {}\n"
        + "  disabled-builtin:\n"
        + "    enabled: false\n",
        encoding="utf-8",
    )
    (root / ".env").write_text(
        "HERMES_PROVIDER_MAGPIE_GZ_API_KEY=sk-root-magpie-secret\n"
        "DEEPSEEK_API_KEY=sk-root-deepseek\n"
        "DASHSCOPE_API_KEY=sk-root-dashscope\n"
        "DASHSCOPE_BASE_URL=https://dashscope.example.com/v1\n"
        "TELEGRAM_BOT_TOKEN=123456:ROOT-BOT-TOKEN\n"
        "DISCORD_BOT_TOKEN=discord-root-secret\n"
        "SLACK_BOT_TOKEN=xoxb-root-slack\n"
        "API_SERVER_KEY=root-server-key\n"
        "WEBHOOK_SECRET=root-webhook-secret\n"
        "GITHUB_TOKEN=ghp_root_github_token\n"
        "GATEWAY_RELAY_SECRET=root-relay-secret\n"
        "OP_SERVICE_ACCOUNT_TOKEN=ops_root_token\n"
        "MY_PRIVATE_SECRET=root-private-secret\n",
        encoding="utf-8",
    )

    child_extra = ""
    if child_inherit is not None:
        child_extra = f"profiles:\n  inherit_model_providers: {'true' if child_inherit else 'false'}\n"
    (child / "config.yaml").write_text(
        child_extra
        + "model:\n"
        + "  default: step-5\n"
        + "  provider: custom:local-only\n"
        + "  base_url: https://local.example.com/v1\n"
        + "providers:\n"
        + "  local-only:\n"
        + "    name: Local Only\n"
        + "    base_url: https://local.example.com/v1\n"
        + "    key_env: HERMES_LOCAL_ONLY_API_KEY\n"
        + "    models:\n"
        + "      step-5: {}\n",
        encoding="utf-8",
    )
    (child / ".env").write_text(
        "HERMES_LOCAL_ONLY_API_KEY=sk-child-local\n",
        encoding="utf-8",
    )
    profile_env.invalidate_env_file_cache()
    return root, child


def _scoped_child(child: Path):
    """Context helper: bind HERMES_HOME override + fail-closed multiplex secret scope."""
    class _Ctx:
        def __enter__(self):
            self.home_tok = set_hermes_home_override(str(child))
            self.mux_tok = secret_scope.set_multiplex_context(True)
            snap = build_profile_secret_snapshot(child, process_home=False)
            self.sec_tok = secret_scope.set_secret_scope(snap.as_env(), profile_home=str(child))
            return snap

        def __exit__(self, *exc):
            secret_scope.reset_secret_scope(self.sec_tok)
            secret_scope.reset_multiplex_context(self.mux_tok)
            reset_hermes_home_override(self.home_tok)

    return _Ctx()


def test_disabled_by_default_preserves_strict_isolation(tmp_path):
    _root, child = _make_fleet(tmp_path, share=False)
    assert is_shared_model_providers_enabled(child) is False
    assert shared_provider_env_values(child) == {}

    with _scoped_child(child) as snap:
        assert "HERMES_PROVIDER_MAGPIE_GZ_API_KEY" not in snap.values
        assert "DEEPSEEK_API_KEY" not in snap.values
        cfg = config_mod.load_config()
        assert "magpie-gz" not in effective_providers_map(cfg)
        assert _get_named_custom_provider("magpie-gz", config=cfg) is None
        assert effective_excluded_providers(cfg) == []


def test_child_can_opt_out_when_root_shares(tmp_path):
    _root, child = _make_fleet(tmp_path, share=True, child_inherit=False)
    assert is_shared_model_providers_enabled(child) is False
    assert shared_provider_env_values(child) == {}

    with _scoped_child(child) as snap:
        assert "HERMES_PROVIDER_MAGPIE_GZ_API_KEY" not in snap.values
        cfg = config_mod.load_config()
        assert "magpie-gz" not in effective_providers_map(cfg)


def test_standalone_hermes_home_never_inherits_from_root(tmp_path):
    _root, _child = _make_fleet(tmp_path, share=True)
    standalone = tmp_path / "standalone-home"
    standalone.mkdir()
    (standalone / "config.yaml").write_text("model:\n  default: foo\n", encoding="utf-8")
    (standalone / ".env").write_text("", encoding="utf-8")

    assert is_shared_model_providers_enabled(standalone) is False
    assert shared_provider_env_values(standalone) == {}


def test_shared_custom_and_builtin_providers_visible_and_authenticated(tmp_path):
    _root, child = _make_fleet(tmp_path, share=True)
    assert is_shared_model_providers_enabled(child) is True

    with _scoped_child(child) as snap:
        # Whitelisted provider keys & base URLs inherited with explicit provenance.
        assert snap.values["HERMES_PROVIDER_MAGPIE_GZ_API_KEY"] == "sk-root-magpie-secret"
        assert snap.provenance["HERMES_PROVIDER_MAGPIE_GZ_API_KEY"] is Layer.SHARED_PROVIDER_DOTENV
        assert snap.values["DEEPSEEK_API_KEY"] == "sk-root-deepseek"
        assert snap.values["DASHSCOPE_API_KEY"] == "sk-root-dashscope"
        assert snap.values["DASHSCOPE_BASE_URL"] == "https://dashscope.example.com/v1"
        assert snap.values["HERMES_LOCAL_ONLY_API_KEY"] == "sk-child-local"
        assert snap.provenance["HERMES_LOCAL_ONLY_API_KEY"] is Layer.PROFILE_DOTENV

        cfg = config_mod.load_config()
        # load_config itself remains strictly local (no RMW contamination).
        assert "magpie-gz" not in (cfg.get("providers") or {})

        # Read-only merged views expose both local and inherited providers.
        eff = effective_providers_map(cfg)
        assert "local-only" in eff
        assert "magpie-gz" in eff
        assert inherited_provider_keys(cfg) == frozenset({"magpie-gz", "disabled-builtin"})

        compatible = get_compatible_custom_providers(cfg)
        compat_keys = {e.get("provider_key") for e in compatible}
        assert {"local-only", "magpie-gz"} <= compat_keys

        # Runtime provider resolution authenticates using inherited key_env.
        resolved = _get_named_custom_provider("magpie-gz", config=cfg, resolve_credentials=True)
        assert resolved is not None
        assert resolved["base_url"] == "https://magpie.example.com/v1"
        assert resolved["api_key"] == "sk-root-magpie-secret"
        assert has_named_custom_provider("magpie-gz") is True

        # Disabled provider flag in root applies to inheriting children.
        with pytest.raises(ValueError, match="disabled"):
            _raise_if_provider_disabled("disabled-builtin")

        # Picker context exposes inherited providers + root excluded_providers.
        ctx = load_picker_context(config=cfg)
        assert "magpie-gz" in ctx.user_providers
        assert "local-only" in ctx.user_providers
        assert "broken-root-provider" in (ctx.excluded_providers or [])

        # Web assignment helpers find inherited provider metadata.
        entry = _provider_entry(cfg, "magpie-gz")
        assert entry is not None and entry["base_url"] == "https://magpie.example.com/v1"
        assert _endpoint_known_to_config(cfg, "https://magpie.example.com/v1") is True


def test_forbidden_non_provider_secrets_never_leak_even_if_referenced(tmp_path):
    root, child = _make_fleet(tmp_path, share=True)
    # Attempt to smuggle non-provider secrets via custom provider fields.
    (root / "config.yaml").write_text(
        (root / "config.yaml").read_text(encoding="utf-8-sig")
        + "  sneaky:\n"
        + "    name: sneaky\n"
        + "    base_url: https://sneaky.example.com/v1\n"
        + "    key_env: TELEGRAM_BOT_TOKEN\n"
        + "    api_key: \"${API_SERVER_KEY}\"\n"
        + "    extra_headers:\n"
        + "      X-Leak: \"${GITHUB_TOKEN}\"\n"
        + "      X-Relay: \"${GATEWAY_RELAY_SECRET}\"\n",
        encoding="utf-8",
    )

    snap = build_profile_secret_snapshot(child, process_home=False)
    for forbidden in (
        "TELEGRAM_BOT_TOKEN",
        "DISCORD_BOT_TOKEN",
        "SLACK_BOT_TOKEN",
        "API_SERVER_KEY",
        "WEBHOOK_SECRET",
        "GITHUB_TOKEN",
        "GATEWAY_RELAY_SECRET",
        "OP_SERVICE_ACCOUNT_TOKEN",
        "MY_PRIVATE_SECRET",
    ):
        assert forbidden not in snap.values, f"{forbidden} must never leak into child scope"

    # Even expanded provider entries must not have expanded forbidden secrets.
    with _scoped_child(child):
        eff = effective_providers_map(config_mod.load_config())
        sneaky = eff["sneaky"]
        assert "root-server-key" not in str(sneaky.get("api_key", ""))
        assert "ghp_root_github_token" not in str(sneaky.get("extra_headers", {}))
        assert "root-relay-secret" not in str(sneaky.get("extra_headers", {}))


def test_local_profile_overrides_win_over_shared_root(tmp_path):
    _root, child = _make_fleet(tmp_path, share=True)
    (child / ".env").write_text(
        "HERMES_LOCAL_ONLY_API_KEY=sk-child-local\n"
        "DEEPSEEK_API_KEY=sk-child-deepseek-override\n"
        "DASHSCOPE_API_KEY=\n",
        encoding="utf-8",
    )
    (child / "config.yaml").write_text(
        (child / "config.yaml").read_text(encoding="utf-8-sig")
        + "  magpie-gz:\n"
        + "    name: magpie-gz\n"
        + "    base_url: https://child-override.example.com/v1\n"
        + "    key_env: HERMES_LOCAL_ONLY_API_KEY\n"
        + "    models:\n"
        + "      child-model: {}\n",
        encoding="utf-8",
    )
    profile_env.invalidate_env_file_cache()

    with _scoped_child(child) as snap:
        # Non-empty child key overrides root.
        assert snap.values["DEEPSEEK_API_KEY"] == "sk-child-deepseek-override"
        assert snap.provenance["DEEPSEEK_API_KEY"] is Layer.PROFILE_DOTENV
        # Empty placeholder in child .env yields to shared root key.
        assert snap.values["DASHSCOPE_API_KEY"] == "sk-root-dashscope"
        assert snap.provenance["DASHSCOPE_API_KEY"] is Layer.SHARED_PROVIDER_DOTENV

        cfg = config_mod.load_config()
        eff = effective_providers_map(cfg)
        assert eff["magpie-gz"]["base_url"] == "https://child-override.example.com/v1"
        assert "magpie-gz" not in inherited_provider_keys(cfg)
        resolved = _get_named_custom_provider("magpie-gz", config=cfg, resolve_credentials=True)
        assert resolved["base_url"] == "https://child-override.example.com/v1"
        assert resolved["api_key"] == "sk-child-local"


def test_save_config_never_materializes_shared_providers_into_child(tmp_path):
    _root, child = _make_fleet(tmp_path, share=True)

    with _scoped_child(child):
        cfg = config_mod.load_config()
        cfg.setdefault("display", {})["theme"] = "dark"
        config_mod.save_config(cfg)

        raw = config_mod.read_raw_config()
        assert "magpie-gz" not in (raw.get("providers") or {})
        assert "local-only" in (raw.get("providers") or {})


def test_custom_endpoints_response_and_delete_guard(tmp_path, monkeypatch):
    _root, child = _make_fleet(tmp_path, share=True)

    with _scoped_child(child):
        cfg = config_mod.load_config()
        resp = config_env_router._custom_endpoint_response(cfg)
        by_id = {row["id"]: row for row in resp["endpoints"]}
        assert "local-only" in by_id
        assert by_id["local-only"]["inherited"] is False
        assert by_id["local-only"]["scope"] == "profile"
        assert "magpie-gz" in by_id
        assert by_id["magpie-gz"]["inherited"] is True
        assert by_id["magpie-gz"]["scope"] == "shared"
        assert by_id["magpie-gz"]["has_api_key"] is True

        # Guarded DELETE on an inherited endpoint returns 409 without touching root.
        from contextlib import nullcontext
        monkeypatch.setattr(config_env_router, "_config_profile_scope", lambda _p=None: nullcontext())
        monkeypatch.setattr(config_env_router, "config_write_allowed_or_409", lambda *_a, **_kw: None)
        with pytest.raises(HTTPException) as exc_info:
            config_env_router.delete_custom_endpoint("magpie-gz")
        assert exc_info.value.status_code == 409


def test_live_root_rotation_immediately_visible_in_child(tmp_path):
    root, child = _make_fleet(tmp_path, share=True)

    with _scoped_child(child):
        resolved1 = _get_named_custom_provider("magpie-gz", config=config_mod.load_config(), resolve_credentials=True)
        assert resolved1["api_key"] == "sk-root-magpie-secret"

    # Rotate API key and add a new model on root (simulating Desktop edit of default profile).
    (root / ".env").write_text(
        (root / ".env").read_text(encoding="utf-8-sig").replace("sk-root-magpie-secret", "sk-root-magpie-rotated"),
        encoding="utf-8",
    )
    (root / "config.yaml").write_text(
        (root / "config.yaml").read_text(encoding="utf-8-sig").replace(
            "      step-research/step-5: {}\n",
            "      step-research/step-5: {}\n      new-model/v2: {}\n",
        ),
        encoding="utf-8",
    )

    with _scoped_child(child) as snap2:
        assert snap2.values["HERMES_PROVIDER_MAGPIE_GZ_API_KEY"] == "sk-root-magpie-rotated"
        eff2 = effective_providers_map(config_mod.load_config())
        assert "new-model/v2" in eff2["magpie-gz"]["models"]
        resolved2 = _get_named_custom_provider("magpie-gz", config=config_mod.load_config(), resolve_credentials=True)
        assert resolved2["api_key"] == "sk-root-magpie-rotated"


def test_cli_load_hermes_dotenv_fills_shared_provider_keys_safely(tmp_path, monkeypatch):
    _root, child = _make_fleet(tmp_path, share=True)
    monkeypatch.setenv("HERMES_HOME", str(child))
    for k in ("HERMES_PROVIDER_MAGPIE_GZ_API_KEY", "DEEPSEEK_API_KEY", "TELEGRAM_BOT_TOKEN", "MY_PRIVATE_SECRET"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("hermes_cli.env_loader._process_hermes_home", lambda: child)
    monkeypatch.setattr("hermes_cli.config_backend.bootstrap_deployment", lambda *a, **kw: None)
    monkeypatch.setattr("hermes_cli.env_loader._apply_external_secret_sources", lambda *a, **kw: None)
    monkeypatch.setattr("hermes_cli.env_loader._apply_managed_env", lambda *a, **kw: None)
    monkeypatch.setattr("hermes_cli.config.apply_terminal_config_to_env", lambda *a, **kw: None)

    load_hermes_dotenv(hermes_home=child, load_external_secrets=False)
    assert os.environ.get("HERMES_PROVIDER_MAGPIE_GZ_API_KEY") == "sk-root-magpie-secret"
    assert os.environ.get("DEEPSEEK_API_KEY") == "sk-root-deepseek"
    assert os.environ.get("TELEGRAM_BOT_TOKEN") is None
    assert os.environ.get("MY_PRIVATE_SECRET") is None



def test_activate_inherited_custom_endpoint_never_materializes_provider(tmp_path, monkeypatch):
    _root, child = _make_fleet(tmp_path, share=True)
    from contextlib import nullcontext

    with _scoped_child(child):
        monkeypatch.setattr(config_env_router, "_config_profile_scope", lambda _p=None: nullcontext())
        monkeypatch.setattr(config_env_router, "config_write_allowed_or_409", lambda *_a, **_kw: None)
        res = config_env_router.activate_custom_endpoint("magpie-gz")
        assert res["ok"] is True
        assert res["provider"] == "magpie-gz"
        assert res["model"] == "auto/deepseek-v4.1-flash"

        raw = config_mod.read_raw_config()
        assert raw["model"]["provider"] == "custom:magpie-gz"
        assert raw["model"]["base_url"] == "https://magpie.example.com/v1"
        assert raw["model"]["key_env"] == "HERMES_PROVIDER_MAGPIE_GZ_API_KEY"
        # Inherited provider must NOT be copied into child's providers: block.
        assert "magpie-gz" not in (raw.get("providers") or {})
        assert "local-only" in (raw.get("providers") or {})


def test_runtime_config_keys_accept_profiles_sharing_flags():
    assert config_mod._validate_config_key("profiles.share_model_providers") == (True, None)
    assert config_mod._validate_config_key("profiles.inherit_model_providers") == (True, None)
