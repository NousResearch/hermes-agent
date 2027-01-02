"""``-m <alias>`` at session.create is decoded by the owner against the profile's own aliases.

Pinned by the C11 truth table (alias_startup_q_api_key / alias_startup_q_key_env /
alias_startup_oneshot_z): the raw alias name must never become the model sent to the profile's
DEFAULT provider with that provider's key.
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("ALIAS_HOST_KEY", "sk-alias-env-secret")
    (hermes_home / "config.yaml").write_text(
        "model:\n  provider: custom\n  base_url: http://127.0.0.1:1/v1\n  default: model-main\n"
        "providers:\n  named-host:\n    base_url: http://127.0.0.1:2/v1\n    model: model-named\n"
        "model_aliases:\n"
        "  alias-host: {model: model-alias, provider: custom, base_url: http://127.0.0.1:3/v1, api_key: sk-alias-literal}\n"
        "  alias-env: {model: model-alias-env, provider: custom, base_url: http://127.0.0.1:3/v1, key_env: ALIAS_HOST_KEY}\n",
        encoding="utf-8")
    from gateway import run as gateway_run
    from hermes_cli import model_switch
    # gateway.run freezes the launch home at first import: a file earlier in the same process
    # imported it under that file's HERMES_HOME, so pin it to this test's home.
    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)
    model_switch.DIRECT_ALIASES.clear()
    return hermes_home


def _config():
    from gateway.run import _load_gateway_config
    return _load_gateway_config()


def test_trial_bare_pick_requires_one_exact_configured_provider(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway.session_local import _lazy_model
    from gateway.session_local_route import trial_pick_provider
    from gateway.session_policy import build_policy
    from hermes_cli import anon_auth, auth, model_switch, models

    monkeypatch.setattr(anon_auth, "free_tier_route", lambda: True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # Real picker discovery: a cold second catalog must not make the first look unique.
    servers = {"a": {"base_url": "http://localhost:11434/v1", "models": ["shared"]},
               "b": {"base_url": "http://localhost:11435/v1", "models": ["other"]}}
    monkeypatch.setattr(models, "cached_fetch_api_models", lambda *args, **kw: None)
    bare = {"model": "shared"}
    assert trial_pick_provider(bare, {"providers": servers}) is None
    servers["b"]["discover_models"] = False
    assert trial_pick_provider(bare, {"providers": servers}) == "a"

    monkeypatch.setattr(auth, "is_provider_explicitly_configured", lambda slug: True)
    rows = [{"slug": "kilo", "models": ["openai/gpt-4o"]}]
    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **kw: rows)
    config = {"model": {"provider": "auto"}}
    pick = {"model": "openai/gpt-4o"}
    for params in (pick, {**pick, "provider": "Auto"}):
        provider = trial_pick_provider(params, config)
        assert provider == "kilo"
        pinned = build_policy(params, config, inferred_provider=provider)
        assert pinned.provider == provider
        assert pinned.request_json == build_policy(params, config).request_json
    explicit = {**pick, "provider": "chosen"}
    assert trial_pick_provider(explicit, config) is None
    # Picker display hides an aggregator duplicate. Routing must still see both choices.
    rows.append({"slug": "custom:lab", "is_user_defined": True, "models": [pick["model"]]})
    assert trial_pick_provider(pick, config) is None
    config["model"]["base_url"] = "http://localhost:11434/v1"
    assert _lazy_model(SimpleNamespace(runner=None), build_policy(pick, config)) == pick["model"]


def test_alias_launch_carries_alias_endpoint_and_key(home):
    from gateway.session_local_route import resolve_launch_route
    literal = resolve_launch_route({"model": "alias-host", "source": "cli"}, _config())
    assert (literal["model"], literal["provider"], literal["base_url"], literal["api_key"]) == (
        "model-alias", "custom", "http://127.0.0.1:3/v1", "sk-alias-literal")
    env = resolve_launch_route({"model": "alias-env"}, _config())
    assert (env["model"], env["base_url"], env["api_key"]) == ("model-alias-env", "http://127.0.0.1:3/v1", "sk-alias-env-secret")
    # Qualified `provider:model` selects the named provider; a plain id and an explicit
    # endpoint launch pass through untouched (their route is already decided).
    qualified = resolve_launch_route({"model": "custom:named-host:model-named"}, _config())
    assert (qualified["model"], qualified["provider"]) == ("model-named", "custom:named-host")
    plain = {"model": "model-main", "source": "cli"}
    assert resolve_launch_route(plain, _config()) == plain
    explicit = {"model": "alias-host", "base_url": "http://127.0.0.1:9/v1"}
    assert resolve_launch_route(explicit, _config()) == explicit


def test_alias_key_is_a_launch_key_not_durable_policy(home):
    """The alias's credential rides ``api_key`` (authority memory, revoked by restart), and the
    frozen policy config carries the alias endpoint, never the profile default's."""
    from gateway.session_local_route import resolve_launch_route
    from gateway.session_policy import build_policy
    params = resolve_launch_route({"model": "alias-host", "source": "cli", "cwd": str(home)}, _config())
    policy = build_policy(params, _config(), private_secrets={})
    assert policy.model == "model-alias" and policy.base_url == "http://127.0.0.1:3/v1"
    assert "sk-alias-literal" not in policy.config_json + policy.request_json


def test_trial_custom_pick_must_name_one_runtime_entry(tmp_path, monkeypatch):
    from gateway.session_local_route import trial_pick_provider
    from gateway.session_policy import build_policy
    from hermes_cli import anon_auth
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    monkeypatch.setattr(anon_auth, "free_tier_route", lambda: True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    entries = [
        {"name": name, "base_url": f"http://localhost:{11434 + i}/v1", "model": model,
         "models": [model], "discover_models": False}
        for i, (name, model) in enumerate(zip(["Lab One", "Lab-One", "Lab-One-2"], ["first", "second", "third"]))
    ]
    config = {"model": {"provider": "auto"}, "custom_providers": entries}
    pick = {"model": "second"}
    # The picker's suffix for the second row is the third server's real name.
    assert trial_pick_provider(pick, config) is None
    assert trial_pick_provider({"model": "first"}, config) is None
    entries[1]["name"] = "Other"
    entries[0]["models"].append("second")
    assert trial_pick_provider(pick, config) is None
    entries[0]["models"].pop()
    policy = build_policy(pick, config, inferred_provider=trial_pick_provider(pick, config))
    with frozen_runtime_config(policy.config()):
        runtime = resolve_runtime_provider(requested=policy.provider, target_model=policy.model)
        assert runtime["base_url"] == entries[1]["base_url"]


def test_trial_pick_rejects_shadowed_vendor_and_paid_auto(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway.session_local_route import trial_pick_provider
    from hermes_cli import anon_auth, auth, model_switch, runtime_provider

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(anon_auth, "free_tier_route", lambda: True)
    monkeypatch.setattr(auth, "is_provider_explicitly_configured", lambda slug: True)
    cached = [{"slug": "deepseek", "models": ["vendor-only"], "is_user_defined": False}]
    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **kw: cached)
    relay = {"base_url": "http://127.0.0.1:11434/v1", "models": ["relay-only"], "discover_models": False}
    pick = {"model": "vendor-only"}
    assert trial_pick_provider(pick, {}) == "deepseek"
    assert trial_pick_provider(pick, {"providers": {"deepseek": relay}}) is None
    paid = SimpleNamespace(runtime_base_url="https://inference-api.nousresearch.com/v1")
    monkeypatch.setattr(runtime_provider, "choose_pool_key", lambda *a, **kw: SimpleNamespace(entry=paid))
    for params in (pick, {**pick, "provider": "auto"}):
        assert trial_pick_provider(params, {}) is None


def test_auto_is_an_omitted_provider_when_resolving_an_alias(home):
    from gateway.session_local_route import resolve_launch_route
    alias = {"model": "openai/gpt-4o", "provider": "kilo"}
    cfg = {"model_aliases": {"myalias": alias}}
    for params in ({"model": "myalias"}, {"model": "myalias", "provider": "auto"}):
        assert resolve_launch_route(params, cfg) == alias
    override = resolve_launch_route({"model": "myalias", "provider": "openrouter"}, cfg)
    assert override == {**alias, "provider": "openrouter"}
