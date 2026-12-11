"""Trusted native launch metadata selects fallback at hydration and credential resolution."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.session_policy import build_policy
from gateway.session_worker_construct import _fallback_chain, route_runtime, worker_route
from hermes_cli.auth import AuthError
from hermes_cli.fallback_config import get_fallback_chain

ROOT = [{"provider": "openrouter", "model": "interactive"}]
SOURCE = [{"provider": "deepseek", "model": "worker"}]


def _config(mapping):
    return {"model": {"provider": "nous", "default": "primary"}, "fallback_providers": ROOT,
            "fallback_model": ROOT[0], "fallback_providers_by_source": mapping}


def test_refresh_source_cache_cannot_borrow_interactive_on_read_failure(tmp_path, monkeypatch):
    from gateway.run import GatewayRunner
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(_config({"kanban": []})))
    runner = SimpleNamespace(_fallback_model=ROOT)
    refresh = GatewayRunner._refresh_fallback_model.__get__(runner)
    assert refresh(source="kanban") is None
    assert runner._fallback_model == ROOT  # scoped refresh must not clobber the startup chat chain
    path.write_text("broken: [")
    assert refresh() == ROOT  # first interactive turn can still use its startup chain
    path.write_text(json.dumps(_config({"kanban": []})))
    assert refresh() == ROOT
    assert refresh(source="kanban") is None
    assert refresh() == ROOT
    path.write_text("broken: [")
    assert refresh(source="kanban") is None
    assert refresh(source="cron") is None  # no source-specific last known good
    assert refresh() == ROOT


@pytest.mark.parametrize("source, expected", [("cli", ROOT), ("kanban", []), ("cron", ROOT)])
def test_native_policy_not_ambient_worker_env_selects_hydration(tmp_path, monkeypatch, source, expected):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "inherited-task")
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "kanban")
    cfg = _config({"kanban": []})
    # Only the validated dispatcher path can mint this source; direct build_policy rejects it.
    policy = replace(build_policy({"cwd": str(tmp_path)}, cfg), source=source)
    runner = SimpleNamespace(_refresh_fallback_model=lambda **kw: get_fallback_chain(cfg, **kw) or None)
    assert _fallback_chain(SimpleNamespace(runner=runner), policy) == (expected or None)


@pytest.mark.parametrize("declared", [[], SOURCE])
def test_policy_scopes_pre_agent_resolution_and_worker_construct(tmp_path, declared):
    cfg = _config({"kanban": declared})
    policy = replace(build_policy({"cwd": str(tmp_path)}, cfg), source="kanban")
    error = AuthError("primary unavailable")
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=[error, {"provider": "deepseek"}]) as resolver:
        if declared:
            assert route_runtime(policy, cfg, "primary", None)[1] == SOURCE[0]
            assert resolver.call_args.kwargs["requested"] == "deepseek"
        else:
            with pytest.raises(AuthError):
                route_runtime(policy, cfg, "primary", None)
            assert resolver.call_count == 1
    # A refreshed construct is authoritative over an older nonempty frozen source policy.
    old_policy = replace(policy, config_json=json.dumps(_config({"kanban": SOURCE})))
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=error) as resolver:
        with pytest.raises(AuthError):
            worker_route(old_policy, {"fallback_model": [], "api_key": None})
        assert resolver.call_count == 1


def test_source_fallback_credentials_remain_bound_to_endpoint(tmp_path, monkeypatch):
    from gateway.session_policy import bind_launch_key
    from persistence_assembly import profile_scope
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = _config({"kanban": [{"provider": "custom", "model": "fb", "base_url": "http://127.0.0.1:9/one", "api_key": "fixture-token"}]})
    (tmp_path / "config.yaml").write_text(json.dumps(cfg))
    def owner():
        return SimpleNamespace(profile_id="owned", instance_id="new", epoch=2,
                               persistence=SimpleNamespace(scope=profile_scope(home=tmp_path)))
    private = {}
    policy = build_policy({"cwd": str(tmp_path)}, cfg, private_secrets=private)
    policy = bind_launch_key(owner(), "source-secrets", policy, None, config_secrets=private)
    cfg["fallback_providers_by_source"]["kanban"][0]["api_key"] = "rotated-fixture"
    (tmp_path / "config.yaml").write_text(json.dumps(cfg))
    assert policy.config(owner())["fallback_providers_by_source"]["kanban"] == []
    moved = json.loads(policy.config_json)
    moved["fallback_providers_by_source"]["kanban"][0]["base_url"] = "http://127.0.0.1:9/two"
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal, match="launch_credentials_unavailable"):
        replace(policy, config_json=json.dumps(moved)).config(owner())


@pytest.mark.parametrize("dropped, expected", [
    (("fallback_providers", 0, "api_key"), {"kanban": SOURCE, "cron": SOURCE}),
    (("fallback_providers_by_source", "kanban", 0, "api_key"), {"kanban": [], "cron": SOURCE}),
    (("providers", "deepseek", "api_key"), {"kanban": [], "cron": []}),
])
def test_dropped_fallback_credentials_keep_exact_source_ownership(dropped, expected, caplog):
    from gateway.session_policy_credentials import disable_dropped_secrets
    cfg = _config({"kanban": SOURCE, "cron": SOURCE})
    cfg["providers"] = {"deepseek": {"base_url": "http://127.0.0.1:9/v1"}}
    effective = disable_dropped_secrets(cfg, [dropped], session="isolated", reported_as=str(dropped))
    assert effective["fallback_providers_by_source"] == expected
    if dropped[0] == "providers":
        # Each source's removal has its own warning identity, even at the same list index.
        assert sum("source fallback" in record.message for record in caplog.records) == 2
