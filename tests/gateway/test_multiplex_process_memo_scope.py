"""Multiplexed-gateway invariants: per-turn config, credentials and hooks follow the ROUTED profile
(HERMES_HOME override), not the launch home the module constants were frozen from."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override


@pytest.fixture
def two_homes(tmp_path, monkeypatch):
    """Launch home A (HERMES_HOME) and a routed profile B with different config everywhere."""
    a = tmp_path / ".hermes"
    b = a / "profiles" / "b"
    b.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(a))
    monkeypatch.delenv("HERMES_MAX_ITERATIONS", raising=False)
    for home, turns, model in ((a, 7, "A/fallback"), (b, 99, "B/fallback")):
        (home / "config.yaml").write_text(yaml.safe_dump({
            "agent": {"max_turns": turns},
            "fallback_providers": [{"provider": "openrouter", "model": model}],
        }), encoding="utf-8")
    return a, b


def _under(home: Path, fn):
    token = set_hermes_home_override(str(home))
    try:
        return fn()
    finally:
        reset_hermes_home_override(token)


def test_max_turns_and_fallback_chain_follow_routed_profile(two_homes, monkeypatch):
    a, b = two_homes
    from gateway import run as gateway_run
    from gateway.run import GatewayRunner

    monkeypatch.setattr(gateway_run, "_hermes_home", a)
    monkeypatch.setattr("agent.secret_scope.is_multiplex_active", lambda: True)
    runner = SimpleNamespace(_fallback_model=None)
    refresh = GatewayRunner._refresh_fallback_model.__get__(runner)

    # Default profile turn warms the process-wide bridge/slot with A's values...
    assert gateway_run._current_max_iterations() == 7
    assert refresh() == [{"provider": "openrouter", "model": "A/fallback"}]
    # ...and a routed turn for B must still see B's config, not the launch home's.
    assert _under(b, gateway_run._current_max_iterations) == 99
    assert _under(b, refresh) == [{"provider": "openrouter", "model": "B/fallback"}]
    # Back on the default profile the chain is A's again (per-home last-known-good, not last writer).
    assert refresh() == [{"provider": "openrouter", "model": "A/fallback"}]


def test_failed_first_fallback_read_never_borrows_another_profiles_chain(two_homes, monkeypatch):
    """Last-known-good recovery belongs to one home; a home without its own gets no fallback."""
    a, b = two_homes
    from gateway import run as gateway_run
    from gateway.run import GatewayRunner

    monkeypatch.setattr(gateway_run, "_hermes_home", a)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._init_fallback_model()  # startup read of the launch home
    refresh = runner._refresh_fallback_model
    chain_a = [{"provider": "openrouter", "model": "A/fallback"}]
    chain_b = [{"provider": "openrouter", "model": "B/fallback"}]
    good_b = (b / "config.yaml").read_text(encoding="utf-8")
    for home in (a, b):
        (home / "config.yaml").write_text("fallback_providers: [", encoding="utf-8")

    assert refresh() == chain_a  # the launch home keeps the chain startup read
    assert _under(b, refresh) is None
    (b / "config.yaml").write_text(good_b, encoding="utf-8")
    assert _under(b, refresh) == chain_b
    (b / "config.yaml").write_text("fallback_providers: [", encoding="utf-8")
    assert _under(b, refresh) == chain_b
    assert refresh() == chain_a


def test_managed_fallbacks_reach_a_profile_without_a_config_file(two_homes, tmp_path, monkeypatch):
    """An absent config.yaml is an empty user layer: the administrator's chain still applies."""
    from gateway import run as gateway_run
    from gateway.run import GatewayRunner
    from hermes_cli import managed_scope

    a, b = two_homes
    monkeypatch.setattr(gateway_run, "_hermes_home", a)
    managed = tmp_path / "managed"
    managed.mkdir()
    chain = [{"provider": "openrouter", "model": "managed/fallback"}]
    (managed / "config.yaml").write_text(yaml.safe_dump({"fallback_providers": chain}), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    (b / "config.yaml").unlink()
    refresh = GatewayRunner._refresh_fallback_model.__get__(SimpleNamespace(_fallback_model=None))
    try:
        assert _under(b, refresh) == chain
        (managed / "config.yaml").unlink()
        managed_scope.invalidate_managed_cache()
        assert _under(b, refresh) is None  # nothing configured anywhere clears the chain
    finally:
        managed_scope.invalidate_managed_cache()


def test_concurrent_profile_refresh_returns_its_own_chain(two_homes, monkeypatch):
    """Another profile's refresh landing between this one's read and return must not replace its result."""
    a, _b = two_homes
    from gateway import run as gateway_run
    from gateway.run import GatewayRunner

    monkeypatch.setattr(gateway_run, "_hermes_home", a)

    class Runner:
        @property
        def _fallback_model(self):
            return [{"provider": "openrouter", "model": "B/fallback"}]  # B's thread wrote last

        @_fallback_model.setter
        def _fallback_model(self, _chain):
            pass

    assert GatewayRunner._refresh_fallback_model(Runner()) == [{"provider": "openrouter", "model": "A/fallback"}]


def test_policy_route_reads_its_owners_chain_from_an_unbound_caller(two_homes, monkeypatch):
    """A slash or inbound caller on the launch profile's ambient scope must not lend B the launch chain."""
    a, b = two_homes
    from gateway import run as gateway_run
    from gateway.run import GatewayRunner
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime

    monkeypatch.setattr(gateway_run, "_hermes_home", a)
    runner = SimpleNamespace(_fallback_model=None, config=SimpleNamespace(multiplex_profiles=True))
    runner._refresh_fallback_model = GatewayRunner._refresh_fallback_model.__get__(runner)
    runner.session_authority = SimpleNamespace(runner=runner, profile_id=str(b))
    policy = SimpleNamespace(safe_mode=False, ignore_user_config=False, followed_sections=(),
                             effective=lambda _authority: ({"model": {"provider": "openrouter"}}, "m"))
    chains, homes = [], []

    def route(_policy, _frozen, _model, _key, *, fallback, chain, chain_scope):
        chains.append(chain)
        with chain_scope():  # entries resolve beside the providers and logins of the same home
            homes.append(get_hermes_home())
        return {"provider": "openrouter"}, None

    monkeypatch.setattr("gateway.session_policy.route_launch_key", lambda *_a: None)
    monkeypatch.setattr("gateway.session_worker_construct.route_runtime", route)
    _resolve_policy_agent_runtime(runner, policy)
    assert chains == [[{"provider": "openrouter", "model": "B/fallback"}]]
    assert homes == [b]


def test_aux_nous_auth_reads_routed_profile_auth_json(two_homes, monkeypatch):
    a, b = two_homes
    import agent.auxiliary_client as aux

    for home, token in ((a, "TOKEN_A"), (b, "TOKEN_B")):
        (home / "auth.json").write_text(json.dumps({
            "version": 1, "active_provider": "nous",
            "providers": {"nous": {"agent_key": token, "access_token": token}},
        }), encoding="utf-8")
    monkeypatch.setattr(aux, "_select_pool_entry", lambda _provider: (False, None))

    assert (aux._read_nous_auth() or {}).get("access_token") == "TOKEN_A"
    assert (_under(b, aux._read_nous_auth) or {}).get("access_token") == "TOKEN_B"


def _write_hook(home: Path, name: str) -> None:
    hook_dir = home / "hooks" / name
    hook_dir.mkdir(parents=True)
    (hook_dir / "HOOK.yaml").write_text(f"name: {name}\nevents: ['agent:start']\n", encoding="utf-8")
    (hook_dir / "handler.py").write_text(
        "def handle(event_type, context):\n    context.setdefault('seen', []).append(__name__)\n",
        encoding="utf-8")


@pytest.mark.asyncio
async def test_gateway_hooks_fire_per_routed_profile(two_homes):
    """Profile B's hooks/ runs for B's turns and A's handlers never see B's context (and vice versa)."""
    a, b = two_homes
    _write_hook(a, "hook-a")
    _write_hook(b, "hook-b")
    from gateway.hooks import ProfileHookRegistries

    hooks = ProfileHookRegistries()
    ctx_a: dict = {}
    await hooks.emit("agent:start", ctx_a)
    token = set_hermes_home_override(str(b))
    try:
        ctx_b: dict = {}
        await hooks.emit("agent:start", ctx_b)
        assert [h["name"] for h in hooks.loaded_hooks] == ["hook-b"]
    finally:
        reset_hermes_home_override(token)
    assert ctx_a.get("seen") == ["hermes_hook_hook-a"]
    assert ctx_b.get("seen") == ["hermes_hook_hook-b"]


def test_media_policy_reads_routed_profile_config_not_env(two_homes, monkeypatch):
    a, b = two_homes
    from gateway import media_policy

    (a / "config.yaml").write_text(yaml.safe_dump(
        {"gateway": {"strict": True, "media_delivery_allow_dirs": ["/srv/a"]}}), encoding="utf-8")
    (b / "config.yaml").write_text(yaml.safe_dump(
        {"gateway": {"strict": False, "media_delivery_allow_dirs": ["/srv/b"]}}), encoding="utf-8")
    # Gateway startup bridges the LAUNCH profile's policy into the process env.
    for var in ("HERMES_MEDIA_DELIVERY_STRICT", "HERMES_MEDIA_ALLOW_DIRS"):
        monkeypatch.delenv(var, raising=False)
    from hermes_cli.config import load_config
    media_policy.apply_media_policy_env(load_config())
    assert media_policy.media_delivery_strict() is True
    assert media_policy.media_delivery_allow_dirs() == "/srv/a"

    assert _under(b, media_policy.media_delivery_strict) is False
    assert _under(b, media_policy.media_delivery_allow_dirs) == "/srv/b"


def test_routed_media_policy_bridge_never_writes_the_shared_env(two_homes, monkeypatch):
    """A routed profile's cron delivery runs the bridge under its override; its policy must not
    land in os.environ, where the launch profile's own deliveries and children read it."""
    a, b = two_homes
    from gateway import media_policy
    from hermes_cli.config import load_config

    (b / "config.yaml").write_text(yaml.safe_dump(
        {"gateway": {"strict": False, "media_delivery_allow_dirs": ["/srv/b"]}}), encoding="utf-8")
    policy_envs = [env for _, env in media_policy._FLAG_ENVS] + [media_policy._ALLOW_DIRS_ENV]
    for var in policy_envs:
        monkeypatch.delenv(var, raising=False)

    _under(b, lambda: media_policy.apply_media_policy_env(load_config()))

    assert not any(os.environ.get(v) for v in policy_envs)
    assert _under(b, media_policy.media_delivery_allow_dirs) == "/srv/b"

    # The launch profile's own bridge (no override) still runs once the host multiplexes: a
    # process-wide "serves a routed profile" gate would skip it for every caller.
    (a / "config.yaml").write_text(yaml.safe_dump(
        {"gateway": {"media_delivery_allow_dirs": ["/srv/a"]}}), encoding="utf-8")
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", True)
    media_policy.apply_media_policy_env(load_config())
    assert media_policy.media_delivery_allow_dirs() == "/srv/a"
