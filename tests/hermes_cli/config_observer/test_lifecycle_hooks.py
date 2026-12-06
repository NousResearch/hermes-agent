"""Owner events reach the observer host's registry at their canonical symbols (D06 hooks).

Profile removal (tombstone, delete, rename, unserve) closes admission before the change; a profile the
owner prepared (created, imported, renamed, served) is captured again only after its change landed; env,
dotenv and secret-source mutations bracket admission (closed before, recaptured after a success, kept
closed after a failure). Nothing here starts a server: the host is started directly.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli.config_observer import host, lifecycle
from hermes_cli.config_observer.model import Ready, Reason, Unavailable
from persistence_assembly import profile_scope


@pytest.fixture
def profile_env(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    host.stop_observer_host()
    yield default_home
    host.stop_observer_host()


def _observe(home):
    return host.observe_profile(profile_scope(home=home))


def _epoch(home):
    reg = lifecycle.lookup(profile_scope(home=home).hermes_home_key)
    return reg.context.admission_epoch if reg is not None and reg.context is not None else None


def test_tombstone_rename_delete_and_failed_rename_do_not_reuse_old_registration(profile_env):
    """A15: a failed rename reopens only the old name, after its rollback; a rename registers the new home
    fresh and never lets it inherit the old one; a tombstone closes admission in memory."""
    from hermes_cli import profiles
    from hermes_constants import mark_named_profile_deleted
    profiles.create_profile("oldname", no_alias=True)
    old_dir = profile_env / "profiles" / "oldname"
    new_dir = profile_env / "profiles" / "newname"
    (old_dir / "config.yaml").write_text("display:\n  name: old\n", encoding="utf-8")
    host.start_observer_host(None, profile_homes=[profile_env, old_dir])
    assert isinstance(_observe(old_dir), Ready)
    first_epoch = _epoch(old_dir)
    seen_during_move = []

    def failing_move(*_a, **_k):
        seen_during_move.append(_observe(old_dir))
        raise OSError("synthetic move failure")

    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"), \
         patch("hermes_cli.profiles_initialization.publish_staging", side_effect=failing_move):
        with pytest.raises(OSError):
            profiles.rename_profile("oldname", "newname")
    assert seen_during_move == [Unavailable(Reason.HOST_UNREGISTERED)]  # closed before the move
    assert isinstance(_observe(old_dir), Ready) and _epoch(old_dir) > first_epoch  # reopened by the owner
    assert _observe(new_dir) == Unavailable(Reason.HOST_UNREGISTERED)
    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        profiles.rename_profile("oldname", "newname")
    assert _observe(old_dir) == Unavailable(Reason.HOST_UNREGISTERED)
    renamed = _observe(new_dir)
    assert isinstance(renamed, Ready) and renamed.snapshot.scope.profile == "newname"
    assert renamed.snapshot.document["display"]["name"] == "old"
    mark_named_profile_deleted(new_dir)
    assert _observe(new_dir) == Unavailable(Reason.HOST_UNREGISTERED)


def test_created_profile_is_captured_only_after_the_owner_prepared_it(profile_env):
    from hermes_cli import profiles
    host.start_observer_host(None, profile_homes=[profile_env])
    profiles.create_profile("fresh", no_alias=True)
    fresh = profile_env / "profiles" / "fresh"
    assert _observe(fresh) == Unavailable(Reason.HOST_UNREGISTERED)  # no lazy registration by a GET
    lifecycle.profile_ready(fresh)
    assert isinstance(_observe(fresh), Ready)


def test_profile_ready_without_a_running_host_registers_nothing(profile_env):
    lifecycle.profile_ready(profile_env)
    assert _observe(profile_env) == Unavailable(Reason.HOST_UNREGISTERED)


def test_env_file_invalidation_closes_then_recaptures(profile_env, monkeypatch):
    from agent import secret_scope
    monkeypatch.delenv("OBS_HOOK_VALUE", raising=False)
    (profile_env / ".env").write_text("OBS_HOOK_VALUE=one\n", encoding="utf-8")
    (profile_env / "config.yaml").write_text("display:\n  name: ${OBS_HOOK_VALUE}\n", encoding="utf-8")
    host.start_observer_host(None, profile_homes=[profile_env])
    assert _observe(profile_env).snapshot.document["display"]["name"] == "one"
    (profile_env / ".env").write_text("OBS_HOOK_VALUE=two\n", encoding="utf-8")
    during = []

    class Spy(type(secret_scope._ENV_FILE_CACHE)):
        def pop(self, *a):  # the cache entry drops while admission is closed
            during.append(_observe(profile_env))
            return super().pop(*a)

    monkeypatch.setattr(secret_scope, "_ENV_FILE_CACHE", Spy(secret_scope._ENV_FILE_CACHE))
    secret_scope.invalidate_env_file_cache(profile_env / ".env")
    assert during == [Unavailable(Reason.INPUTS_CHANGED)]
    assert _observe(profile_env).snapshot.document["display"]["name"] == "two"


def test_dotenv_reload_brackets_admission_and_keeps_failures_closed(profile_env, monkeypatch):
    from hermes_cli import env_loader
    (profile_env / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    host.start_observer_host(None, profile_homes=[profile_env])
    during = []
    real = env_loader._load_hermes_dotenv

    def spying(**kwargs):
        during.append(_observe(profile_env))
        return real(**kwargs)

    monkeypatch.setattr(env_loader, "_load_hermes_dotenv", spying)
    env_loader.load_hermes_dotenv(hermes_home=profile_env, load_external_secrets=False)
    assert during == [Unavailable(Reason.INPUTS_CHANGED)] and isinstance(_observe(profile_env), Ready)

    def failing(**_kwargs):
        raise RuntimeError("synthetic dotenv failure")

    monkeypatch.setattr(env_loader, "_load_hermes_dotenv", failing)
    with pytest.raises(RuntimeError):
        env_loader.load_hermes_dotenv(hermes_home=profile_env)
    assert _observe(profile_env) == Unavailable(Reason.INPUTS_CHANGED)


@pytest.mark.parametrize("hook", ["reset_secret_source_cache", "refresh_installed_secret_scope",
                                  "_publish_live_source_values"])
def test_secret_source_mutations_bracket_admission(profile_env, monkeypatch, hook):
    from agent import secret_scope
    from hermes_cli import env_loader
    (profile_env / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    host.start_observer_host(None, profile_homes=[profile_env])
    seen = []
    if hook == "reset_secret_source_cache":
        monkeypatch.setattr(env_loader, "_APPLIED_HOMES", _Recording(seen, profile_env))
        env_loader.reset_secret_source_cache(profile_env)
    elif hook == "refresh_installed_secret_scope":
        import tui_gateway.launch_profile_policy as policy
        monkeypatch.setattr(policy, "owner_secret_scope", lambda home: seen.append(_observe(profile_env)) or {})
        scope = {}
        token = secret_scope.set_secret_scope(scope, profile_home=str(profile_env))
        try:
            assert secret_scope.refresh_installed_secret_scope(profile_env)
        finally:
            secret_scope.reset_secret_scope(token)
    else:
        import agent.redact_secret_sources as redact
        monkeypatch.setattr(redact, "publish_secret_source_values",
                            lambda *a, **k: seen.append(_observe(profile_env)))
        env_loader._publish_live_source_values(profile_scope(home=profile_env).hermes_home_key, profile_env, {})
    assert seen and all(o == Unavailable(Reason.INPUTS_CHANGED) for o in seen)
    assert isinstance(_observe(profile_env), Ready)


class _Recording(set):
    def __init__(self, seen, home):
        super().__init__()
        self._seen, self._home = seen, home

    def discard(self, item):
        self._seen.append(_observe(self._home))
        return super().discard(item)


def test_recapture_never_reenters_an_owner_mutation(profile_env, monkeypatch):
    """A recapture that itself triggers an owner hook does not recurse into another bracket."""
    from agent import secret_scope
    (profile_env / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    host.start_observer_host(None, profile_homes=[profile_env])
    calls = []
    real = host._capture_context

    def capture(home, backend):
        calls.append(home)
        secret_scope.invalidate_env_file_cache(Path(home) / ".env")  # an owner hook inside the recapture
        return real(home, backend)

    monkeypatch.setattr(host, "_capture_context", capture)
    secret_scope.invalidate_env_file_cache(profile_env / ".env")
    assert len(calls) == 1 and isinstance(_observe(profile_env), Ready)


def test_web_lifespan_starts_and_stops_the_host(profile_env):
    import asyncio

    from hermes_cli import web_server_app

    class App:
        class state:
            gateway_runner = None

    (profile_env / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    seen = []

    async def run():
        async with web_server_app.observer_host_lifespan(App()):
            seen.append(_observe(profile_env))
        seen.append(_observe(profile_env))

    asyncio.run(run())
    assert isinstance(seen[0], Ready) and seen[1] == Unavailable(Reason.HOST_UNREGISTERED)
