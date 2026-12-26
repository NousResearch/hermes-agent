"""A gateway sender-authorization check must not hydrate an attempted-but-unloaded profile on the loop.

#170910 F7b: a profile whose last secret-source pass was all ok but stayed unloaded for a
warning-only ``secrets.command`` helper (#166299) reports ready via ``secret_sources_ready``
without a snapshot. ``authorization_scope_ready`` must not treat it as settled, or
``await_authorization_ready`` skips the off-loop preparation and ``authorize_under`` hydrates
(the helper subprocess) inline on the event loop for every inbound event.
"""
from __future__ import annotations

import threading

import pytest


@pytest.fixture
def attempted_home(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    payload = root / "helper-output.txt"
    payload.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {payload}\n", encoding="utf-8")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n",
        encoding="utf-8",
    )
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    from agent.secret_sources import registry
    from hermes_cli import env_loader
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    yield home
    env_loader.reset_secret_source_cache()
    registry._reset_registry_for_tests()


@pytest.mark.asyncio
async def test_attempted_command_helper_home_is_not_authorization_scope_ready(attempted_home):
    from gateway.profile_scope_prefetch import authorization_scope_ready
    from hermes_cli import env_loader

    env_loader.hydrate_profile_secret_sources(attempted_home)  # attempted, not applied
    assert env_loader.secret_sources_ready(attempted_home) is True
    assert env_loader.secret_sources_retry_pending(attempted_home) is True
    assert authorization_scope_ready(attempted_home) is False


@pytest.mark.asyncio
async def test_await_authorization_ready_prepares_attempted_home_off_loop(attempted_home, monkeypatch):
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader

    env_loader.hydrate_profile_secret_sources(attempted_home)  # attempted, not applied
    calls: list[int] = []
    real = env_loader.hydrate_profile_secret_sources

    def spy(home):
        calls.append(threading.get_ident())
        return real(home)

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
    loop_thread = threading.get_ident()
    calls.clear()

    await psp.await_authorization_ready(attempted_home)
    assert calls and all(tid != loop_thread for tid in calls), calls

    # The synchronous predicate path then binds the off-loop prepared snapshot: no loop hydrate.
    psp.authorize_under(attempted_home, lambda: True)
    assert all(tid != loop_thread for tid in calls), calls


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
async def test_authorize_under_deny_after_await_does_not_hydrate_on_loop(
    attempted_home, monkeypatch, hydrate_secrets
):
    """F10: a deny judged on the prepared snapshot falls into the snapshot-less bind; for an
    attempted-but-unloaded home that bind must not re-run the command helper inline on the loop."""
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader

    env_loader.hydrate_profile_secret_sources(attempted_home)  # attempted, not applied
    calls: list[int] = []
    real = env_loader.hydrate_profile_secret_sources

    def spy(home):
        calls.append(threading.get_ident())
        return real(home)

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
    loop_thread = threading.get_ident()
    calls.clear()

    await psp.await_authorization_ready(attempted_home)
    assert calls and all(tid != loop_thread for tid in calls), calls

    verdict = psp.authorize_under(attempted_home, lambda: False, hydrate_secrets=hydrate_secrets)
    assert verdict is False
    assert calls and all(tid != loop_thread for tid in calls), calls


@pytest.mark.asyncio
async def test_unawaited_attempted_home_deny_does_not_hydrate_on_loop(attempted_home, monkeypatch):
    """F10 root class: even without a prior await/prepared snapshot, an attempted home's deny path
    binds its loaded .env/values without pulling the command helper inline on the event loop."""
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader

    env_loader.hydrate_profile_secret_sources(attempted_home)  # attempted, not applied
    calls: list[int] = []
    real = env_loader.hydrate_profile_secret_sources

    def spy(home):
        calls.append(threading.get_ident())
        return real(home)

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
    calls.clear()

    verdict = psp.authorize_under(attempted_home, lambda: False, hydrate_secrets=False)
    assert verdict is False
    assert calls == [], calls


@pytest.mark.asyncio
async def test_authorization_scope_ready_reads_ready_and_retry_state_under_one_lock(
    attempted_home, monkeypatch
):
    """F11: the ready/retry-pending composition is one locked read, not two separate acquisitions."""
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key

    env_loader.hydrate_profile_secret_sources(attempted_home)  # attempted, not applied
    assert hermes_home_key(attempted_home) in env_loader._ATTEMPTED_HOMES

    real_lock = env_loader._SECRET_SOURCE_RECORD_LOCK
    entries: list[int] = []

    class CountingLock:
        def __enter__(self):
            entries.append(threading.get_ident())
            return real_lock.__enter__()

        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    monkeypatch.setattr(env_loader, "_SECRET_SOURCE_RECORD_LOCK", CountingLock())
    assert psp.authorization_scope_ready(attempted_home) is False
    assert len(entries) == 1, entries
