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


@pytest.mark.asyncio
async def test_inflight_retry_never_hydrates_on_loop_and_recovers(tmp_path, monkeypatch):
    """#170910 P1: while a retry helper runs on another thread the attempted marker is gone; the
    loop-side deny path must still see retry_pending and never hydrate inline (both hydrate flags),
    an unrelated loop heartbeat keeps ticking before the barrier releases, and the corrected helper
    then applies without a process restart."""
    import asyncio
    import time

    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    payload1 = root / "out1.txt"
    payload1.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    payload2 = root / "out2.txt"
    payload2.write_text("AFTER_BARRIER_TOKEN=applied\n", encoding="utf-8")
    release = root / "release"
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {payload1}\n", encoding="utf-8")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        env_loader.hydrate_profile_secret_sources(home)  # warning-only: attempted, not applied
        key = hermes_home_key(home)
        assert key in env_loader._ATTEMPTED_HOMES

        # The retry pass blocks in the helper on the release file, then returns a real map.
        helper.write_text(
            f"#!/bin/sh\nwhile [ ! -f {release} ]; do sleep 0.01; done\ncat {payload2}\n", encoding="utf-8")
        helper.chmod(0o755)
        calls: list[int] = []
        real = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
        from tests.waiting import async_wait_until
        worker = threading.Thread(target=spy, args=(home,), daemon=True)
        worker.start()
        await async_wait_until(lambda: key in env_loader._HYDRATING_HOMES, timeout=5,
                               what="retry to enter its in-flight window")
        assert key in env_loader._HYDRATING_HOMES, "retry never entered its in-flight window"
        assert env_loader.secret_sources_retry_pending(home) is True
        assert env_loader.secret_sources_ready(home) is False
        assert env_loader.secret_sources_scope_state(home) == (False, True)

        safety = threading.Timer(2.0, lambda: release.write_text("go", encoding="utf-8"))
        safety.start()
        calls.clear()
        loop_thread = threading.get_ident()
        ticks = 0
        stop = False

        async def heartbeat():
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0)  # yielding turns proves the loop is not blocked by the helper

        beat = asyncio.create_task(heartbeat())
        t0 = time.monotonic()
        verdicts = [psp.authorize_under(home, lambda: False, hydrate_secrets=False),
                    psp.authorize_under(home, lambda: False, hydrate_secrets=True)]
        elapsed = time.monotonic() - t0
        for _ in range(50):
            await asyncio.sleep(0)
        stop = True
        await beat
        assert verdicts == [False, False]
        assert worker.is_alive(), "barrier released before the assertions ran"
        assert ticks > 0, "event loop did not heartbeat while the retry was in flight"
        assert elapsed < 0.5, f"deny path blocked the loop for {elapsed:.3f}s"
        assert [tid for tid in calls if tid == loop_thread] == [], calls

        release.write_text("go", encoding="utf-8")
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert key in env_loader._APPLIED_HOMES
        assert env_loader.get_secret_source_values(home).get("AFTER_BARRIER_TOKEN") == "applied"
        assert env_loader.secret_sources_scope_state(home) == (True, False)
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
async def test_global_apply_retires_attempted_marker_with_retry_owner_atomically(
    tmp_path, monkeypatch, hydrate_secrets
):
    """#170910 P1 delta: the process-global apply entry publishes its retry ownership in the SAME
    record-lock transaction that retires the completed-attempt marker. If the lock is released in
    between, the atomic scope reader sees neither marker, treats the retryable home as ordinary
    pending policy, and the loop-side deny path hydrates inline on the event loop. The observing
    lock parks the apply worker whenever that unowned window opens, so both the transition and the
    loop-side behaviour are deterministic (both hydrate flags)."""
    import asyncio
    import time

    # Warm the lazy import authorization_scope does on the loop: a fresh process pays ~3s for
    # gateway.run, which would otherwise land inside the timing window below.
    import gateway.run
    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key
    from tests.waiting import async_wait_until

    root = tmp_path / "hermes_home"
    root.mkdir(parents=True)
    payload1 = root / "out1.txt"
    payload1.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    payload2 = root / "out2.txt"
    payload2.write_text("AFTER_BARRIER_TOKEN=applied\n", encoding="utf-8")
    release = root / "release"
    blocked_once = root / "blocked_once"
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {payload1}\n", encoding="utf-8")
    helper.chmod(0o755)
    (root / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
    (root / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        env_loader._apply_external_secret_sources(root)  # warning-only: attempted, not applied
        key = hermes_home_key(root)
        assert key in env_loader._ATTEMPTED_HOMES and key not in env_loader._APPLIED_HOMES

        helper.write_text(
            "#!/bin/sh\n"
            f"touch {blocked_once}\n"
            f"while [ ! -f {release} ]; do sleep 0.01; done\n"
            f"cat {payload2}\n",
            encoding="utf-8",
        )
        helper.chmod(0o755)

        real_lock = env_loader._SECRET_SOURCE_RECORD_LOCK
        main_ident = threading.get_ident()
        gaps: list[int] = []
        gap_open = threading.Event()
        gap_release = threading.Event()

        class ObservingLock:
            """Delegates to the real record lock; after every release made by the apply worker it
            records whether the attempted marker was retired without any published owner, and parks
            that worker inside the window so the loop-side decision is observed there."""

            def __enter__(self):
                real_lock.acquire()
                return self

            def __exit__(self, *exc):
                real_lock.release()
                if threading.get_ident() == main_ident or gap_release.is_set():
                    return False
                unowned = (
                    key not in env_loader._APPLIED_HOMES
                    and key not in env_loader._ATTEMPTED_HOMES
                    and key not in env_loader._RETRYING_HOMES
                    and key not in env_loader._HYDRATING_HOMES
                )
                if unowned:
                    gaps.append(threading.get_ident())
                    gap_open.set()
                    gap_release.wait(timeout=10)
                return False

        monkeypatch.setattr(env_loader, "_SECRET_SOURCE_RECORD_LOCK", ObservingLock())
        calls: list[int] = []
        real_hydrate = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real_hydrate(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)

        worker = threading.Thread(target=env_loader._apply_external_secret_sources, args=(root,),
                                  daemon=True)
        worker.start()
        await async_wait_until(
            lambda: key in env_loader._RETRYING_HOMES or gap_open.is_set(), timeout=5,
            what="global apply retry to publish ownership or open the unowned window")
        if not gap_open.is_set():
            await async_wait_until(lambda: blocked_once.exists(), timeout=5,
                                   what="retry helper to enter its barrier")

        safety = threading.Timer(2.0, lambda: release.write_text("go", encoding="utf-8"))
        safety.start()
        calls.clear()
        loop_thread = threading.get_ident()
        ticks = 0
        stop = False

        async def heartbeat():
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0)

        beat = asyncio.create_task(heartbeat())
        t0 = time.monotonic()
        verdicts = [psp.authorize_under(root, lambda: False, hydrate_secrets=hydrate_secrets)]
        elapsed = time.monotonic() - t0
        for _ in range(50):
            await asyncio.sleep(0)
        stop = True
        await beat
        gap_release.set()
        release.write_text("go", encoding="utf-8")
        worker.join(timeout=15)
        assert not worker.is_alive()
        assert gaps == [], (
            "the attempted marker was retired without a published retry owner: the record lock was "
            f"released in that unowned window {len(gaps)} time(s)")
        assert verdicts == [False]
        assert ticks > 0, "event loop did not heartbeat while the retry was in flight"
        assert elapsed < 0.5, f"deny path blocked the loop for {elapsed:.3f}s"
        assert [tid for tid in calls if tid == loop_thread] == [], calls
        assert key in env_loader._APPLIED_HOMES
        assert env_loader.get_secret_source_values(root).get("AFTER_BARRIER_TOKEN") == "applied"
        assert env_loader.secret_sources_scope_state(root) == (True, False)
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
        assert key not in env_loader._HYDRATING_HOMES and key not in env_loader._RETRYING_HOMES
    finally:
        release.write_text("go", encoding="utf-8")
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
async def test_mixed_report_after_prepared_deny_does_not_hydrate_on_loop(
    tmp_path, monkeypatch, hydrate_secrets
):
    """#170910 P1 second entry: a retry whose report is mixed (warning-only command plus a failing
    source) clears the attempted marker; the deny settlement must bind the generation-bound prepared
    result instead of re-running the helper inline on the event loop, and the failed source stays
    retryable."""
    import asyncio

    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    payload1 = root / "out1.txt"
    payload1.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {payload1}\n", encoding="utf-8")
    helper.chmod(0o755)
    base_config = "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n"
    (home / "config.yaml").write_text(base_config, encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("BWS_ACCESS_TOKEN", raising=False)
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        env_loader.hydrate_profile_secret_sources(home)  # warning-only: attempted, not applied
        key = hermes_home_key(home)
        assert key in env_loader._ATTEMPTED_HOMES

        (home / "config.yaml").write_text(
            base_config + "  bitwarden:\n    enabled: true\n    project_id: proj\n", encoding="utf-8")
        calls: list[int] = []
        real = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
        loop_thread = threading.get_ident()

        await psp.await_authorization_ready(home)  # off-loop preparation sees the mixed report
        assert calls and all(tid != loop_thread for tid in calls), calls
        assert key not in env_loader._ATTEMPTED_HOMES
        assert key not in env_loader._APPLIED_HOMES
        assert env_loader.secret_sources_ready(home) is False

        calls.clear()
        verdict = psp.authorize_under(home, lambda: False, hydrate_secrets=hydrate_secrets)
        assert verdict is False
        assert [tid for tid in calls if tid == loop_thread] == [], calls
        # Failed-source retryability: still neither applied nor settled after the deny.
        assert key not in env_loader._APPLIED_HOMES
        assert env_loader.secret_sources_ready(home) is False
        from tests.waiting import async_wait_until
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
async def test_overlapping_hydration_owners_keep_inflight_marker(tmp_path, monkeypatch):
    """#170910 F1: a shorter overlapping process-global apply that completes while a retry of an
    attempted home is still at its barrier must not clear the home's in-flight ownership. Scope
    reads keep reporting pending and the loop-side deny path never hydrates inline (both flags)."""
    import asyncio
    import time

    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key
    from tests.waiting import async_wait_until

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    payload1 = root / "out1.txt"
    payload1.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    payload2 = root / "out2.txt"
    payload2.write_text("AFTER_BARRIER_TOKEN=applied\n", encoding="utf-8")
    block = root / "block"
    blocked_once = root / "blocked_once"
    release = root / "release"
    bad = root / "bad.sh"
    bad.write_text(f"#!/bin/sh\ncat {payload1}\n", encoding="utf-8")
    bad.chmod(0o755)
    helper = root / "helper.sh"
    helper.write_text(
        "#!/bin/sh\n"
        f"if [ -f {block} ] && [ ! -f {blocked_once} ]; then touch {blocked_once}; "
        f"while [ ! -f {release} ]; do sleep 0.01; done; cat {payload2}; exit 0; fi\n"
        f"cat {payload1}\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(bad) + "\n", encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("BWS_ACCESS_TOKEN", raising=False)
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        env_loader.hydrate_profile_secret_sources(home)  # warning-only: attempted, not applied
        key = hermes_home_key(home)
        assert key in env_loader._ATTEMPTED_HOMES
        (home / "config.yaml").write_text(
            "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
        block.write_text("1", encoding="utf-8")  # the retry's helper run blocks until release

        calls: list[int] = []
        real = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
        worker = threading.Thread(target=spy, args=(home,), daemon=True)
        worker.start()
        await async_wait_until(lambda: key in env_loader._HYDRATING_HOMES, timeout=5,
                               what="profile hydration to enter its in-flight window")
        await async_wait_until(lambda: blocked_once.exists(), timeout=5,
                               what="worker helper to enter its barrier")

        # A second independent owner (process-global apply) runs and completes while the worker
        # is still held at its barrier: its release must leave this home owned.
        other = threading.Thread(target=env_loader._apply_external_secret_sources, args=(home,), daemon=True)
        other.start()
        other.join(timeout=10)
        assert not other.is_alive()
        assert worker.is_alive(), "barrier released before the overlap was observed"
        assert env_loader._HYDRATING_HOMES.get(key) == 1, env_loader._HYDRATING_HOMES
        assert env_loader.secret_sources_scope_state(home) == (False, True)
        assert env_loader.secret_sources_retry_pending(home) is True

        safety = threading.Timer(5.0, lambda: release.write_text("go", encoding="utf-8"))
        safety.start()
        calls.clear()
        loop_thread = threading.get_ident()
        ticks = 0
        stop = False

        async def heartbeat():
            nonlocal ticks
            while not stop:
                ticks += 1
                await asyncio.sleep(0)

        beat = asyncio.create_task(heartbeat())
        t0 = time.monotonic()
        verdicts = [psp.authorize_under(home, lambda: False, hydrate_secrets=False),
                    psp.authorize_under(home, lambda: False, hydrate_secrets=True)]
        elapsed = time.monotonic() - t0
        for _ in range(50):
            await asyncio.sleep(0)
        stop = True
        await beat
        assert verdicts == [False, False]
        assert worker.is_alive(), "barrier released before the assertions ran"
        assert ticks > 0, "event loop did not heartbeat while the hydration was in flight"
        assert elapsed < 0.5, f"deny path blocked the loop for {elapsed:.3f}s"
        assert [tid for tid in calls if tid == loop_thread] == [], calls

        release.write_text("go", encoding="utf-8")
        worker.join(timeout=10)
        assert not worker.is_alive()
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
        assert key not in env_loader._HYDRATING_HOMES
    finally:
        release.write_text("go", encoding="utf-8")
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
async def test_inflight_ownership_spans_stale_retry_gap(tmp_path, monkeypatch):
    """#170910 F1: a generation-stale attempt returns to the retry loop; ownership belongs to the
    whole lock-held retry lifetime, so the gap before the next attempt still reads as in flight."""
    from agent.secret_sources import registry
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    payload1 = root / "out1.txt"
    payload1.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    payload2 = root / "out2.txt"
    payload2.write_text("AFTER_BARRIER_TOKEN=applied\n", encoding="utf-8")
    release = root / "release"
    helper = root / "helper.sh"
    helper.write_text(
        f"#!/bin/sh\nwhile [ ! -f {release} ]; do sleep 0.01; done\ncat {payload2}\n", encoding="utf-8")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        bad = root / "bad.sh"
        bad.write_text(f"#!/bin/sh\ncat {payload1}\n", encoding="utf-8")
        bad.chmod(0o755)
        (home / "config.yaml").write_text(
            "secrets:\n  command:\n    enabled: true\n    command: " + str(bad) + "\n", encoding="utf-8")
        env_loader.hydrate_profile_secret_sources(home)  # warning-only: attempted, not applied
        key = hermes_home_key(home)
        assert key in env_loader._ATTEMPTED_HOMES
        (home / "config.yaml").write_text(
            "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
        gap_entered = threading.Event()
        resume = threading.Event()
        real_attempt = env_loader._hydrate_profile_secret_sources
        seen: list[bool] = []

        def wrapped(home_arg, home_key_arg):
            result = real_attempt(home_arg, home_key_arg)
            seen.append(result is env_loader._STALE)
            if len(seen) == 1:
                gap_entered.set()
                resume.wait(5)
            return result

        monkeypatch.setattr(env_loader, "_hydrate_profile_secret_sources", wrapped)
        worker = threading.Thread(target=env_loader.hydrate_profile_secret_sources, args=(home,), daemon=True)
        worker.start()
        deadline = threading.Event()
        deadline.wait(0)  # yield to the worker; the helper blocks until the reset is issued
        from tests.waiting import async_wait_until
        await async_wait_until(lambda: key in env_loader._HYDRATING_HOMES, timeout=5,
                               what="hydration to enter its in-flight window")
        env_loader.reset_secret_source_cache(home)  # generation moves mid-attempt -> stale result
        release.write_text("go", encoding="utf-8")
        gap_entered.wait(timeout=10)
        assert gap_entered.is_set()
        assert seen == [True], seen
        # Still the outer operation between attempts: owned, pending, never settled.
        assert key in env_loader._HYDRATING_HOMES
        assert env_loader.secret_sources_scope_state(home) == (False, True)
        resume.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert key in env_loader._APPLIED_HOMES
        assert key not in env_loader._HYDRATING_HOMES
        assert env_loader.secret_sources_scope_state(home) == (True, False)
    finally:
        resume.set() if "resume" in locals() else None
        release.write_text("go", encoding="utf-8")
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


def _mixed_home(tmp_path, monkeypatch, helper_body: str):
    """A profile with the warning-only command helper (running *helper_body*) plus the failing
    bitwarden source: every pass is a mixed report (attempted marker cleared, nothing applied)."""
    from agent.secret_sources import registry
    from hermes_cli import env_loader

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    helper = root / "helper.sh"
    helper.write_text(helper_body, encoding="utf-8")
    helper.chmod(0o755)
    base_config = "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n"
    (home / "config.yaml").write_text(base_config, encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("BWS_ACCESS_TOKEN", raising=False)
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    return root, home, base_config, helper


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
@pytest.mark.parametrize("helper_fixed", [True, False])
async def test_mixed_result_next_request_repulls_instead_of_reusing_cached_preparation(
    tmp_path, monkeypatch, hydrate_secrets, helper_fixed
):
    """#170910 F2: a cached last preparation is not this request's receipt. A request that awaited a
    mixed report binds its own receipt (no loop hydrate on its deny); a NEW request has no receipt,
    so its snapshot-less deny fallback re-pulls instead of calling the earlier request's result a
    final deny. A fixed helper is admitted by that pull; an unfixed one stays denied and retryable."""
    import asyncio

    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from tests.waiting import async_wait_until

    root = tmp_path / "hermes_home"
    root.mkdir(parents=True)
    payload1 = root / "out1.txt"
    payload1.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    payload2 = root / "out2.txt"
    payload2.write_text("AFTER_TOKEN=applied\n", encoding="utf-8")
    _root, home, _cfg, helper = _mixed_home(
        tmp_path, monkeypatch, f"#!/bin/sh\ncat {payload1}\n")
    try:
        (home / "config.yaml").write_text(
            (home / "config.yaml").read_text(encoding="utf-8")
            + "  bitwarden:\n    enabled: true\n    project_id: proj\n", encoding="utf-8")
        calls: list[int] = []
        real = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
        loop_thread = threading.get_ident()

        # Request 1 awaits the off-loop preparation of the mixed report: no marker, no latch.
        await psp.await_authorization_ready(home)
        assert calls and all(tid != loop_thread for tid in calls), calls
        assert env_loader.secret_sources_ready(home) is False
        assert env_loader.get_secret_source_record(home)[0].get("AFTER_TOKEN") is None
        assert psp._last_prepared(home) is not None

        if helper_fixed:
            helper.write_text(f"#!/bin/sh\ncat {payload2}\n", encoding="utf-8")
            helper.chmod(0o755)
        calls.clear()

        # Request 2 is a separate task: it inherited the context copy, not the receipt.
        def admitted() -> bool:
            return env_loader.get_secret_source_values(home).get("AFTER_TOKEN") == "applied"

        async def next_request() -> bool:
            lookup = getattr(psp, "_request_receipt", None)
            if lookup is not None:
                assert lookup(home) is None, "another task's receipt must not match"
            return psp.authorize_under(home, admitted, hydrate_secrets=hydrate_secrets)

        verdict = await asyncio.create_task(next_request())
        assert verdict is helper_fixed
        # The fallback pulled again (one inline hydrate on the loop) rather than reusing the cache.
        assert [tid for tid in calls if tid == loop_thread], calls
        assert (env_loader.get_secret_source_values(home).get("AFTER_TOKEN") == "applied") is helper_fixed
        assert env_loader.secret_sources_ready(home) is False  # failed source stays retryable
        assert psp._request_receipt(home) is not None  # request 1's receipt stayed its own
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
async def test_fresh_positive_helper_is_admitted_for_the_awaited_request(
    tmp_path, monkeypatch, hydrate_secrets
):
    """#170910 F2 control: a cold home whose helper works from the start prepares off the loop and
    the awaited request is admitted from that preparation without running the helper again."""
    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    runs = root / "runs.log"
    payload = root / "out.txt"
    payload.write_text("FRESH_TOKEN=applied\n", encoding="utf-8")
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\necho run >> {runs}\ncat {payload}\n", encoding="utf-8")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        await psp.await_authorization_ready(home)
        assert hermes_home_key(home) in env_loader._APPLIED_HOMES
        before = runs.read_text(encoding="utf-8").count("run")
        verdict = psp.authorize_under(
            home, lambda: env_loader.get_secret_source_values(home).get("FRESH_TOKEN") == "applied",
            hydrate_secrets=hydrate_secrets)
        assert verdict is True
        assert runs.read_text(encoding="utf-8").count("run") == before, "helper re-ran on the awaited path"
        assert env_loader.get_secret_source_values(home).get("FRESH_TOKEN") == "applied"
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
async def test_same_task_second_prepare_success_replaces_request_receipt(
    tmp_path, monkeypatch, hydrate_secrets
):
    """#170910 F2 delta success control: the same task awaits prepare() twice for independent
    requests. The first preparation is warning-only (attempted, not applied); the helper is then
    fixed, so the second preparation applies off the loop and replaces this task's receipt with
    the updated label. The synchronous check binds that updated label; the helper never runs on
    the event loop."""
    from agent.secret_scope import get_secret
    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key
    from tests.waiting import async_wait_until

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    runs = root / "runs.log"
    payload = root / "helper-output.txt"
    payload.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\necho run >> {runs}\ncat {payload}\n", encoding="utf-8")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=b-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        calls: list[int] = []
        real = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
        loop_thread = threading.get_ident()

        await psp.await_authorization_ready(home)  # request 1: warning-only, receipt recorded
        assert calls and all(tid != loop_thread for tid in calls), calls
        receipt1 = psp._request_receipt(home)
        assert receipt1 is not None and receipt1[0].get("LABEL_TOKEN") is None

        payload.write_text("LABEL_TOKEN=updated\n", encoding="utf-8")  # helper fixed for request 2
        calls.clear()
        before = runs.read_text(encoding="utf-8").count("run")

        await psp.await_authorization_ready(home)  # same task, independent request
        assert calls and all(tid != loop_thread for tid in calls), calls
        assert hermes_home_key(home) in env_loader._APPLIED_HOMES
        receipt2 = psp._request_receipt(home)
        assert receipt2 is not None and receipt2[0].get("LABEL_TOKEN") == "updated"

        verdict = psp.authorize_under(
            home, lambda: get_secret("LABEL_TOKEN") == "updated", hydrate_secrets=hydrate_secrets)
        assert verdict is True
        assert runs.read_text(encoding="utf-8").count("run") == before + 1, "helper ran on the loop"
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("hydrate_secrets", [False, True])
async def test_same_task_second_prepare_failure_retires_earlier_receipt(
    tmp_path, monkeypatch, hydrate_secrets
):
    """#170910 F2 delta: a failed second prepare must not leave the first preparation's receipt
    authoritative. The same task awaits prepare() for a warning-only home (a receipt is recorded),
    the local .env input then changes and the second prepare's worker fails. The earlier receipt
    is retired, so the synchronous check reads the updated local input under the retryable pending
    policy instead of binding the earlier result, and no hydrate runs on the event loop."""
    import gateway.run_profile_scope as rps
    from agent.secret_scope import get_secret
    from agent.secret_sources import registry
    from gateway import profile_scope_prefetch as psp
    from hermes_cli import env_loader
    from tests.waiting import async_wait_until

    root = tmp_path / "hermes_home"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    payload = root / "helper-output.txt"
    payload.write_text("NOT a KEY=VALUE map yet\n", encoding="utf-8")
    helper = root / "helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {payload}\n", encoding="utf-8")
    helper.chmod(0o755)
    (home / "config.yaml").write_text(
        "secrets:\n  command:\n    enabled: true\n    command: " + str(helper) + "\n", encoding="utf-8")
    (home / ".env").write_text("B_ONLY_TOKEN=old-local\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        calls: list[int] = []
        real = env_loader.hydrate_profile_secret_sources

        def spy(h):
            calls.append(threading.get_ident())
            return real(h)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)
        loop_thread = threading.get_ident()

        await psp.await_authorization_ready(home)  # request 1: warning-only, receipt recorded
        assert calls and all(tid != loop_thread for tid in calls), calls
        receipt1 = psp._request_receipt(home)
        assert receipt1 is not None and receipt1[0].get("B_ONLY_TOKEN") == "old-local"

        (home / ".env").write_text("B_ONLY_TOKEN=updated-local\n", encoding="utf-8")

        def failing_worker(*_args, **_kwargs):
            raise RuntimeError("preparation worker failed")

        monkeypatch.setattr(rps, "prepare_profile_runtime_scope", failing_worker)
        calls.clear()

        await psp.await_authorization_ready(home)  # same task, independent request; fresh pull fails
        assert psp._request_receipt(home) is None, "a failed fresh preparation must retire the earlier receipt"
        assert psp._last_prepared(home) is None

        calls.clear()
        verdict = psp.authorize_under(
            home, lambda: get_secret("B_ONLY_TOKEN") == "updated-local", hydrate_secrets=hydrate_secrets)
        assert verdict is True, "the check bound the earlier receipt instead of the updated local input"
        assert [tid for tid in calls if tid == loop_thread] == [], calls
        await async_wait_until(lambda: not psp._REFRESHING, timeout=5, what="off-loop refresh to settle")
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()
