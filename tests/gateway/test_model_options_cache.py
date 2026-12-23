"""Regression contracts for cached_build_model_options (GIL serialization + TTL cache)."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from hermes_cli import inventory


def _ctx():
    return inventory.ConfigContext(
        current_provider="zai",
        current_model="GLM-5.3-Flash",
        current_base_url="",
        user_providers={},
        custom_providers=[],
    )


def _setup_home(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / "profile"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  default: GLM-5.3-Flash\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    inventory.invalidate_model_options_cache()
    return home


def test_caches_and_returns_isolated_copies(tmp_path, monkeypatch):
    home = _setup_home(tmp_path, monkeypatch)
    calls = 0

    def fake_builder(ctx, **kwargs):
        nonlocal calls
        calls += 1
        return {"providers": [{"slug": "zai", "models": ["GLM-5.3-Flash"]}]}

    first = inventory.cached_build_model_options(_ctx(), profile_home=home, builder=fake_builder)
    first["providers"][0]["slug"] = "mutated"
    second = inventory.cached_build_model_options(_ctx(), profile_home=home, builder=fake_builder)

    assert calls == 1
    assert second["providers"][0]["slug"] == "zai"


def test_refresh_and_invalidate_bypass_cache(tmp_path, monkeypatch):
    home = _setup_home(tmp_path, monkeypatch)
    calls = 0

    def fake_builder(ctx, **kwargs):
        nonlocal calls
        calls += 1
        return {"providers": [], "seq": calls}

    assert inventory.cached_build_model_options(_ctx(), profile_home=home, builder=fake_builder)["seq"] == 1
    assert inventory.cached_build_model_options(_ctx(), profile_home=home, builder=fake_builder, refresh=True)["seq"] == 2
    assert inventory.cached_build_model_options(_ctx(), profile_home=home, builder=fake_builder)["seq"] == 1

    inventory.invalidate_model_options_cache()
    assert inventory.cached_build_model_options(_ctx(), profile_home=home, builder=fake_builder)["seq"] == 3


def test_concurrent_uncached_builds_serialize(tmp_path, monkeypatch):
    home_a = tmp_path / "a"
    home_b = tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    (home_a / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    (home_b / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    inventory.invalidate_model_options_cache()

    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_builder(ctx, **kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return {"providers": []}

    barrier = threading.Barrier(4)
    threads = [
        threading.Thread(
            target=lambda h=h: (barrier.wait(), inventory.cached_build_model_options(_ctx(), profile_home=h, builder=slow_builder))
        )
        for h in (home_a, home_b, tmp_path / "c", tmp_path / "d")
    ]
    for extra in (tmp_path / "c", tmp_path / "d"):
        extra.mkdir()
        (extra / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_active == 1


def _fake_conn(profile_home: Path):
    from types import SimpleNamespace
    authority = SimpleNamespace(
        profile_id=str(profile_home),
        runner=None,
        sessions={},
        authorize=lambda *a, **kw: None,
        agent=lambda ref: None,
    )
    actor = SimpleNamespace(
        profile_id=str(profile_home),
        capabilities=frozenset({"session:read"}),
    )
    ref = SimpleNamespace(session_id="")
    return SimpleNamespace(authority=authority, actor=actor), ref


def test_async_model_options_does_not_starve_executor(tmp_path, monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from gateway import run as gateway_run
    from gateway import session_config

    homes = []
    for name in ("p1", "p2", "p3", "p4"):
        h = tmp_path / name
        h.mkdir()
        (h / "config.yaml").write_text("model:\n  default: GLM-5.3-Flash\n", encoding="utf-8")
        homes.append(h)
    monkeypatch.setenv("HERMES_HOME", str(homes[0]))
    inventory.invalidate_model_options_cache()
    monkeypatch.setattr(gateway_run, "_profile_runtime_scope", lambda _h: nullcontext())
    monkeypatch.setattr(inventory, "session_picker_context", lambda *_a, **_kw: _ctx())

    active = 0
    max_active = 0
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()

    def slow_builder(ctx, **kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        started.set()
        release.wait(timeout=2.0)
        with lock:
            active -= 1
        return {"providers": [{"slug": "zai"}]}

    monkeypatch.setattr(inventory, "build_model_options_payload", slow_builder)

    async def run():
        loop = asyncio.get_running_loop()
        # Constrain executor to 2 workers: if queued model_options calls held threads,
        # the side probe would deadlock behind them until release.
        pool = ThreadPoolExecutor(max_workers=2)
        loop.set_default_executor(pool)
        try:
            tasks = [
                asyncio.create_task(session_config.model_options(*_fake_conn(h), {}))
                for h in homes
            ]
            await asyncio.to_thread(started.wait, 2.0)
            await asyncio.sleep(0.05)
            probe_t0 = time.monotonic()
            probe = await asyncio.wait_for(asyncio.to_thread(lambda: "ok"), timeout=0.5)
            probe_ms = (time.monotonic() - probe_t0) * 1000
            assert probe == "ok"
            assert probe_ms < 250
            release.set()
            results = await asyncio.gather(*tasks)
            assert len(results) == 4
            assert max_active == 1
        finally:
            release.set()
            pool.shutdown(wait=True)

    asyncio.run(run())


def test_async_model_options_warm_hit_bypasses_cold_queue(tmp_path, monkeypatch):
    import asyncio
    from contextlib import nullcontext
    from gateway import run as gateway_run
    from gateway import session_config

    warm_home = tmp_path / "warm"
    cold_home = tmp_path / "cold"
    for h in (warm_home, cold_home):
        h.mkdir()
        (h / "config.yaml").write_text("model:\n  default: GLM-5.3-Flash\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(warm_home))
    inventory.invalidate_model_options_cache()
    monkeypatch.setattr(gateway_run, "_profile_runtime_scope", lambda _h: nullcontext())
    monkeypatch.setattr(inventory, "session_picker_context", lambda *_a, **_kw: _ctx())

    calls = 0
    cold_started = threading.Event()
    cold_release = threading.Event()

    def controlled_builder(ctx, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"providers": [{"slug": "warm"}]}
        cold_started.set()
        cold_release.wait(timeout=2.0)
        return {"providers": [{"slug": "cold"}]}

    monkeypatch.setattr(inventory, "build_model_options_payload", controlled_builder)

    async def run():
        warm_conn, warm_ref = _fake_conn(warm_home)
        cold_conn, cold_ref = _fake_conn(cold_home)

        first = await session_config.model_options(warm_conn, warm_ref, {})
        assert first["providers"][0]["slug"] == "warm"

        cold_task = asyncio.create_task(session_config.model_options(cold_conn, cold_ref, {}))
        await asyncio.to_thread(cold_started.wait, 2.0)
        try:
            warm_hit = await asyncio.wait_for(
                session_config.model_options(warm_conn, warm_ref, {}), timeout=0.5
            )
            assert warm_hit["providers"][0]["slug"] == "warm"
        finally:
            cold_release.set()
        cold_res = await cold_task
        assert cold_res["providers"][0]["slug"] == "cold"
        assert calls == 2

    asyncio.run(run())
