"""Regression contracts for /api/status, /api/profiles, and /api/model/info TTL caches."""
from __future__ import annotations

import asyncio
import os
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

from hermes_cli.web_routers import models as models_router
from hermes_cli.web_routers import profiles as profiles_router
from hermes_cli.web_routers import status as status_router


def test_status_coalesces_concurrent_calls_and_busts_on_file_change(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    cfg = home / "config.yaml"
    state = home / "gateway_state.json"
    cfg.write_text("model: {}\n", encoding="utf-8")
    state.write_text('{"gateway_state": "running"}', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    status_router.invalidate_status_cache()

    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_verified(_req):
        return False

    async def fake_compute(**_kw):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"gateway_state": "running", "seq": calls}

    monkeypatch.setattr(status_router, "_status_caller_verified", fake_verified)
    monkeypatch.setattr(status_router, "_webapp_caller_signed_out", lambda _r, _v: False)
    monkeypatch.setattr(status_router, "_compute_status", fake_compute)
    monkeypatch.setattr(status_router, "get_hermes_home", lambda: home)
    fake_req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(auth_required=False)))

    async def run():
        t1 = asyncio.create_task(status_router.get_status(request=fake_req))
        await started.wait()
        t2 = asyncio.create_task(status_router.get_status(request=fake_req))
        await asyncio.sleep(0.02)
        release.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1["seq"] == 1 and r2["seq"] == 1
        assert calls == 1

        # Mutate returned copy and ensure TTL cache serves unmutated copy
        r1["seq"] = 999
        r3 = await status_router.get_status(request=fake_req)
        assert r3["seq"] == 1
        assert calls == 1

        # Bump config.yaml mtime -> cache must bust immediately
        st = cfg.stat()
        cfg.write_text("model:\n  default: test\n", encoding="utf-8")
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        r4 = await status_router.get_status(request=fake_req)
        assert r4["seq"] == 2
        assert calls == 2

    asyncio.run(run())


def test_read_profiles_ttl_caches_and_invalidates(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    (home / "profiles").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    profiles_router.invalidate_profiles_list_cache()

    calls = 0

    def fake_list_profiles(lazy_skill_count=True):
        nonlocal calls
        calls += 1
        return [SimpleNamespace(name="default", path=home, is_default=True, display_name="Main")]

    import hermes_cli.profiles as profiles_mod
    import hermes_cli.gateway_connections as gw_conn

    monkeypatch.setattr(profiles_mod, "list_profiles", fake_list_profiles)
    monkeypatch.setattr(gw_conn, "local_machine_display_name", lambda: "")
    monkeypatch.setattr(profiles_router, "_unfinished_delete_rows", lambda: [])

    async def run():
        first = await profiles_router._read_profiles()
        first["profiles"][0]["name"] = "mutated"
        second = await profiles_router._read_profiles()
        assert calls == 1
        assert second["profiles"][0]["name"] == "default"

        profiles_router.invalidate_profiles_list_cache()
        third = await profiles_router._read_profiles()
        assert calls == 2
        assert third["profiles"][0]["name"] == "default"

    asyncio.run(run())


def test_model_info_caches_without_skills_profile_lock(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  default: GLM-5.3-Flash\n  provider: zai\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    models_router.invalidate_model_info_cache()

    calls = 0
    monkeypatch.setattr(models_router, "_config_profile_scope", lambda _p: nullcontext())
    monkeypatch.setattr(models_router, "_free_tier_pins_main_model", lambda _p: False)
    monkeypatch.setattr(
        models_router,
        "load_config",
        lambda: {"model": {"default": "GLM-5.3-Flash", "provider": "zai"}},
    )

    def fake_probe(*_a, **_kw):
        nonlocal calls
        calls += 1
        return 1_000_000

    monkeypatch.setattr(models_router, "_bounded_context_length_probe", fake_probe)

    # Hold _SKILLS_PROFILE_LOCK from another thread to prove get_model_info never acquires it.
    from hermes_cli import web_server_profiles

    locked = threading.Event()
    release = threading.Event()

    def hold_lock():
        with web_server_profiles._SKILLS_PROFILE_LOCK:
            locked.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=hold_lock)
    t.start()
    assert locked.wait(timeout=1.0)
    try:
        r1 = models_router.get_model_info()
        r1["capabilities"]["extra"] = True
        r2 = models_router.get_model_info()
        assert calls == 1
        assert r2["auto_context_length"] == 1_000_000
        assert "extra" not in r2["capabilities"]
    finally:
        release.set()
        t.join(timeout=2.0)
