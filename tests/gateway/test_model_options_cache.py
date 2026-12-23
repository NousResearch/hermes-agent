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
