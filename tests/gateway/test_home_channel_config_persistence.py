"""Regression for #179848: persist_home_channel() must serialize the whole read-modify-write.

It used to load config.yaml, mutate one platform's home_channel, and save without a lock spanning
the cycle. Two /sethome calls, or /sethome racing another config writer's full save, read the same
snapshot and the last save silently dropped the other update.
"""

from __future__ import annotations

import threading

import pytest


def _home(platform_name: str, chat_id: str, name: str):
    from gateway.config import HomeChannel, Platform

    return HomeChannel(platform=Platform(platform_name), chat_id=chat_id, name=name)


def test_concurrent_persist_home_channel_preserves_both_platforms(monkeypatch):
    from gateway.config import persist_home_channel
    import hermes_cli.config as cfg

    cfg.save_config({"platforms": {}})
    telegram = _home("telegram", "-1001", "tg-home")
    discord = _home("discord", "2002", "dc-home")

    real_load = cfg.load_config
    first_loaded = threading.Event()
    release_first = threading.Event()
    second_loaded = threading.Event()
    first = threading.Thread(
        target=persist_home_channel, args=(telegram,), kwargs={"enabled_if_new": True}, daemon=True
    )
    second = threading.Thread(
        target=persist_home_channel, args=(discord,), kwargs={"enabled_if_new": True}, daemon=True
    )

    def gated_load(*args, **kwargs):
        snapshot = real_load(*args, **kwargs)
        if threading.current_thread() is first:
            first_loaded.set()
            release_first.wait(timeout=10.0)
        else:
            second_loaded.set()
        return snapshot

    second_started = False
    with monkeypatch.context() as m:
        m.setattr(cfg, "load_config", gated_load)
        first.start()
        try:
            assert first_loaded.wait(timeout=10.0), "first persist_home_channel never loaded config"
            second.start()
            second_started = True
            # Unserialized, the second caller reaches load at once from the same stale snapshot.
            # Serialized, it waits behind the first caller until that save commits.
            second_loaded.wait(timeout=2.0)
        finally:
            release_first.set()
            first.join(timeout=10.0)
            if second_started:
                second.join(timeout=10.0)

    assert not first.is_alive(), "first persist_home_channel hung"
    if second_started:
        assert not second.is_alive(), "second persist_home_channel hung"
    platforms = cfg.load_config().get("platforms") or {}
    assert (platforms.get("telegram") or {}).get("home_channel") == telegram.to_dict()
    assert (platforms.get("discord") or {}).get("home_channel") == discord.to_dict()


@pytest.mark.parametrize(
    "writer_lock_name",
    ["CONFIG_MUTATION_LOCK", "_CONFIG_LOCK"],
    ids=["dashboard-style", "config-lock-writer"],
)
def test_home_channel_survives_concurrent_full_config_save(monkeypatch, writer_lock_name):
    """A full-document save carrying a stale snapshot must not erase the persisted home."""
    from gateway.config import persist_home_channel
    from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
    import hermes_cli.config as cfg

    cfg.save_config({"platforms": {}})
    telegram = _home("telegram", "-1001", "tg-home")
    lock = CONFIG_MUTATION_LOCK if writer_lock_name == "CONFIG_MUTATION_LOCK" else cfg._CONFIG_LOCK

    real_load = cfg.load_config
    persist_loaded = threading.Event()
    persist_thread = threading.Thread(
        target=persist_home_channel, args=(telegram,), kwargs={"enabled_if_new": True}, daemon=True
    )

    def spied_load(*args, **kwargs):
        snapshot = real_load(*args, **kwargs)
        if threading.current_thread() is persist_thread:
            persist_loaded.set()
        return snapshot

    started = False
    with monkeypatch.context() as m:
        m.setattr(cfg, "load_config", spied_load)
        try:
            with lock:
                # A config writer's state after its load and before its full-document save.
                stale = cfg.load_config()
                persist_thread.start()
                started = True
                # Without a shared lock the persist caller loads the same stale snapshot at once.
                # With it, the persist caller waits for this save before reading the fresh file.
                persist_loaded.wait(timeout=2.0)
                stale.setdefault("dashboard", {})["theme"] = "midnight"
                cfg.save_config(stale)
        finally:
            if started:
                persist_thread.join(timeout=10.0)

    assert not persist_thread.is_alive(), "persist_home_channel hung"
    config = cfg.load_config()
    platforms = config.get("platforms") or {}
    assert (platforms.get("telegram") or {}).get("home_channel") == telegram.to_dict()
    assert (config.get("dashboard") or {}).get("theme") == "midnight"
