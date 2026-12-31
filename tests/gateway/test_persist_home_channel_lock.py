"""Concurrent ``/sethome`` commands must not erase each other's home channel (HADESK-1493).

``persist_home_channel`` ran ``load_config`` → mutate → ``save_config`` with nothing spanning the
cycle. ``save_config``'s ``_CONFIG_LOCK`` only serializes the write itself, so two /sethome
commands (Telegram and Discord) both read the same snapshot and the second save erased the first
platform's ``platforms.<name>.home_channel``::

    T1 load (no platforms)      T2 load (no platforms)
    T1 set telegram.home_channel T2 set discord.home_channel
    T1 save (telegram)          T2 save (discord)   <- T1's write erased

The span now holds ``config_backend.CONFIG_MUTATION_LOCK`` — the same lock every dashboard config
writer takes — so the two writers serialize instead of clobbering.
"""

from __future__ import annotations

import threading

import hermes_yaml as yaml


def _race_second_sethome_into_first_writers_save(monkeypatch, first, second, timeout: float = 1.5):
    """Deterministic lost-write interleaving: ``first`` runs until it reaches ``save_config``,
    then ``second`` is started and ``first`` waits (up to ``timeout``) for ``second`` to
    ``load_config`` before saving. Unlocked, ``second`` loads the stale document and one of the
    two saves erases the other's home channel. With the RMW lock ``second`` blocks before its
    load, ``first``'s wait times out, and the two writes serialize."""
    import hermes_cli.config as cfg_mod

    real_save, real_load = cfg_mod.save_config, cfg_mod.load_config
    first_at_save, second_loaded = threading.Event(), threading.Event()
    gate = threading.Lock()

    def gated_save(config, *args, **kwargs):
        if not first_at_save.is_set():
            first_at_save.set()
            second_loaded.wait(timeout)
        with gate:
            return real_save(config, *args, **kwargs)

    def spied_load(*args, **kwargs):
        cfg = real_load(*args, **kwargs)
        # Any load while the first writer sits blocked in save_config is the second writer's.
        if first_at_save.is_set() and not gate.locked():
            second_loaded.set()
        return cfg

    monkeypatch.setattr(cfg_mod, "save_config", gated_save)
    monkeypatch.setattr(cfg_mod, "load_config", spied_load)

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    threads[0].start()
    assert first_at_save.wait(30), "first writer never reached save_config"
    threads[1].start()
    for t in threads:
        t.join(timeout=60)


def _on_disk() -> dict:
    from hermes_constants import get_hermes_home
    return yaml.safe_load((get_hermes_home() / "config.yaml").read_text(encoding="utf-8"))


def test_concurrent_sethome_for_two_platforms_keeps_both_home_channels(monkeypatch):
    """A Telegram /sethome and a Discord /sethome in flight together: both home channels survive."""
    from gateway.config import HomeChannel, Platform, persist_home_channel

    telegram = HomeChannel(platform=Platform.TELEGRAM, chat_id="111", name="telegram-home")
    discord = HomeChannel(platform=Platform.DISCORD, chat_id="222", name="discord-home")

    _race_second_sethome_into_first_writers_save(
        monkeypatch,
        lambda: persist_home_channel(telegram, enabled_if_new=True),
        lambda: persist_home_channel(discord, enabled_if_new=True),
    )

    platforms = _on_disk()["platforms"]
    assert platforms["telegram"]["home_channel"]["chat_id"] == "111", (
        "telegram home_channel lost to a concurrent discord /sethome — "
        "persist_home_channel's read-modify-write span is not serialized"
    )
    assert platforms["discord"]["home_channel"]["chat_id"] == "222", (
        "discord home_channel lost to a concurrent telegram /sethome — "
        "persist_home_channel's read-modify-write span is not serialized"
    )
