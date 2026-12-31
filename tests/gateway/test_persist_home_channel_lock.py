"""Concurrent ``/sethome`` commands must not erase each other's home channel (HADESK-1493).

``persist_home_channel`` ran ``load_config`` → mutate → ``save_config`` with nothing spanning the
cycle. ``save_config``'s ``_CONFIG_LOCK`` only serializes the write itself, so two /sethome
commands (Telegram and Discord) both read the same snapshot and the second save erased the first
platform's ``platforms.<name>.home_channel``::

    T1 load (no platforms)      T2 load (no platforms)
    T1 set telegram.home_channel T2 set discord.home_channel
    T1 save (telegram)          T2 save (discord)   <- T1's write erased

The span now holds ``config_backend.config_mutation_lock()`` — the same lock every dashboard config
writer takes, and (through the config file's advisory lock) writers in other processes too — so the
two writers serialize instead of clobbering.
"""

from __future__ import annotations

import threading
from pathlib import Path

import hermes_yaml as yaml
from tests.waiting import wait_until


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

    failures: list[BaseException] = []

    def _run(writer):
        try:
            writer()
        except BaseException as exc:  # surfaced below, never swallowed by a thread
            failures.append(exc)

    threads = [threading.Thread(target=_run, args=(first,)), threading.Thread(target=_run, args=(second,))]
    threads[0].start()
    assert first_at_save.wait(30), "first writer never reached save_config"
    threads[1].start()
    for thread in threads:
        thread.join(timeout=30)
    assert not [t for t in threads if t.is_alive()], "a set-home writer is still blocked"
    assert not failures, failures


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


_CHILD_DASHBOARD_SAVE = """
import os, sys
from pathlib import Path

from tests.waiting import wait_until

ready, go = Path(os.environ["RACE_CHILD_READY"]), Path(os.environ["RACE_CHILD_GO"])
import hermes_cli.config as cfg_mod
real_save = cfg_mod.save_config

def gated_save(config, *args, **kwargs):
    ready.write_text("1", encoding="utf-8")
    try:
        wait_until(go.exists, timeout=2, what="the parent sethome to finish")
    except AssertionError:
        # The parent waits on this process's file lock: save first and let it load the result.
        pass
    return real_save(config, *args, **kwargs)

cfg_mod.save_config = gated_save
from starlette.testclient import TestClient
from hermes_cli import web_server

client = TestClient(web_server.app)
client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
resp = client.put("/api/config", json={"config": {"display": {"personality": "canary"}}})
sys.exit(0 if resp.status_code == 200 else 1)
"""


def _wait_for_child_ready(child, ready, timeout: float = 60.0) -> None:
    wait_until(lambda: ready.exists() or child.poll() is not None, timeout=timeout,
               what="the dashboard child to reach its save")
    if ready.exists():
        return
    out, err = child.communicate()
    raise AssertionError(f"dashboard child exited before its save: {child.returncode}\n{out}\n{err}")


def test_sethome_survives_another_process_dashboard_save(tmp_path):
    """A dashboard autosave in ANOTHER process holds its load→save span while /sethome runs.

    In-process locking cannot serialize the two: the dashboard process loaded the pre-/sethome
    config and its save would write that stale copy back. ``persist_home_channel`` takes the
    shared cross-process config lock for its span, so the other process's save either happens
    before its read (both updates survive) or waits for it.
    """
    import os
    import subprocess
    import sys

    import pytest

    pytest.importorskip("starlette.testclient")
    from gateway.config import HomeChannel, Platform, persist_home_channel
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    ready, go = tmp_path / "child-ready", tmp_path / "parent-done"
    env = {**os.environ, "RACE_CHILD_READY": str(ready), "RACE_CHILD_GO": str(go)}
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD_DASHBOARD_SAVE],
        cwd=Path(__file__).resolve().parents[2], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        _wait_for_child_ready(child, ready)  # it loaded the snapshot from before this /sethome
        persist_home_channel(
            HomeChannel(platform=Platform.TELEGRAM, chat_id="555", name="telegram-home"),
            enabled_if_new=True)
        go.write_text("1", encoding="utf-8")
        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, (child.returncode, out, err)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()

    on_disk = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert on_disk["platforms"]["telegram"]["home_channel"]["chat_id"] == "555", (
        "home_channel erased by another process's stale dashboard save — "
        "persist_home_channel does not hold the cross-process config lock"
    )
    assert on_disk["display"]["personality"] == "canary"
