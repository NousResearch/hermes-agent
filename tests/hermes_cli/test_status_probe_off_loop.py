"""/api/status does its local file reads off the event loop (#143561).

The handler runs on the loop that also serves the session WebSocket (Desktop), so a blocking read
of config.yaml / auth.json there stalls every other request for as long as the disk takes.
"""

import asyncio
import threading

import pytest


class _Stop(Exception):
    pass


@pytest.mark.asyncio
async def test_status_config_stamp_read_runs_off_the_event_loop(monkeypatch):
    import hermes_cli.config as config_mod
    from hermes_cli.web_routers import status as status_router

    loop_thread = threading.get_ident()
    seen = []

    def _check_config_version(*_a, **_kw):
        seen.append(threading.get_ident())
        raise _Stop()

    monkeypatch.setattr(config_mod, "check_config_version", _check_config_version)
    with pytest.raises(_Stop):
        await asyncio.wait_for(status_router.get_status(), 10)
    assert seen, "the config stamp was never read"
    assert seen[0] != loop_thread, "check_config_version ran on the event loop thread"


def test_status_local_reads_cache_tracks_config_file_changes(tmp_path, monkeypatch):
    import hermes_cli.config as config_mod
    from hermes_cli.web_routers import status as status_router

    status_router._status_local_reads_cache.clear()
    monkeypatch.setattr(config_mod, "get_hermes_home", lambda: tmp_path)
    calls = []

    def _check_config_version():
        calls.append(1)
        return (60, 61)

    monkeypatch.setattr(config_mod, "check_config_version", _check_config_version)
    first = status_router._status_local_reads()
    assert status_router._status_local_reads() == first
    assert len(calls) == 1
    (tmp_path / "config.yaml").write_text("model: test\n")
    status_router._status_local_reads()
    assert len(calls) == 2


def test_configured_gateway_platforms_cache_tracks_config_file_changes(tmp_path, monkeypatch):
    import gateway.config as gateway_config
    from hermes_cli import web_server_gateway

    web_server_gateway._GATEWAY_PLATFORMS_CACHE.update(key=None, ts=0.0, data=None)
    monkeypatch.setattr(web_server_gateway, "get_hermes_home", lambda: tmp_path)
    calls = []

    class _Config:
        def get_connected_platforms(self):
            return [type("Platform", (), {"value": "telegram"})()]

    def _load():
        calls.append(1)
        return _Config()

    monkeypatch.setattr(gateway_config, "load_gateway_config", _load)
    assert web_server_gateway._load_configured_gateway_platforms() == {"telegram"}
    assert web_server_gateway._load_configured_gateway_platforms() == {"telegram"}
    assert len(calls) == 1
    (tmp_path / "config.yaml").write_text("platforms: change\n")
    web_server_gateway._load_configured_gateway_platforms()
    assert len(calls) == 2


def test_status_env_probes_cache_pressure_until_ttl(tmp_path, monkeypatch):
    import hermes_cli.config as config_mod
    from gateway import disk_status, memory_status
    from hermes_cli.web_routers import status as status_router

    status_router._status_pressure_cache.clear()
    status_router._fts_rebuild_absent_cache.clear()
    monkeypatch.setattr(config_mod, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(status_router, "_probe_state_db_cached", lambda _home: {"status": "ok"})
    memory_calls = []
    disk_calls = []
    monkeypatch.setattr(memory_status, "collect_memory_status",
                        lambda _home: memory_calls.append(1) or {"pressure": "ok"})
    monkeypatch.setattr(disk_status, "collect_disk_status",
                        lambda _home: disk_calls.append(1) or {"pressure": "ok"})
    first = status_router._status_env_probes(tmp_path)
    assert status_router._status_env_probes(tmp_path) == first
    assert len(memory_calls) == 1
    assert len(disk_calls) == 1
    monkeypatch.setattr(status_router, "_STATUS_PRESSURE_TTL", 0)
    status_router._status_env_probes(tmp_path)
    assert len(memory_calls) == 2
    assert len(disk_calls) == 2


def test_status_env_probes_retry_failed_pressure_probe(tmp_path, monkeypatch):
    import hermes_cli.config as config_mod
    from gateway import disk_status, memory_status
    from hermes_cli.web_routers import status as status_router

    status_router._status_pressure_cache.clear()
    status_router._fts_rebuild_absent_cache.clear()
    monkeypatch.setattr(config_mod, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(status_router, "_probe_state_db_cached", lambda _home: {"status": "ok"})
    memory_calls = []
    disk_calls = []

    def _memory(_home):
        memory_calls.append(1)
        if len(memory_calls) == 1:
            raise RuntimeError("transient")
        return {"pressure": "ok"}

    monkeypatch.setattr(memory_status, "collect_memory_status", _memory)
    monkeypatch.setattr(disk_status, "collect_disk_status",
                        lambda _home: disk_calls.append(1) or {"pressure": "ok"})
    assert status_router._status_env_probes(tmp_path)["memory"] == {"pressure": "unknown"}
    assert status_router._status_env_probes(tmp_path)["memory"] == {"pressure": "ok"}
    assert len(memory_calls) == 2
    assert len(disk_calls) == 1


def test_fts_rebuild_absent_cache_expires(tmp_path, monkeypatch):
    import persistence_assembly
    from hermes_cli.web_routers import status as status_router

    status_router._fts_rebuild_absent_cache.clear()
    calls = []

    class _Scope:
        profile_dir = tmp_path

    def _store_exists(_scope):
        calls.append(1)
        return False

    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda: _Scope())
    monkeypatch.setattr(persistence_assembly, "store_exists", _store_exists)
    monkeypatch.setattr(status_router, "_state_db_signature", lambda _profile_dir: ("sig",))
    assert status_router._fts_rebuild_status() is None
    assert status_router._fts_rebuild_status() is None
    assert len(calls) == 1
    status_router._fts_rebuild_absent_cache[tmp_path] = (("sig",), 0.0)
    assert status_router._fts_rebuild_status() is None
    assert len(calls) == 2
