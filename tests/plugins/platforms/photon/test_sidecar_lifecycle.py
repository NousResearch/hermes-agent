"""Sidecar lifecycle tests: orphan reaping and parent-death wiring.

A hard gateway exit used to leave the detached Node sidecar squatting the
loopback port with a token the next gateway run doesn't know — every
replacement spawn then died on EADDRINUSE. These tests cover the startup
reaper (`_reap_stale_sidecar`) and the stdin-pipe lifetime binding, without
spawning Node or binding ports.
"""
from __future__ import annotations

import asyncio
import importlib.util
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.photon import adapter as photon_adapter
from plugins.platforms.photon import sidecar_paths
from plugins.platforms.photon.adapter import PhotonAdapter
from tests.waiting import async_wait_until


@pytest.fixture(autouse=True)
def supported_node(monkeypatch):
    def version(cmd, **kwargs):
        assert cmd[-1] == "--version"
        return subprocess.CompletedProcess(cmd, 0, "v24.0.0\n")

    monkeypatch.setattr(photon_adapter.subprocess, "run", version)


def _make_adapter(monkeypatch: pytest.MonkeyPatch) -> PhotonAdapter:
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    # Stand-in for PM's node; the user's PATH node is never picked up.
    monkeypatch.setattr(photon_adapter, "find_node_executable", lambda _name: "/pm/node")
    cfg = PlatformConfig(enabled=True, token="", extra={})
    return PhotonAdapter(cfg)


def _make_local_adapter(monkeypatch: pytest.MonkeyPatch) -> PhotonAdapter:
    # Local mode must not leak stale cloud credentials into the child.
    monkeypatch.setenv("PHOTON_PROJECT_ID", "stale-cloud-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "stale-cloud-secret")
    monkeypatch.setattr(photon_adapter, "find_node_executable", lambda _name: "/pm/node")
    cfg = PlatformConfig(enabled=True, token="", extra={"imessage_mode": "local"})
    return PhotonAdapter(cfg)


def _seed_manifests(sidecar_dir) -> None:
    (sidecar_dir / "package.json").write_text(
        '{"name": "photon-sidecar"}', encoding="utf-8"
    )
    (sidecar_dir / "package-lock.json").write_text(
        '{"lockfileVersion": 3}', encoding="utf-8"
    )


class _ProbeClient:
    """Fake httpx.AsyncClient whose /healthz probe behavior is injectable."""

    connects = True

    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    async def __aenter__(self) -> _ProbeClient:
        return self

    async def __aexit__(self, *a: object) -> bool:
        return False

    async def post(self, *a: Any, **k: Any) -> Any:
        if not self.connects:
            raise photon_adapter.httpx.ConnectError("connection refused")

        class _Resp:
            status_code = 401  # orphan with a different token

        return _Resp()


def _capture_kills(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    kills: list[tuple[int, int]] = []

    def _fake_kill(pid: int, sig: int) -> None:
        kills.append((pid, sig))

    monkeypatch.setattr(photon_adapter.os, "kill", _fake_kill)
    return kills


@pytest.mark.asyncio
async def test_reap_noop_when_port_free(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _make_adapter(monkeypatch)

    class _Refused(_ProbeClient):
        connects = False

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _Refused)
    kills = _capture_kills(monkeypatch)

    await adapter._reap_stale_sidecar()

    assert kills == []


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", [False, True])
async def test_old_node_refused_before_install(monkeypatch: pytest.MonkeyPatch, custom: bool) -> None:
    selected = "/custom/node" if custom else "/pm/node"
    monkeypatch.setenv("PHOTON_NODE_BIN", selected if custom else "")
    adapter = _make_adapter(monkeypatch)

    def version(cmd, **kwargs):
        assert cmd == [selected, "--version"]
        return subprocess.CompletedProcess(cmd, 0, "v23.11.0\n")

    async def unexpected_install():
        pytest.fail("must reject unsupported Node before installing dependencies")

    monkeypatch.setattr(photon_adapter.subprocess, "run", version)
    monkeypatch.setattr(adapter, "_ensure_sidecar_deps", unexpected_install)
    with pytest.raises(photon_adapter.PhotonSidecarStartupError, match="Node 24.*PHOTON_NODE_BIN") as err:
        await adapter._start_sidecar()
    assert not err.value.retryable


@pytest.mark.asyncio
async def test_start_sidecar_spawns_with_stdin_pipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The spawn must hold a stdin pipe and enable the sidecar's EOF watch."""
    adapter = _make_adapter(monkeypatch)

    async def _no_reap() -> None:
        pass

    monkeypatch.setattr(adapter, "_reap_stale_sidecar", _no_reap)
    (tmp_path / "node_modules" / "spectrum-ts").mkdir(parents=True)
    _seed_manifests(tmp_path)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)

    spawned: dict[str, Any] = {}
    hidden_flags = 0x08000000
    monkeypatch.setattr(
        "hermes_cli._subprocess_compat.windows_hide_flags",
        lambda: hidden_flags,
    )

    class _FakeProc:
        pid = 999
        stdout = None
        stdin = None

        @staticmethod
        def poll() -> None:
            return None

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned["cmd"] = cmd
        spawned["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(photon_adapter.subprocess, "Popen", _fake_popen)

    class _HealthyClient(_ProbeClient):
        async def post(self, *a: Any, **k: Any) -> Any:
            class _Resp:
                status_code = 200

            return _Resp()

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _HealthyClient)

    await adapter._start_sidecar()

    kwargs = spawned["kwargs"]
    assert kwargs["stdin"] is subprocess.PIPE
    assert kwargs["env"]["PHOTON_SIDECAR_WATCH_STDIN"] == "1"
    assert kwargs["creationflags"] == hidden_flags


@pytest.mark.asyncio
async def test_start_sidecar_local_mode_omits_cloud_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    adapter = _make_local_adapter(monkeypatch)

    async def _no_reap() -> None:
        pass

    monkeypatch.setattr(adapter, "_reap_stale_sidecar", _no_reap)
    (tmp_path / "node_modules" / "spectrum-ts").mkdir(parents=True)
    _seed_manifests(tmp_path)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)

    spawned: dict[str, Any] = {}

    class _FakeProc:
        pid = 999
        stdout = None
        stdin = None

        @staticmethod
        def poll() -> None:
            return None

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned["kwargs"] = kwargs
        return _FakeProc()

    monkeypatch.setattr(photon_adapter.subprocess, "Popen", _fake_popen)

    class _HealthyClient(_ProbeClient):
        async def post(self, *a: Any, **k: Any) -> Any:
            class _Resp:
                status_code = 200

            return _Resp()

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _HealthyClient)

    await adapter._start_sidecar()

    env = spawned["kwargs"]["env"]
    assert env["PHOTON_IMESSAGE_MODE"] == "local"
    assert "PHOTON_PROJECT_ID" not in env
    assert "PHOTON_PROJECT_SECRET" not in env


@pytest.mark.asyncio
async def test_start_sidecar_cold_installs_missing_deps(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Missing dependencies are installed into the resolved writable sidecar."""
    adapter = _make_adapter(monkeypatch)
    _seed_manifests(tmp_path)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)

    installs: list[str] = []

    def _fake_install() -> None:
        installs.append("ran")
        (tmp_path / "node_modules" / "spectrum-ts").mkdir(parents=True)

    monkeypatch.setattr(photon_adapter, "_reinstall_sidecar_deps", _fake_install)

    async def _no_reap() -> None:
        pass

    monkeypatch.setattr(adapter, "_reap_stale_sidecar", _no_reap)

    class _FakeProc:
        pid = 999
        stdout = None
        stdin = None

        @staticmethod
        def poll() -> None:
            return None
    monkeypatch.setattr(
        photon_adapter.subprocess, "Popen", lambda *a, **k: _FakeProc()
    )

    class _HealthyClient(_ProbeClient):
        async def post(self, *a: Any, **k: Any) -> Any:
            class _Resp:
                status_code = 200

            return _Resp()

    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _HealthyClient)

    await adapter._start_sidecar()

    assert installs == ["ran"]


@pytest.mark.asyncio
async def test_start_sidecar_reinstalls_empty_node_modules(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A partial/aborted npm install leaves an empty node_modules/ behind.

    _start_sidecar() must treat it as not-installed the same way
    check_requirements() does (both go through sidecar_deps_installed())
    instead of spawning a sidecar that immediately crashes on a missing
    spectrum-ts module. With the NS-606 cold-install path, "treat as
    not-installed" means: attempt a reinstall, and raise the actionable
    error if that still doesn't produce spectrum-ts.
    """
    adapter = _make_adapter(monkeypatch)
    _seed_manifests(tmp_path)
    (tmp_path / "node_modules").mkdir()  # empty — spectrum-ts absent
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)

    installs: list[str] = []
    monkeypatch.setattr(
        photon_adapter, "_reinstall_sidecar_deps", lambda: installs.append("ran")
    )

    with pytest.raises(RuntimeError, match="could not be installed"):
        await adapter._start_sidecar()

    assert installs == ["ran"]


@pytest.mark.asyncio
async def test_start_sidecar_raises_when_cold_install_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """If the bootstrap install can't produce node_modules, fail with the
    actionable error (surfaced as SIDECAR_FAILED by connect())."""
    adapter = _make_adapter(monkeypatch)
    _seed_manifests(tmp_path)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)
    monkeypatch.setattr(photon_adapter, "_reinstall_sidecar_deps", lambda: None)

    with pytest.raises(RuntimeError, match="could not be installed"):
        await adapter._start_sidecar()


@pytest.mark.asyncio
async def test_start_sidecar_refuses_conflicted_manifest_before_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)
    (tmp_path / "package.json").write_text(
        "<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> main\n", encoding="utf-8"
    )
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    installs: list[str] = []
    monkeypatch.setattr(
        photon_adapter, "_reinstall_sidecar_deps", lambda: installs.append("ran")
    )

    with pytest.raises(
        photon_adapter.PhotonSidecarStartupError,
        match="contains unresolved merge-conflict markers",
    ) as exc_info:
        await adapter._start_sidecar()

    assert exc_info.value.code == "SIDECAR_MANIFEST_INVALID"
    assert exc_info.value.retryable is True
    assert installs == []


@pytest.mark.asyncio
async def test_reap_inspects_listeners_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listener inspection must not block the shared gateway event loop.

    ``_find_listener_pids`` shells out to ``lsof`` (timeout=5s) and
    ``_pid_is_sidecar`` runs a ``ps`` per candidate pid (timeout=5s each), so
    inline this holds the loop for 5 + 5·N seconds. ``_reap_stale_sidecar`` is
    awaited from ``_start_sidecar``, which runs on every reconnect — exactly
    when a crashed gateway left an orphan — so the stall lands on a live
    gateway still serving every other platform.
    """
    import threading

    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(photon_adapter.sys, "platform", "linux")
    monkeypatch.setattr(photon_adapter.httpx, "AsyncClient", _ProbeClient)

    main_thread = threading.current_thread()
    seen: dict[str, Any] = {}

    def _fake_find(port: int) -> list[int]:
        seen["find"] = threading.current_thread()
        return [4242]

    def _fake_is_sidecar(pid: int) -> bool:
        seen["ps"] = threading.current_thread()
        return True

    monkeypatch.setattr(adapter, "_find_listener_pids", _fake_find)
    monkeypatch.setattr(adapter, "_pid_is_sidecar", _fake_is_sidecar)
    monkeypatch.setattr(adapter, "_pid_alive", lambda pid: False)
    _capture_kills(monkeypatch)

    await adapter._reap_stale_sidecar()

    assert seen.get("find") is not None, "lsof lookup never ran"
    assert seen.get("ps") is not None, "ps check never ran"
    for label in ("find", "ps"):
        assert seen[label] is not main_thread, (
            f"{label} ran on the event-loop thread; the listener inspection "
            "must be dispatched via asyncio.to_thread so a 5s lsof/ps spawn "
            "can't freeze every other platform on the gateway loop"
        )



def _import_photon_for_another_profile(monkeypatch: pytest.MonkeyPatch, name: str):
    """Import the plugin package a second time under its own module name, as the plugin loader does for
    every served profile after the first (``hermes_plugins.<slug>__home_<digest>``)."""
    plugin_dir = Path(photon_adapter.__file__).parent
    spec = importlib.util.spec_from_file_location(name, plugin_dir / "__init__.py",
                                                  submodule_search_locations=[str(plugin_dir)])
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, package)
    spec.loader.exec_module(package)
    loaded = {key: sys.modules.pop(key) for key in list(sys.modules) if key.startswith(f"{name}.")}
    for key, module in loaded.items():  # recorded as new keys, so teardown removes them again
        monkeypatch.setitem(sys.modules, key, module)
    return loaded[f"{name}.adapter"], loaded[f"{name}.sidecar_paths"]


@pytest.mark.asyncio
async def test_concurrent_profile_connects_install_shared_sidecar_deps_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    """Multiplexed profiles connect concurrently, each through its own import of this plugin, and they all
    run the one sidecar dir while ``npm ci`` removes node_modules before installing: a connect that starts
    while another profile's install is running waits for it, even once that install has created
    spectrum-ts, instead of starting a second install or spawning against the half-written tree."""
    _seed_manifests(tmp_path)
    other_adapter, other_paths = _import_photon_for_another_profile(monkeypatch, "photon_second_profile_import")
    state = {"installed": False, "running": 0, "overlap": 0, "installs": 0}
    guard, second_reached, install_running_at_second_check = threading.Lock(), threading.Event(), []

    def reinstall() -> None:
        with guard:
            state["running"] += 1
            state["installs"] += 1
            state["overlap"] = max(state["overlap"], state["running"])
            state["installed"] = True  # npm creates node_modules/spectrum-ts before the install completes
        second_reached.wait(5)  # finish once the second connect has started looking at the sidecar dir
        with guard:
            state["running"] -= 1

    def installed_seen_by(module) -> bool:
        if module is other_adapter:
            with guard:  # recorded before the installer is released, so the result cannot race it
                install_running_at_second_check.append(state["running"] > 0)
            second_reached.set()
        return state["installed"]

    def second_sidecar_dir() -> Path:
        second_reached.set()
        return tmp_path

    for module, paths in ((photon_adapter, sidecar_paths), (other_adapter, other_paths)):
        monkeypatch.setattr(paths, "_SIDECAR_DIR", tmp_path)
        monkeypatch.setattr(module, "sidecar_deps_installed", lambda module=module: installed_seen_by(module))
        monkeypatch.setattr(module, "_sidecar_deps_stale", lambda: False)
        monkeypatch.setattr(module, "_reinstall_sidecar_deps", reinstall)
        monkeypatch.setattr(module, "find_node_executable", lambda _name: "/pm/node")
    monkeypatch.setattr(other_adapter, "_sidecar_dir", second_sidecar_dir)
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    first, second = (module.PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
                     for module in (photon_adapter, other_adapter))

    first_connect = asyncio.ensure_future(first._ensure_sidecar_deps())
    await async_wait_until(lambda: state["running"] == 1, timeout=5, what="the first profile's install to start")
    await asyncio.gather(first_connect, second._ensure_sidecar_deps())

    assert (state["installs"], state["overlap"], install_running_at_second_check) == (1, 1, [False])


@pytest.mark.asyncio
@pytest.mark.parametrize(("writable", "installed", "outcome"), [
    (True, True, ("SIDECAR_LOCK_FAILED", True)),  # another profile may be installing: retry, never go on
    (False, True, None),  # a read-only tree with baked deps starts as it is
    (False, False, ("SIDECAR_DEPS_MISSING", False)),
])
async def test_unopenable_install_lock_never_installs_unlocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path, writable: bool, installed: bool, outcome,
) -> None:
    """Without the install lock a connect cannot know whether another profile is installing, so it never runs
    npm, and in a writable sidecar dir it does not start on deps another profile may be rewriting."""
    adapter = _make_adapter(monkeypatch)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)
    _seed_manifests(tmp_path)
    (tmp_path / ".photon-install.lock").mkdir()  # opening it as a file fails
    installs = []
    monkeypatch.setattr(photon_adapter, "_dir_writable", lambda _path: writable)
    monkeypatch.setattr(photon_adapter, "sidecar_deps_installed", lambda: installed)
    monkeypatch.setattr(photon_adapter, "_sidecar_deps_stale", lambda: True)
    monkeypatch.setattr(photon_adapter, "_reinstall_sidecar_deps", lambda: installs.append(1))

    if outcome is None:
        await adapter._ensure_sidecar_deps()
    else:
        with pytest.raises(photon_adapter.PhotonSidecarStartupError) as raised:
            await adapter._ensure_sidecar_deps()
        assert (raised.value.code, raised.value.retryable) == outcome
    assert installs == []
