"""Presence-watchdog tests.

spectrum-ts only reconnects when its inbound iterator throws or ends; a
half-open ("zombie") gRPC socket makes the iterator hang forever (no error, no
end), so inbound silently dies until the sidecar is restarted. The adapter's
presence watchdog probes the upstream channel via the sidecar's ``/probe``
endpoint and respawns the sidecar after repeated probe failures.

These tests exercise the watchdog's decision logic (probe -> count failures ->
respawn; success resets; recent inbound traffic skips the probe) without
spawning Node, binding ports, or hitting the network.
"""
from __future__ import annotations

import errno
import io
import time
from typing import Any
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.photon.adapter import PhotonAdapter


def _make_adapter(monkeypatch: pytest.MonkeyPatch, **extra: Any) -> PhotonAdapter:
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    cfg = PlatformConfig(enabled=True, token="", extra=dict(extra))
    return PhotonAdapter(cfg)




def test_probe_config_explicit_zero_disables_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    # Explicit 0 in extra must NOT fall through to the default (``or`` bug):
    # a non-positive interval is the documented escape hatch that disables the watchdog.
    a = _make_adapter(monkeypatch, probe_interval_seconds=0)
    assert a._probe_interval == 0
    assert a._probe_enabled is False


def test_probe_config_invalid_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unparseable values degrade to defaults instead of aborting construction.
    a = _make_adapter(monkeypatch, probe_interval_seconds="soon", probe_timeout_seconds=None,
                      probe_max_failures="lots")
    assert a._probe_interval == 600.0
    assert a._probe_timeout == 10.0
    assert a._probe_max_failures == 3
    assert a._probe_enabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence,respawns,failures", [
    (["hung", "hung", "hung"], 1, 3),
    (["hung", "hung", "alive", "hung", "hung"], 0, 2),
    (["hung", "inconclusive", "hung"], 0, 2),
    (["recent", "hung"], 0, 1),
])
async def test_watchdog_decisions(monkeypatch, sequence, respawns, failures):
    import plugins.platforms.photon.adapter as module

    adapter = _make_adapter(monkeypatch, probe_max_failures=3)
    adapter._watchdog_running = True
    steps = iter(sequence)
    verdicts = iter([step for step in sequence if step != "recent"])
    probe = AsyncMock(side_effect=lambda: next(verdicts))
    respawn = AsyncMock()

    async def tick(_delay):
        step = next(steps, None)
        if step is None:
            raise asyncio.CancelledError
        adapter._last_upstream_activity = time.monotonic() - (0 if step == "recent" else 999)

    monkeypatch.setattr(module, "asyncio", SimpleNamespace(sleep=tick, CancelledError=asyncio.CancelledError))
    monkeypatch.setattr(adapter, "_probe_once", probe)
    monkeypatch.setattr(adapter, "_respawn_sidecar", respawn)
    task = asyncio.create_task(adapter._presence_watchdog())
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert respawn.await_count == respawns
        assert probe.await_count == len(sequence) - sequence.count("recent")
        assert adapter._probe_failures == failures
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_three_sidecar_hung_verdicts_respawn_sidecar(monkeypatch) -> None:
    """Real ``_probe_once`` path: three consecutive 503 ``{"outcome": "hung"}`` bodies
    accumulate ``_probe_failures`` and trip the respawn (#180473)."""
    import plugins.platforms.photon.adapter as module

    adapter = _make_adapter(monkeypatch, probe_max_failures=3)
    adapter._watchdog_running = True

    class _Resp:
        status_code = 503

        def json(self):
            return {"ok": False, "alive": False, "outcome": "hung"}

    class _Client:
        async def post(self, *args, **kwargs):
            return _Resp()

    adapter._http_client = _Client()  # type: ignore[assignment]
    respawn = AsyncMock()
    monkeypatch.setattr(adapter, "_respawn_sidecar", respawn)

    ticks = 0

    async def tick(_delay):
        nonlocal ticks
        ticks += 1
        if ticks > 3:
            raise asyncio.CancelledError
        adapter._last_upstream_activity = time.monotonic() - 999

    monkeypatch.setattr(module, "asyncio", SimpleNamespace(sleep=tick, CancelledError=asyncio.CancelledError))
    task = asyncio.create_task(adapter._presence_watchdog())
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert adapter._probe_failures == 3
        assert respawn.await_count == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# -- Respawn retry / late-ready sidecar state machines (#180473 review) -------

class _FakeProc:
    """Minimal ``subprocess.Popen`` stand-in (alive while ``returncode`` is None)."""

    def __init__(self, pid: int = 4242, alive: bool = True) -> None:
        self.pid = pid
        self.returncode = None if alive else 1
        self.stdin = self.stdout = None

    def poll(self):
        return self.returncode


def _ok_client():
    class _Client:
        async def post(self, *args, **kwargs):
            return SimpleNamespace(status_code=200)

    return _Client()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    RuntimeError("Photon sidecar did not become ready within 15s"),
    OSError(errno.EAGAIN, "Resource temporarily unavailable"),
], ids=["readiness-timeout", "popen-eagain"])
async def test_failed_respawn_is_retried_on_the_next_probe(monkeypatch, failure) -> None:
    """A failed ``_start_sidecar`` latches ``_respawn_pending``; because refused probes are
    inconclusive (and never count), the watchdog itself must retry or Photon stays offline."""
    import plugins.platforms.photon.adapter as module

    adapter = _make_adapter(monkeypatch, probe_max_failures=3)
    adapter._running = True
    adapter._inbound_running = True
    adapter._watchdog_running = True
    stop = AsyncMock()
    start = AsyncMock(side_effect=[failure, None])
    monkeypatch.setattr(adapter, "_stop_sidecar", stop)
    monkeypatch.setattr(adapter, "_start_sidecar", start)
    monkeypatch.setattr(adapter, "_probe_once", AsyncMock(return_value="inconclusive"))

    await adapter._respawn_sidecar("3 consecutive hung probes")
    assert adapter._respawn_pending is True
    assert start.await_count == 1

    ticks = 0

    async def tick(_delay):
        nonlocal ticks
        ticks += 1
        if ticks > 1:
            raise asyncio.CancelledError
        adapter._last_upstream_activity = time.monotonic() - 999

    monkeypatch.setattr(module, "asyncio", SimpleNamespace(sleep=tick, CancelledError=asyncio.CancelledError))
    task = asyncio.create_task(adapter._presence_watchdog())
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert adapter._respawn_pending is False
    assert start.await_count == 2
    assert stop.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("verdict", "pending"), [
    ("inconclusive", True),
    ("hung", True),  # a latched retry must not fall through into the hung branch
    ("hung", False),  # ...and a hung verdict alone must not respawn over the fatal reconnect
], ids=["pending-inconclusive", "pending-hung", "hung-without-pending"])
async def test_supervisor_crash_recovery_is_not_competed_with(monkeypatch, verdict, pending) -> None:
    """``_supervise_sidecar`` owns the exited-process case via ``SIDECAR_CRASHED``; neither a
    latched watchdog retry nor a hung verdict may respawn once that fatal reconnect is armed."""
    import plugins.platforms.photon.adapter as module

    adapter = _make_adapter(monkeypatch)
    adapter._running = True
    adapter._inbound_running = True
    adapter._watchdog_running = True
    adapter._respawn_pending = pending
    adapter._probe_failures = adapter._probe_max_failures  # a hung verdict would otherwise trip a respawn
    adapter._set_fatal_error("SIDECAR_CRASHED", "Photon sidecar exited unexpectedly (code 1)", retryable=True)
    respawn = AsyncMock()
    monkeypatch.setattr(adapter, "_respawn_sidecar", respawn)
    monkeypatch.setattr(adapter, "_probe_once", AsyncMock(return_value=verdict))

    ticks = 0

    async def tick(_delay):
        nonlocal ticks
        ticks += 1
        if ticks > 1:
            raise asyncio.CancelledError
        adapter._last_upstream_activity = time.monotonic() - 999

    monkeypatch.setattr(module, "asyncio", SimpleNamespace(sleep=tick, CancelledError=asyncio.CancelledError))
    task = asyncio.create_task(adapter._presence_watchdog())
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert respawn.await_count == 0
    assert adapter._probe_failures == adapter._probe_max_failures


@pytest.mark.asyncio
async def test_supervisor_early_exit_still_reports_sidecar_crashed(monkeypatch) -> None:
    adapter = _make_adapter(monkeypatch)
    adapter._inbound_running = True
    proc = _FakeProc(alive=False)
    proc.stdout = io.BytesIO(b"")  # readline -> b"" = EOF
    notified = []
    monkeypatch.setattr(adapter, "_dispatch_fatal_notification", lambda: notified.append(True))

    await adapter._supervise_sidecar(proc)

    assert adapter.fatal_error_code == "SIDECAR_CRASHED"
    assert notified == [True]


@pytest.mark.asyncio
async def test_readiness_timeout_restores_runtime_record_when_process_comes_up_late(monkeypatch) -> None:
    """The 15s timeout drops the runtime record but leaves the sidecar process running; a later
    ``/probe`` 200 proves it serves and must restore the record for standalone (cron) senders."""
    import plugins.platforms.photon.adapter as module

    adapter = _make_adapter(monkeypatch)
    adapter._node_bin = "/usr/bin/node"
    adapter._running = True
    adapter._inbound_running = True
    proc = _FakeProc()

    async def _noop(_proc):
        return

    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(module, "_check_sidecar_node", lambda *a, **k: None)
    monkeypatch.setattr(module, "_delete_runtime_record", lambda: None)
    written = []
    monkeypatch.setattr(module, "_write_runtime_record", lambda port, token, pid: written.append((port, token, pid)))
    monkeypatch.setattr(adapter, "_ensure_sidecar_deps", AsyncMock())
    monkeypatch.setattr(adapter, "_reap_stale_sidecar", AsyncMock())
    monkeypatch.setattr(adapter, "_apply_spectrum_patch", AsyncMock())
    monkeypatch.setattr(adapter, "_supervise_sidecar", _noop)
    clock = iter([0.0] + [20.0] * 10)  # deadline already blown on the first poll check
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: next(clock), monotonic=time.monotonic))

    with pytest.raises(RuntimeError, match="did not become ready"):
        await adapter._start_sidecar()
    await asyncio.sleep(0)  # let the supervisor stub finish

    assert adapter._sidecar_proc is proc
    assert adapter._runtime_record_pending is True
    assert written == []

    adapter._http_client = _ok_client()  # type: ignore[assignment]
    assert await adapter._probe_once() == "alive"
    adapter._note_upstream_activity()

    assert written == [(adapter._sidecar_port, adapter._sidecar_token, proc.pid)]
    assert adapter._runtime_record_pending is False


@pytest.mark.asyncio
async def test_late_ready_restore_skips_disconnected_and_exited_process(monkeypatch) -> None:
    import plugins.platforms.photon.adapter as module

    adapter = _make_adapter(monkeypatch)
    adapter._running = True
    adapter._inbound_running = True
    proc = _FakeProc()
    adapter._sidecar_proc = proc  # type: ignore[assignment]
    adapter._runtime_record_pending = True
    written = []
    monkeypatch.setattr(module, "_write_runtime_record", lambda port, token, pid: written.append((port, pid)))

    proc.returncode = 1  # exited before it ever served anything: no record resurrection
    adapter._note_upstream_activity()
    assert written == []

    proc.returncode = None
    adapter._inbound_running = False  # disconnect owns teardown
    adapter._note_upstream_activity()
    assert written == []

    adapter._inbound_running = True
    adapter._note_upstream_activity()
    assert written == [(adapter._sidecar_port, proc.pid)]

    adapter._note_upstream_activity()  # latched off: never write twice
    assert written == [(adapter._sidecar_port, proc.pid)]
