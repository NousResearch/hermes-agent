"""The dashboard's startup corpse sweeps must not run on ``_serve``'s event loop (P3 #5).

``hermes_cli.web_server._serve`` awaits ``_on_server_started``, which reaps the orphans of an
unclean exit before stacking a new tree. Every one of those sweeps SIGTERMs its victims and then
*waits* on them: a fixed 1.5 s grace in the desktop-local sweep, 2 s per stdio MCP helper, and the
configurable reap grace (5 s by default since #168634) for a conflicting host owner. Run on the
loop, that freezes every open dashboard tab for the duration — the loop-heartbeat watchdog armed
by the very same startup step would log it as a stall.

These drive the real coroutine paths with a real victim that ignores SIGTERM and measure the
longest gap a concurrently scheduled ticker sees. The gap is the assertion: asserting that
``asyncio.to_thread`` is used somewhere would pass on a loop that still blocks elsewhere. Each
test also asserts the reap actually waited its full grace, so a path that quietly stopped reaping
cannot pass on a fast loop.
"""

from __future__ import annotations

import asyncio
import ast
import subprocess
import sys
import time
from pathlib import Path

import pytest
from gateway import host_rendezvous as hr
from hermes_cli import process_identity as pi
from hermes_cli import web_server

#: Ticker cadence while a reap is in flight.
TICK_S = 0.05
#: Longest acceptable tick gap: well under every grace exercised here (1.5 s / 2 s / 2 s) and far
#: above scheduler noise, so the test fails on a loop stall rather than on a busy CI box.
MAX_GAP_S = 0.5
#: A pid that cannot exist (above Linux's default pid_max), so the death of the recorded spawner
#: is provable rather than a pid-reuse gamble.
DEAD_PID = 9_000_001

#: Ignores SIGTERM, so a reaper has to wait out its whole grace before escalating. Installs the
#: handler before announcing itself, so the first SIGTERM cannot hit the default disposition.
_VICTIM = """
import signal, sys, time
signal.signal(signal.SIGTERM, lambda *_: None)
print("ready", flush=True)
time.sleep(120)
"""


@pytest.fixture
def victim():
    """A live child process that ignores SIGTERM, reaped by the test whatever happens."""
    proc = subprocess.Popen([sys.executable, "-c", _VICTIM], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        yield proc
    finally:
        proc.kill()
        proc.wait(timeout=10)
        if proc.stdout is not None:
            proc.stdout.close()


def _is_dead(pid: int) -> bool:
    """True when *pid* names no live process (a zombie counts as dead — it finished dying)."""
    import psutil

    try:
        return psutil.Process(pid).status() == getattr(psutil, "STATUS_ZOMBIE", "zombie")
    except psutil.NoSuchProcess:
        return True


async def _max_tick_gap(awaitable) -> float:
    """Await *awaitable* while a ``TICK_S`` ticker runs; return its longest observed gap."""
    gaps: list[float] = []
    stop = asyncio.Event()

    async def _tick() -> None:
        loop = asyncio.get_running_loop()
        last = loop.time()
        while not stop.is_set():
            await asyncio.sleep(TICK_S)
            now = loop.time()
            gaps.append(now - last)
            last = now

    ticker = asyncio.create_task(_tick())
    await asyncio.sleep(TICK_S * 3)  # establish the cadence before the reap starts
    try:
        await awaitable
    finally:
        stop.set()
        await ticker
    assert gaps, "the ticker never ran; nothing was measured"
    return max(gaps)


def _ledger_entry(victim, purpose: str) -> dict:
    return {
        "pid": victim.pid,
        "create_time": _create_time(victim.pid),
        "purpose": purpose,
        "install": pi.install_id(Path("/x/install")),
        "spawner_pid": DEAD_PID,
        "spawner_create": 7.0,
        "registered_at": 0.0,
        "argv": "",
    }


def _create_time(pid: int) -> float:
    import psutil

    return psutil.Process(pid).create_time()


def test_the_orphaned_owner_reap_does_not_stall_the_loop(monkeypatch, victim, tmp_path):
    """HELD_BY_OTHER by a provably-orphaned owner: SIGTERM, grace, SIGKILL — off the loop.

    This is the chain ``_serve`` -> ``_on_server_started`` -> ``_publish_host_rendezvous`` ->
    ``_reclaim_host_from_orphaned_owner`` -> ``reap_orphaned_backend_owner`` -> ``_terminate_then_kill``.
    """
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv(pi.TERMINATE_GRACE_ENV, "2")
    monkeypatch.setattr(web_server, "is_desktop_owned_backend", lambda: False)

    claims = iter([hr.HostLockOutcome.HELD_BY_OTHER, hr.HostLockOutcome.ACQUIRED])
    claimed: list[str] = []
    published: list[tuple] = []
    monkeypatch.setattr(
        hr, "claim_host_lock",
        lambda role: (claimed.append(role) or (next(claims), None)))
    monkeypatch.setattr(
        hr, "read_record",
        lambda role, **kw: hr.HostRecord(
            role=hr.ROLE_SERVE, pid=victim.pid, create_time=_create_time(victim.pid),
            host="0.0.0.0", port=9119, protocol_version=hr.HOST_PROTOCOL_VERSION,
            token_fingerprint="", profiles=("default",),
            updated_at="2026-09-24T00:00:00+00:00"))
    monkeypatch.setattr(hr, "publish_record", lambda *a, **k: published.append((a, k)))
    monkeypatch.setattr(hr, "cleanup_on_exit", lambda role: None)
    entry = _ledger_entry(victim, "serve")
    monkeypatch.setattr(pi, "ledger_entries", lambda **kw: [entry])

    started = time.monotonic()
    gap = asyncio.run(_max_tick_gap(web_server._publish_host_rendezvous("0.0.0.0", 9119)))
    elapsed = time.monotonic() - started

    # The reap really waited its 2 s grace on the victim (a no-op reap would finish in ms).
    assert elapsed >= 1.8, f"the reap did not wait out its grace ({elapsed:.2f}s)"
    assert _is_dead(victim.pid), "the victim survived the escalation"
    assert claimed == ["serve", "serve"], claimed  # conflict, then re-claim after the reap
    assert published, "the reclaimed host lock was never published"
    # ...and the loop kept ticking through it.
    assert gap < MAX_GAP_S, (
        f"the event loop stalled {gap:.2f}s during a {elapsed:.2f}s orphaned-owner reap")


def test_the_mcp_helper_sweep_does_not_stall_the_loop(monkeypatch, victim, tmp_path):
    """The sibling sweep in the same startup step: 2 s of ``wait`` per orphaned stdio helper."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(web_server, "is_desktop_owned_backend", lambda: False)
    entry = _ledger_entry(victim, "mcp-helper")
    monkeypatch.setattr(pi, "ledger_entries", lambda **kw: [entry])

    started = time.monotonic()
    gap = asyncio.run(_max_tick_gap(web_server._reap_orphaned_startup_children()))
    elapsed = time.monotonic() - started

    assert elapsed >= 1.8, f"the sweep did not wait out its per-helper grace ({elapsed:.2f}s)"
    assert _is_dead(victim.pid), "the helper survived the escalation"
    assert gap < MAX_GAP_S, (
        f"the event loop stalled {gap:.2f}s during a {elapsed:.2f}s MCP-helper reap")


def test_the_startup_step_routes_its_sweeps_through_the_off_loop_helper():
    """Pin the wiring, which no behavioural test of a sweep can see.

    The stall returns the moment a fixed ``_on_server_started`` calls a sweep synchronously again
    (the sweeps themselves would keep passing the tests above, off-loop and happy).
    """
    source = Path(web_server.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    started = next(
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_on_server_started")
    body = ast.get_source_segment(source, started) or ""

    assert isinstance(started, ast.AsyncFunctionDef), "_serve must be able to await the sweeps"
    assert "await _reap_orphaned_startup_children()" in body, body
    assert '_best_effort("orphan' not in body, "a corpse sweep is back on the loop, synchronously"
