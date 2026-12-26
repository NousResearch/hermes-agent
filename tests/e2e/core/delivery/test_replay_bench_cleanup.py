"""ReplayBench owns a fake provider and a gateway child: every acquired one is released, whatever fails (Astra R6 #2).

Each case enters a real ReplayBench (real fake-provider listener, real gateway child in its own process group, the
test runner staying alive) and makes one acquisition or shutdown step fail at its real boundary: the provider's
serve thread, the GatewayProcess construction, the config rewrite, the child's readiness wait, the RPC connect, and
the gateway's stop raising before or after it ended the child. Afterwards nothing this bench acquired may remain
(no live process in the child's group, no listener on the provider's port) while a foreign provider and a foreign
child, started first, are untouched; the failure itself still surfaces; a root holding a previous run is refused
before anything is acquired and its files are left as they were. Observations print as ``BENCH32 {...}``.

Linux only: the leak witness reads process groups from /proc and the cleanup under test signals them (os.killpg).
Readiness failures are deterministic: the test holds the readiness wait at the point after the real spawn, confirms
the child's group is alive, and only then fails the wait, whatever the runner's speed.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests.e2e.core.delivery import _fake_platform, _progress_timeline
from tests.e2e.core.delivery._progress_timeline import ReplayBench
from tests.fakes import fake_llm_provider
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")


def _group_members(pgid: int) -> list[int]:
    """Live (non-zombie) processes in process group ``pgid``, read from /proc."""
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()
        if fields[0] != "Z" and int(fields[2]) == pgid:
            out.append(int(entry.name))
    return out


def _listening(port: int | None) -> bool:
    """A raw connect (not socket.create_connection, which a case may replace to fail the gateway's RPC connect)."""
    if port is None:
        return False
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(1)
    try:
        probe.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def _port(bench: ReplayBench) -> int | None:
    server = bench.llm._server
    return server.server_address[1] if server is not None else None


@pytest.fixture
def foreign():
    """A provider and a child that belong to someone else: cleanup must never touch them."""
    llm = FakeLLMServer()
    llm.start()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    yield {"llm": llm, "port": llm.port, "child": child}
    child.kill()
    child.wait(timeout=30)
    llm.stop()


@pytest.fixture
def reap():
    """Whatever a case leaves behind is observed first, then ended here, so one case never leaks into the next."""
    benches: list[ReplayBench] = []
    yield benches.append
    for bench in benches:
        gw = bench.gw
        for pid in (gw.pids if gw is not None else []):
            if _group_members(pid):
                os.killpg(pid, signal.SIGKILL)
        if gw is not None and gw.proc is not None:
            gw.proc.wait(timeout=30)
        server, thread = bench.llm._server, bench.llm._thread
        if server is not None and thread is not None and thread.is_alive():
            server.shutdown()  # a leaked serve thread would otherwise keep polling a reused descriptor
        if server is not None:
            server.server_close()


def _observe(case: str, bench: ReplayBench, port: int | None, foreign: dict, error: BaseException | None) -> dict:
    gw = bench.gw
    pids = list(gw.pids) if gw is not None else []
    obs = {
        "case": case,
        # whole message: a cut would make the asserted text depend on how long the runner's tmp path is
        "error": None if error is None else f"{type(error).__name__}: {error}",
        "child_pgids": pids,
        "child_group_alive": [p for p in pids if _group_members(p)],
        "provider_port": port,
        "provider_listening": _listening(port),
        "foreign_provider_listening": _listening(foreign["port"]),
        "foreign_child_alive": foreign["child"].poll() is None,
    }
    print("BENCH32 " + json.dumps(obs), flush=True)
    return obs


def _enter_failing(tmp_path: Path, case: str, foreign: dict, reap) -> dict:
    bench = ReplayBench(tmp_path / case)
    reap(bench)
    error = None
    port = None
    try:
        bench.__enter__()
    except BaseException as e:  # the failure under test, observed below
        error = e
    port = _port(bench)
    obs = _observe(case, bench, port, foreign, error)
    if error is None:
        bench.__exit__(None, None, None)
    return obs


def _assert_released(obs: dict, *, raised: str) -> None:
    assert obs["error"] is not None and raised in obs["error"], obs
    assert obs["child_group_alive"] == [], obs
    assert obs["provider_listening"] is False, obs
    assert obs["foreign_provider_listening"] and obs["foreign_child_alive"], obs


def _hold_readiness(monkeypatch) -> dict:
    """The test owns the moment readiness fails. Every other wait runs the real helper; the child's readiness wait is
    held after the real spawn until the child's own process group is seen alive (the live resource the cleanup must
    end), recorded in ``held``, and only then fails as a readiness timeout would. No runner can win this race."""
    real = _fake_platform.wait_until
    held: dict = {"reached": threading.Event(), "group": [], "pid": None}

    def held_wait(predicate, what, *args, proc=None, **kwargs):
        if what != "gateway child ready":
            return real(predicate, what, *args, proc=proc, **kwargs)
        assert proc is not None, "the readiness wait is reached only after the child is spawned"
        held["pid"] = proc.pid
        held["group"] = wait_until(lambda: _group_members(proc.pid), timeout=30, what="the spawned gateway child's group")
        held["reached"].set()
        raise AssertionError("probe: readiness held by the test, then timed out waiting for gateway child ready")

    monkeypatch.setattr(_fake_platform, "wait_until", held_wait)
    return held


def test_a_readiness_timeout_with_the_child_alive_releases_child_and_provider(tmp_path, monkeypatch, foreign, reap):
    held = _hold_readiness(monkeypatch)
    obs = _enter_failing(tmp_path, "ready-timeout", foreign, reap)
    assert held["reached"].is_set() and held["pid"] in held["group"], held
    assert obs["child_pgids"] == [held["pid"]], (obs, held)
    _assert_released(obs, raised="gateway child ready")


def test_a_gateway_process_whose_start_fails_ends_its_own_child_without_a_bench(tmp_path, monkeypatch, foreign):
    """GatewayProcess is also used directly (test_messaging_exactly_once): its own start unwinds its child."""
    held = _hold_readiness(monkeypatch)
    llm = FakeLLMServer()
    llm.start()
    gw = _fake_platform.GatewayProcess(tmp_path / "direct", platforms=_progress_timeline.PLATFORMS, llm_base_url=llm.base_url)
    try:
        with pytest.raises(AssertionError, match="gateway child ready"):
            gw.start()
        pgid = gw.pids[-1]
        alive = _group_members(pgid)
        print("BENCH32 " + json.dumps({"case": "direct-start", "child_pgids": [pgid], "held_group": held["group"],
                                       "child_group_alive": alive, "proc_released": gw.proc is None}), flush=True)
        assert held["reached"].is_set() and pgid == held["pid"] in held["group"], held
        assert alive == [] and gw.proc is None and gw.sock is None
        assert foreign["child"].poll() is None and _listening(foreign["port"])
    finally:
        for pid in gw.pids:
            if _group_members(pid):
                os.killpg(pid, signal.SIGKILL)
        if gw.proc is not None and gw.proc.returncode is None:
            gw.proc.wait(timeout=30)
        llm.stop()


def test_an_rpc_connect_failure_after_readiness_releases_child_and_provider(tmp_path, monkeypatch, foreign, reap):
    def refuse(*_a, **_kw):
        raise ConnectionRefusedError("probe: the gateway's RPC port refused the connection")

    monkeypatch.setattr(_fake_platform.socket, "create_connection", refuse)
    obs = _enter_failing(tmp_path, "rpc-connect", foreign, reap)
    assert obs["child_pgids"]
    _assert_released(obs, raised="refused the connection")


def test_a_gateway_construction_failure_releases_the_provider(tmp_path, monkeypatch, foreign, reap):
    def broken(*_a, **_kw):
        raise OSError("probe: the gateway home could not be written")

    monkeypatch.setattr(_progress_timeline, "GatewayProcess", broken)
    _assert_released(_enter_failing(tmp_path, "construct", foreign, reap), raised="could not be written")


def test_a_config_rewrite_failure_releases_the_provider(tmp_path, monkeypatch, foreign, reap):
    real = _progress_timeline.GatewayProcess

    class LosesConfig(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            (self.hermes_home / "config.yaml").unlink()  # the bench's own config read then fails for real

    monkeypatch.setattr(_progress_timeline, "GatewayProcess", LosesConfig)
    _assert_released(_enter_failing(tmp_path, "config", foreign, reap), raised="config.yaml")


def test_a_provider_whose_serve_thread_cannot_start_closes_its_bound_socket(tmp_path, monkeypatch, foreign, reap):
    bound = {}

    real_start = threading.Thread.start

    class NoThread(threading.Thread):
        # threading.Thread is process-wide: fail only the fake provider's serve_forever thread, so the foreign
        # provider's request threads (a liveness probe connecting to it) still start
        def start(self):
            target = getattr(self, "_target", None)
            if getattr(target, "__name__", "") != "serve_forever" or getattr(target, "__self__", None) is foreign["llm"]._server:
                return real_start(self)
            bound.setdefault("port", target.__self__.server_address[1])
            raise RuntimeError("probe: can't start new thread")

    monkeypatch.setattr(fake_llm_provider.threading, "Thread", NoThread)
    obs = _enter_failing(tmp_path, "provider-thread", foreign, reap)
    obs["provider_listening"] = _listening(bound.get("port"))
    print("BENCH32 " + json.dumps({**obs, "case": "provider-thread (bound port)", "provider_port": bound.get("port")}), flush=True)
    _assert_released(obs, raised="can't start new thread")


@pytest.mark.parametrize("when", ["after", "before"])
def test_a_gateway_stop_that_raises_still_ends_the_child_and_closes_the_provider(tmp_path, monkeypatch, foreign, reap, when):
    bench = ReplayBench(tmp_path / f"stop-{when}")
    reap(bench)
    bench.__enter__()
    port = _port(bench)
    assert _listening(port) and bench.gw is not None and _group_members(bench.gw.pids[-1])
    real = _fake_platform.GatewayProcess.stop

    def failing_stop(self):
        if when == "after":
            real(self)
        raise RuntimeError(f"probe: gateway stop raised {when} ending the child")

    monkeypatch.setattr(_fake_platform.GatewayProcess, "stop", failing_stop)
    error = None
    try:
        bench.__exit__(None, None, None)
    except BaseException as e:
        error = e
    _assert_released(_observe(f"stop-raises-{when}", bench, port, foreign, error), raised="gateway stop raised")


def test_a_root_holding_a_previous_run_is_refused_before_anything_is_acquired(tmp_path, foreign, reap):
    root = tmp_path / "prior"
    (root / "spool").mkdir(parents=True)
    (root / "spool" / "platform.jsonl").write_text('{"kind": "post"}\n')
    before = sorted((str(p.relative_to(root)), p.read_bytes()) for p in root.rglob("*") if p.is_file())
    bench = ReplayBench(root)
    reap(bench)
    with pytest.raises(RuntimeError, match="already holds a previous run"):
        bench.__enter__()
    assert bench.llm._server is None and bench.gw is None, "nothing may be acquired for a refused root"
    assert sorted((str(p.relative_to(root)), p.read_bytes()) for p in root.rglob("*") if p.is_file()) == before
    assert _listening(foreign["port"]) and foreign["child"].poll() is None


def test_a_normal_bench_releases_everything_on_exit_and_leaves_foreign_resources(tmp_path, foreign, reap):
    bench = ReplayBench(tmp_path / "normal")
    reap(bench)
    with bench:
        port = _port(bench)
        assert bench.gw is not None
        pgid = bench.gw.pids[-1]
        assert _listening(port) and _group_members(pgid)
    wait_until(lambda: not _group_members(pgid), timeout=10, what="the gateway child's group to end after a clean exit")
    obs = _observe("normal", bench, port, foreign, None)
    assert obs["child_group_alive"] == [] and obs["provider_listening"] is False, obs
    assert obs["foreign_provider_listening"] and obs["foreign_child_alive"], obs
