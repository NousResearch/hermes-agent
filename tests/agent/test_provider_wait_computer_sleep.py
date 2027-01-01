"""A provider request in flight while the computer sleeps (#121878).

Every provider watchdog polls, so one clock drives them all: ``awake`` seconds pass on each poll and a
planned sleep adds only wall time, which is what the first poll after a wake sees on every OS.
"""
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import chat_completion_helpers as h
from agent.chat_completion_nonstream import _NonStreamRequest
from agent.chat_completion_wait_notice import WaitNoticeState

PATIENCE = 600.0
REMOTE, LOOPBACK = "https://provider.example/v1", "http://127.0.0.1:8080/v1"


class _Computer:
    """Sleeps ``seconds`` once ``at`` awake seconds have passed, for each planned ``(at, seconds)``.
    ``(at, seconds, "busy")`` is a poll that comes late on an awake machine instead."""

    def __init__(self, *sleeps, until):
        self.wall, self.awake, self.sleeps, self.until = 1_000_000.0, 0.0, list(sleeps), until
        self.killed_at = None

    def poll(self, timeout):
        self.awake += timeout
        self.wall += timeout
        if self.sleeps and self.awake >= self.sleeps[0][0]:
            _at, seconds, *busy = self.sleeps.pop(0)
            self.wall += seconds
            self.awake += seconds if busy else 0.0

    def kill(self, *_args):
        self.killed_at = self.killed_at or self.awake

    def over(self):
        return self.killed_at is not None or self.awake >= self.until


def _agent(base_url):
    said = []
    agent = SimpleNamespace(base_url=base_url, provider="custom", said=said, _interrupt_requested=False,
                            _consecutive_stale_streams=0)
    for name in ("_touch_activity", "_emit_wait_notice", "_buffer_diagnostic_status", "_emit_diagnostic_wait"):
        setattr(agent, name, said.append)
    return agent


def _stream(computer, agent, cap=0.0, chunk_every=None):
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.api_kwargs, call.worker = agent, {"model": "m"}, object()
    call.clients = SimpleNamespace(diag=None, close_once=computer.kill)
    call.last_chunk_time, call._stream_stale_timeout = {"t": computer.wall}, PATIENCE
    call.deltas_were_sent, call._attempt_stream_response = {"yes": False}, None
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set()}
    call._stale_counted_attempts = set()

    def wait(timeout):
        computer.poll(timeout)
        if chunk_every:
            call.last_chunk_time["t"] = computer.wall

    call._call_done = SimpleNamespace(is_set=computer.over, wait=wait)
    call._poll_until_done()


class _Worker:
    """The request thread: silent for as long as the computer is watched."""

    def __init__(self, computer):
        self._computer = computer
        self.start = lambda: None
        self.is_alive = lambda: not computer.over()

    def join(self, timeout=None):
        if self._computer.killed_at is None:
            self._computer.poll(timeout)


def _nonstream(computer, agent, codex=False):
    request = _NonStreamRequest.__new__(_NonStreamRequest)
    request.agent, request.api_kwargs, request.call_start = agent, {"model": "m"}, computer.wall
    request.wd = SimpleNamespace(
        codex=codex, stale_timeout=PATIENCE, est_tokens=0, ttfb_enabled=codex, ttfb_timeout=PATIENCE,
        idle_enabled=codex, idle_timeout=PATIENCE, idle_requires_progress=False, progress_timeout=0.0)
    request.codex_token, request.codex_retired = None, False
    request.codex_watchdog_state = SimpleNamespace(
        lock=threading.Lock(), last_event_ts=None, last_progress_ts=None, retry_started_ts=None,
        killed=False) if codex else None
    request.wait_notice_started_ts, request.wait_notice = None, WaitNoticeState()
    request.result, request.clients = {"error": None, "response": None}, SimpleNamespace(close_once=computer.kill)
    request.run()


def _codex(computer, agent):
    _nonstream(computer, agent, codex=True)


def _bedrock(computer, agent):
    stream = h._BedrockStream(agent, {"modelId": "m"}, on_first_delta=None)
    stream.stale_timeout = PATIENCE
    stream._poll()


@pytest.fixture
def watch(monkeypatch):
    def run(route, *sleeps, until, base_url=REMOTE, **kw):
        computer, agent = _Computer(*sleeps, until=until), _agent(base_url)
        monkeypatch.setattr(time, "time", lambda: computer.wall)
        monkeypatch.setattr("agent.sleep_clock.awake_seconds", lambda: computer.awake)
        threads = SimpleNamespace(**{**vars(threading), "Thread": lambda **_kw: _Worker(computer)})
        monkeypatch.setattr(h, "threading", threads)
        monkeypatch.setattr(h, "_derive_stream_stale_timeout", lambda *_a: PATIENCE)
        monkeypatch.setattr("agent.bedrock_adapter.invalidate_runtime_client", computer.kill)
        try:
            route(computer, agent, **kw)
        except TimeoutError as error:
            agent.said.append(str(error))
        return computer, agent
    return run


ROUTES = pytest.mark.parametrize("route", [_stream, _nonstream, _codex, _bedrock])


@ROUTES
def test_a_long_sleep_reconnects_a_dead_remote_connection_soon_without_blaming_the_provider(watch, route):
    """6.4 hours asleep: not killed at the wake, reconnected after the grace instead of the whole
    remaining patience, no strike for the breaker, and nobody is told of an hours-long stall."""
    computer, agent = watch(route, (100.0, 23_000.0), until=PATIENCE)
    assert computer.killed_at == pytest.approx(160.0, abs=2.0)
    assert agent._consecutive_stale_streams == 0
    said = "\n".join(text for text in agent.said if not text.startswith("resumed after the computer slept"))
    assert "after the computer slept" in said
    assert not re.search(r"\d{4,}", said), said


@ROUTES
def test_a_late_poll_on_a_busy_machine_is_not_a_sleep(watch, route):
    """The watcher thread was starved for a while, but the provider was silent all along: main's rules."""
    idle, idle_agent = watch(route, until=700.0)
    computer, agent = watch(route, (100.0, 30.0, "busy"), until=700.0)
    assert computer.killed_at == pytest.approx(idle.killed_at, abs=2.0)
    assert agent._consecutive_stale_streams == idle_agent._consecutive_stale_streams
    assert "the computer slept" not in "\n".join(agent.said)


@ROUTES
def test_dark_wake_cycles_never_kill_or_strike(watch, route):
    """macOS on battery: two seconds awake, 16 minutes asleep, all night."""
    computer, agent = watch(route, *((10.0 + 2 * i, 960.0) for i in range(40)), until=90.0)
    assert computer.sleeps == [] and computer.killed_at is None
    assert agent._consecutive_stale_streams == 0


@ROUTES
def test_a_short_nap_neither_shortens_the_patience_nor_excuses_a_real_stall(watch, route):
    """A model thinking quietly across an 8-second nap keeps its whole patience; past it, it is a stall."""
    computer, _ = watch(route, (30.0, 8.0), until=PATIENCE + 60)
    assert PATIENCE - 9.0 <= computer.killed_at <= PATIENCE + 1.0


def test_a_loopback_server_slept_too_and_gets_its_whole_patience(watch):
    computer, agent = watch(_stream, (100.0, 23_000.0), until=PATIENCE + 60, base_url=LOOPBACK)
    assert computer.killed_at == pytest.approx(PATIENCE, abs=2.0)
    assert agent._consecutive_stale_streams == 1


def test_stream_max_lifetime_does_not_count_the_sleep(watch, monkeypatch):
    monkeypatch.setattr("agent.chat_completion_stream_monitor.resolve_stream_max_lifetime", lambda _stale: 900.0)
    computer, _ = watch(_stream, (100.0, 23_000.0), until=1000.0, chunk_every=True)
    assert computer.killed_at == pytest.approx(900.0, abs=2.0)
