"""/voice on starts the Grok Voice call on a background thread; a /voice off that lands before
that thread runs cancels the call instead of leaving it connected."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

import hermes_cli.cli_voice_realtime_mixin as mixin
from hermes_cli.cli_voice_realtime_mixin import CLIVoiceRealtimeMixin


class _Session:
    started: list = []

    def __init__(self, *_args, **kwargs):
        self.alive = False
        self.callbacks = kwargs

    def start(self):
        self.alive = True
        _Session.started.append(self)

    def set_armed(self, _armed):
        pass

    def take_unsaid(self):
        return []

    def stop(self):
        self.alive = False


class _Host(CLIVoiceRealtimeMixin):
    def __init__(self):
        self._init_voice_realtime_state()
        self._voice_lock = threading.Lock()
        self._voice_recorder = None
        self._voice_recording = False
        self._voice_mode = self._voice_continuous = True
        self._app = None

    def _voice_beeps_enabled(self):
        return False


@pytest.fixture
def scheduled(monkeypatch):
    """Threads `_voice_realtime_schedule_start` spawns, held unstarted until the test runs them."""
    import speech.voice.grok_live_client as client
    import speech.voice.live_delegation as delegation
    _Session.started = []
    monkeypatch.setattr(client, "GrokVoiceSession", _Session)
    monkeypatch.setattr(client, "load_surface_config", lambda _cfg: SimpleNamespace(full_duplex=False))
    monkeypatch.setattr(delegation, "LiveDelegationController", lambda *_a, **_k: SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(mixin, "_config_section", lambda _name: {})
    threads = []

    def spawn(target, *, name, args=()):
        threads.append((target, args))
        return SimpleNamespace(start=lambda: None)
    monkeypatch.setattr(mixin, "spawn_context_thread", spawn)
    return threads


def test_voice_off_before_the_start_thread_runs_leaves_no_call(scheduled):
    host = _Host()
    host._voice_realtime_schedule_start("voice-rt-start")  # /voice on
    host._voice_realtime_stop()  # /voice off, before the start thread took the lock
    for target, args in scheduled:
        target(*args)
    assert _Session.started == []
    assert host._voice_rt_session is None


def test_voice_on_after_an_off_still_connects(scheduled):
    host = _Host()
    host._voice_realtime_schedule_start("voice-rt-start")
    host._voice_realtime_stop()
    host._voice_realtime_schedule_start("voice-rt-start")  # /voice on again
    for target, args in scheduled:
        target(*args)
    assert len(_Session.started) == 1
    assert host._voice_rt_session is _Session.started[0]


def test_an_old_calls_late_failure_never_ends_the_call_that_replaced_it(scheduled, monkeypatch):
    monkeypatch.setattr(mixin, "_ui", lambda: (lambda *_a, **_k: None, "", "", ""))
    host = _Host()
    host._voice_realtime_schedule_start("voice-rt-start")
    for target, args in scheduled:
        target(*args)
    old = host._voice_rt_session
    host._voice_realtime_stop()  # /voice off: the old session winds down on its own threads
    host._voice_realtime_schedule_start("voice-rt-start")  # /voice on: a new call
    for target, args in scheduled[1:]:
        target(*args)
    new = host._voice_rt_session
    assert new is not old and new.alive

    old.callbacks["on_state"]("dead", "connection closed repeatedly after connect")  # its delayed report
    assert host._voice_rt_session is new and new.alive
    assert not host._voice_rt_failed
