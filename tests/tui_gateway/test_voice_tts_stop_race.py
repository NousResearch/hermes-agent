"""Regression for #169469: a ``voice.tts {stop: true}`` sent right after a read-aloud
request must cancel that request even when the stop lands before the speak worker
has run. The handler used to reply ``speaking`` and spawn the worker, which only
registered its (stop, done) pair in ``_fd_speak_pipelines`` once it ran — a stop
in that window set nothing and the reply was spoken anyway.

The spawner is replaced with a holding queue so the test controls exactly when
the worker threads run: deterministic, no sleeps. The turn-fallback spawn in
``prompt_turn`` (reply spoken when the streaming pipeline couldn't start) has
the same seam, so it gets the same treatment.
"""

import threading
from types import SimpleNamespace

import pytest

from tui_gateway import server


class _HeldSpawner:
    """``spawn_context_thread`` stand-in: queue runnables instead of starting them."""

    def __init__(self):
        self.pending = []

    def __call__(self, target, *, name, args=(), kwargs=None, daemon=True):
        pending = self.pending

        class _Thread:
            def start(self):
                pending.append((target, args, kwargs or {}))

        return _Thread()

    def drain(self):
        while self.pending:
            target, args, kwargs = self.pending.pop(0)
            target(*args, **kwargs)


class _FailingSpawner:
    """``spawn_context_thread`` stand-in whose ``start()`` raises, as on thread exhaustion."""

    def __call__(self, target, *, name, args=(), kwargs=None, daemon=True):
        class _Thread:
            def start(self):
                raise RuntimeError("can't start new thread")

        return _Thread()


@pytest.fixture
def held_voice(monkeypatch):
    from agent import memory_provider
    from hermes_cli import voice

    monkeypatch.setenv("HERMES_VOICE", "0")  # no barge listener / mic in these tests
    spawner = _HeldSpawner()
    monkeypatch.setattr(memory_provider, "spawn_context_thread", spawner)
    speak_calls = []

    def fake_speak_text(text, stop_event=None):
        speak_calls.append((text, stop_event.is_set() if stop_event is not None else None))

    monkeypatch.setattr(voice, "speak_text", fake_speak_text)
    before = set(server._fd_speak_pipelines)
    try:
        yield spawner, speak_calls
    finally:
        # A leaked registration would poison later tests in this process.
        with server._fd_listener_lock:
            server._fd_speak_pipelines.difference_update(set(server._fd_speak_pipelines) - before)


def test_stop_sent_before_the_worker_runs_still_cancels_the_read_aloud(held_voice):
    spawner, speak_calls = held_voice
    resp = server._methods["voice.tts"]("rid-1", {"text": "read this aloud"})
    assert resp["result"]["status"] == "speaking"
    assert speak_calls == [], "worker must still be held by the spawner"

    stop_resp = server._methods["voice.tts"]("rid-2", {"stop": True})
    assert stop_resp["result"]["status"] == "stopped"

    spawner.drain()
    assert speak_calls == [], "a reply stopped before its worker ran must never be spoken"
    assert not server._fd_speak_pipelines, "the cancelled pipeline must deregister"


def test_read_aloud_without_a_stop_still_speaks(held_voice):
    spawner, speak_calls = held_voice
    resp = server._methods["voice.tts"]("rid-1", {"text": "read this aloud"})
    assert resp["result"]["status"] == "speaking"

    spawner.drain()
    assert speak_calls == [("read this aloud", False)]
    assert not server._fd_speak_pipelines, "a finished pipeline must deregister"


def test_fallback_stop_sent_before_the_worker_runs_still_cancels_the_reply(held_voice, monkeypatch):
    """Sibling spawn site: the turn fallback speaks without a ``speaking`` reply, but a
    stop (read-aloud toggled off right after ``message.complete``) landing before its
    worker runs must still win."""
    spawner, speak_calls = held_voice
    monkeypatch.setenv("HERMES_VOICE_TTS", "1")
    server._after_complete_turn("sid", {}, SimpleNamespace(tts_queue=None), "read this aloud")
    assert speak_calls == [], "worker must still be held by the spawner"

    stop_resp = server._methods["voice.tts"]("rid-2", {"stop": True})
    assert stop_resp["result"]["status"] == "stopped"

    spawner.drain()
    assert speak_calls == [], "a reply stopped before its fallback worker ran must never be spoken"
    assert not server._fd_speak_pipelines, "the cancelled pipeline must deregister"


def test_spawn_failure_deregisters_the_pre_registered_pipeline(held_voice, monkeypatch):
    """If the worker thread cannot start, the pair registered before spawning must not
    leak: a leftover would keep ``_fd_tts_pending()`` true and the listener armed."""
    from agent import memory_provider

    monkeypatch.setattr(memory_provider, "spawn_context_thread", _FailingSpawner())
    resp = server._methods["voice.tts"]("rid-1", {"text": "read this aloud"})
    assert resp["error"]["code"] == 5026
    assert not server._fd_speak_pipelines, "a failed spawn must deregister its pipeline"
    assert not server._fd_tts_pending()
