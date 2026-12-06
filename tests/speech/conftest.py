"""Shared fixtures for tests/speech/."""

from unittest.mock import patch

import pytest


class FakeKeepWarmTimer:
    """Inert TTS keep-warm ``threading.Timer``: records its interval; ``fire()`` runs the unload."""

    def __init__(self, interval, function, args=None, kwargs=None):
        self.interval, self.function, self.args = interval, function, tuple(args or ())
        self.started = self.cancelled = self.daemon = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    @property
    def pending(self):
        return self.started and not self.cancelled

    def fire(self):
        self.function(*self.args)


@pytest.fixture
def tts_keep_warm_timers(monkeypatch):
    """Every keep-warm timer the TTS lease lifecycle creates, as ``FakeKeepWarmTimer``s."""
    from speech.synthesis import lifecycle as tts_tool_lifecycle
    created: list = []

    def make(*args, **kwargs):
        created.append(timer := FakeKeepWarmTimer(*args, **kwargs))
        return timer
    monkeypatch.setattr(tts_tool_lifecycle, "_make_keep_warm_timer", make)
    return created


@pytest.fixture
def tts_lifecycle_reset():
    """Empty TTS leases, owners and resident local models around a test; opt in per module."""
    from speech.synthesis import lifecycle as tts_tool_lifecycle, local as tts_tool_local

    def reset():
        tts_tool_lifecycle._reset_tts_leases_for_tests()
        for cache in tts_tool_local._LOCAL_TTS_MODEL_CACHES.values():
            cache.clear()
    reset()
    yield
    reset()


@pytest.fixture
def disable_lazy_stt_install():
    """Disarm the runtime lazy-install probe so static ``_HAS_FASTER_WHISPER``
    patches accurately simulate 'faster-whisper not installed'.

    Without this, ``_try_lazy_install_stt()`` calls
    ``importlib.util.find_spec("faster_whisper")``, which returns truthy
    whenever the package is installed in the dev / CI environment —
    defeating the test's ``_HAS_FASTER_WHISPER=False`` patch.

    Opt in at module scope with
    ``pytestmark = pytest.mark.usefixtures("disable_lazy_stt_install")``.
    """
    with patch("speech.transcription.transcriber._try_lazy_install_stt", return_value=False):
        yield


@pytest.fixture
def portaudio_init_fails(monkeypatch, tmp_path):
    """Make ``import sounddevice`` fail the way it does on a headless box with no audio server.

    sounddevice calls ``Pa_Initialize()`` at import time and raises its own ``PortAudioError``
    (a plain ``Exception`` subclass, not an ``OSError``) when no host API can start, e.g.
    ``PulseAudio_Initialize: Can't connect to server``. numpy is stubbed so the probe reaches
    the sounddevice import even when the test venv has no numpy.
    """
    import sys
    import types

    (tmp_path / "sounddevice.py").write_text(
        "class PortAudioError(Exception):\n"
        "    pass\n"
        "raise PortAudioError(\"Error initializing PortAudio: Unanticipated host error \"\n"
        "                     \"[PaErrorCode -9999]: 'PulseAudio_Initialize: Can't connect to server'\")\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setitem(sys.modules, "numpy", sys.modules.get("numpy") or types.ModuleType("numpy"))
