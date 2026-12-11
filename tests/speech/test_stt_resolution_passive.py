"""STT provider RESOLUTION never installs; transcription still does.

Regression: ``_detect_local_backend`` lazy-installed faster-whisper, and it sits in the provider
resolution chain every status surface uses — ``wake.status`` (fired on every desktop
gateway-open), ``/voice status`` and ``GET /api/audio/voice-config``. Each of those could start a
full dependency rebuild, holding the per-install lock long enough to keep a sibling profile's
backend off its port.
"""

import pytest

from speech.transcription import transcriber as transcription_tools


@pytest.fixture
def no_faster_whisper(monkeypatch):
    """A machine without faster-whisper or a whisper CLI, recording install attempts."""
    attempts: list[int] = []
    monkeypatch.setattr(transcription_tools, "_HAS_FASTER_WHISPER", False)
    monkeypatch.setattr(transcription_tools, "_has_local_command", lambda: False)
    monkeypatch.setattr(transcription_tools, "_try_lazy_install_stt",
                        lambda: attempts.append(1) or False)
    return transcription_tools, attempts


def test_resolution_reports_unavailable_without_installing(no_faster_whisper):
    tools, attempts = no_faster_whisper
    assert tools._detect_local_backend() is None
    assert tools._resolve_explicit_local() == "none"
    assert attempts == []


def test_transcription_is_what_installs(no_faster_whisper):
    tools, attempts = no_faster_whisper
    result = tools._transcribe_local("/tmp/absent.wav", "base")
    assert attempts == [1], "the action path lost its on-demand install"
    assert result["success"] is False
    assert "faster-whisper not installed" in result["error"]


@pytest.fixture
def clip(tmp_path):
    """Half a second of silence: a valid WAV the dispatcher accepts."""
    import wave

    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 8000)
    return str(path)


def _explicit(monkeypatch, tools, provider):
    monkeypatch.setattr(tools, "_load_stt_config", lambda: {"enabled": True, "provider": provider})
    monkeypatch.setattr(tools, "read_selection", lambda _section: provider)


def test_chosen_local_whisper_installs_on_first_transcription(no_faster_whisper, monkeypatch, clip):
    """#159425: resolution answers "none" for an uninstalled engine, which made the install
    `_transcribe_local` performs on first use unreachable from every transcription."""
    tools, attempts = no_faster_whisper
    _explicit(monkeypatch, tools, "local")
    monkeypatch.setattr("pm.install.lazy_installs_allowed", lambda: True)  # the user allows on-demand installs
    monkeypatch.setattr("pm.extras.extra_supported", lambda _extra: True)

    result = tools.transcribe_audio(clip)

    assert attempts == [1], "choosing Local Whisper never reached its on-demand install"
    assert result["success"] is False
    assert "faster-whisper not installed" in result["error"]
    assert "No STT provider available" not in result["error"]


def test_chosen_cloud_provider_without_a_key_names_that_key(no_faster_whisper, monkeypatch, clip):
    """An explicit pick that cannot run says why (its own key), not the all-provider shopping list."""
    tools, _attempts = no_faster_whisper
    _explicit(monkeypatch, tools, "groq")
    monkeypatch.setattr(tools, "_resolve_provider_key", lambda _env, _provider: "")

    result = tools.transcribe_audio(clip)

    assert result["success"] is False
    assert "GROQ_API_KEY" in result["error"]
    assert "No STT provider available" not in result["error"]

