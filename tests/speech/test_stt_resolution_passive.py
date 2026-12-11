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


@pytest.mark.parametrize("stt_config,selection", [
    ({}, None),
    ({"provider": "local"}, "local"),
])
def test_transcribe_audio_triggers_lazy_install_and_refreshes_flag(tmp_path, monkeypatch, stt_config, selection):
    import importlib
    import struct
    import sys
    import wave
    import pm

    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<1600h", *([0] * 1600)))

    for name in list(sys.modules):
        if name == "faster_whisper" or name.startswith("faster_whisper."):
            monkeypatch.delitem(sys.modules, name)

    for env_var in ("GROQ_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY",
                    "XAI_API_KEY", "ELEVENLABS_API_KEY", "DEEPINFRA_API_KEY", "HERMES_LOCAL_STT_COMMAND"):
        monkeypatch.delenv(env_var, raising=False)

    monkeypatch.setattr(transcription_tools, "_HAS_FASTER_WHISPER", False)
    monkeypatch.setattr(transcription_tools, "_HAS_OPENAI", False)
    monkeypatch.setattr(transcription_tools, "_has_local_command", lambda: False)
    monkeypatch.setattr(transcription_tools, "_local_model", None)
    monkeypatch.setattr(transcription_tools, "_local_model_name", None)
    monkeypatch.setattr(transcription_tools, "_load_stt_config", lambda: dict(stt_config))
    monkeypatch.setattr("tools.tool_backend_helpers.read_selection", lambda _k: selection)
    monkeypatch.setattr(importlib.import_module("pm.install"), "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(importlib.import_module("pm.extras"), "extra_supported", lambda extra, **_kw: extra == "stt-whisper")

    pkg_root = tmp_path / "lazy_stt_site"
    ensured: list[str] = []

    def fake_ensure(extra: str):
        ensured.append(extra)
        pkg = pkg_root / "faster_whisper"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text(
            "class _Seg:\n"
            "    text = 'hello from lazy whisper'\n"
            "    no_speech_prob = 0.0\n"
            "    avg_logprob = -0.1\n"
            "class _Info:\n"
            "    language = 'en'\n"
            "    duration = 0.1\n"
            "class WhisperModel:\n"
            "    supported_languages = ['en']\n"
            "    def __init__(self, *a, **kw): pass\n"
            "    def transcribe(self, *a, **kw): return iter([_Seg()]), _Info()\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(pkg_root))
        importlib.invalidate_caches()

    monkeypatch.setattr(pm, "ensure_import", fake_ensure)

    result = transcription_tools.transcribe_audio(str(wav))
    assert ensured == ["stt-whisper"]
    assert result["success"] is True, result
    assert result["transcript"] == "hello from lazy whisper"
    assert transcription_tools._HAS_FASTER_WHISPER is True
    assert transcription_tools._get_provider(stt_config) == "local"


def test_transcribe_audio_respects_lazy_install_gate_and_explicit_cloud_provider(tmp_path, monkeypatch, no_faster_whisper):
    import importlib
    import struct
    import wave

    tools, attempts = no_faster_whisper
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<1600h", *([0] * 1600)))

    for env_var in ("GROQ_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY",
                    "XAI_API_KEY", "ELEVENLABS_API_KEY", "DEEPINFRA_API_KEY", "HERMES_LOCAL_STT_COMMAND"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(tools, "_HAS_OPENAI", False)

    pm_install = importlib.import_module("pm.install")
    monkeypatch.setattr(importlib.import_module("pm.extras"), "extra_supported", lambda *_a, **_kw: True)

    monkeypatch.setattr(pm_install, "lazy_installs_allowed", lambda: False)
    monkeypatch.setattr(tools, "_load_stt_config", dict)
    res_disabled = tools.transcribe_audio(str(wav))
    assert res_disabled["success"] is False
    assert attempts == []

    monkeypatch.setattr(pm_install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(tools, "_load_stt_config", lambda: {"provider": "openai"})
    res_cloud = tools.transcribe_audio(str(wav))
    assert res_cloud["success"] is False
    assert attempts == []


def test_warm_stt_provider_triggers_lazy_install_only_when_allowed(monkeypatch, no_faster_whisper):
    import importlib
    from speech.transcription.lease import warm_stt_provider

    tools, attempts = no_faster_whisper
    for env_var in ("GROQ_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY",
                    "XAI_API_KEY", "ELEVENLABS_API_KEY", "DEEPINFRA_API_KEY", "HERMES_LOCAL_STT_COMMAND"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(tools, "_HAS_OPENAI", False)
    pm_install = importlib.import_module("pm.install")
    monkeypatch.setattr(importlib.import_module("pm.extras"), "extra_supported", lambda *_a, **_kw: True)

    monkeypatch.setattr(pm_install, "lazy_installs_allowed", lambda: False)
    res_off = warm_stt_provider(stt_config={})
    assert res_off["action"] == "noop"
    assert attempts == []

    monkeypatch.setattr(pm_install, "lazy_installs_allowed", lambda: True)
    res_on = warm_stt_provider(stt_config={})
    assert attempts == [1]
    assert res_on["action"] == "error"
    assert "faster-whisper not installed" in res_on["error"]
