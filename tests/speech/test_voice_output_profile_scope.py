"""voice.output_device on audio worker threads follows the SESSION's profile, not the launch one.

One gateway process serves every profile: the session's profile is a ContextVar HERMES_HOME
override, so a playback thread started without the spawner's context reads the launch
profile's config.yaml and plays on that profile's speaker.
"""

import json
import threading
import time
import types

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@pytest.fixture
def session_profile(tmp_path, monkeypatch):
    """Launch profile A (env) with the session bound to profile B (override)."""
    homes = {}
    for name in ("A", "B"):
        home = tmp_path / name
        home.mkdir()
        (home / "config.yaml").write_text(f"voice:\n  output_device: {name}-speaker\n  thinking_sound: true\n")
        homes[name] = home
    monkeypatch.setenv("HERMES_HOME", str(homes["A"]))
    token = set_hermes_home_override(homes["B"])
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def test_thinking_sound_blips_on_the_session_profiles_speaker(session_profile, monkeypatch):
    import speech.voice.mode as vm

    devices = []
    fake_sd = types.SimpleNamespace(play=lambda *a, device=None, **k: devices.append(device), stop=lambda: None)
    monkeypatch.setattr(vm, "_sounddevice_output_allowed", lambda: True)
    monkeypatch.setattr(vm, "_import_audio", lambda: (fake_sd, None))
    monkeypatch.setattr(vm, "_synth_thinking_blip", lambda np, freq: [0] * 160)
    vm.stop_thinking_sound()
    try:
        assert vm.start_thinking_sound() is True
        deadline = time.monotonic() + 5
        while not devices and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        vm.stop_thinking_sound()
    assert devices and set(devices) == {"B-speaker"}


def test_sync_sentence_replies_play_on_the_session_profiles_speaker(session_profile, monkeypatch):
    import speech.voice.mode as vm
    from speech.synthesis.speaker import _FailureNotice, _SyncSentencePipeline
    from tools import tts_tool

    def _synth(text, output_path):
        with open(output_path, "wb") as fh:
            fh.write(b"ID3audio")
        return json.dumps({"success": True, "file_path": output_path})

    devices = []
    monkeypatch.setattr(tts_tool, "text_to_speech_tool", _synth)
    monkeypatch.setattr(vm, "play_audio_file", lambda path: devices.append(vm._output_device()) or True)

    pipeline = _SyncSentencePipeline(threading.Event(), _FailureNotice(None))
    pipeline.speak("Hello there.")
    pipeline.close()
    assert devices == ["B-speaker"]


@pytest.mark.platforms("posix")
def test_sync_sentence_replies_are_heard_for_an_agent_limited_to_a_project_folder(tmp_path, monkeypatch):
    """The real TTS tool refuses a path outside the agent's own HERMES_WRITE_SAFE_ROOT, so the
    per-sentence temp file must be created inside it."""
    import speech.voice.mode as vm
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import set_multiplex_active
    from speech.synthesis.speaker import _FailureNotice, _SyncSentencePipeline

    root, project = tmp_path / "hermes", tmp_path / "project"
    home = root / "profiles" / "limited"
    for folder in (home, project):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_WRITE_SAFE_ROOT", raising=False)
    (tmp_path / "spoken.mp3").write_bytes(b"ID3audio")
    (home / ".env").write_text(f"HERMES_WRITE_SAFE_ROOT='{project}'\n", encoding="utf-8")
    (home / "config.yaml").write_text(json.dumps({"tts": {"provider": "copy", "providers": {"copy": {
        "type": "command", "command": f"cp '{tmp_path / 'spoken.mp3'}' {{output_path}}"}}}}), encoding="utf-8")
    played, errors = [], []

    def _play(path):
        with open(path, "rb") as fh:
            played.append(fh.read())
        return True

    monkeypatch.setattr(vm, "play_audio_file", _play)
    set_multiplex_active(True)
    try:
        with bind_state(scope_for_profile(home), hydrate_secrets=False):
            pipeline = _SyncSentencePipeline(threading.Event(), _FailureNotice(errors.append))
            pipeline.speak("Hello there.")
            pipeline.close()
    finally:
        set_multiplex_active(False)
    assert (played, errors) == ([b"ID3audio"], [])
    assert [p for p in project.rglob("*") if p.is_file()] == []


@pytest.mark.platforms("linux")
def test_streamed_replies_open_the_session_profiles_speaker(session_profile, monkeypatch):
    pytest.importorskip("numpy", reason="the PortAudio playback path frames PCM with numpy")
    from speech.synthesis.speaker import _FailureNotice, _StreamerPlayback
    from tools import tts_tool

    devices = []

    class _Stream:
        def __init__(self, *a, device=None, **k):
            devices.append(device)

        def start(self): pass
        def write(self, data): pass
        def stop(self): pass
        def close(self): pass

    monkeypatch.setattr(tts_tool, "_import_sounddevice", lambda: types.SimpleNamespace(OutputStream=_Stream))
    streamer = types.SimpleNamespace(sample_rate=24000, channels=1, stream=lambda text: iter([b"\0\0" * 240]))

    playback = _StreamerPlayback(streamer, threading.Event(), _FailureNotice(None))
    playback.speak("Hello there.")
    playback.finish()
    assert devices == ["B-speaker"]
