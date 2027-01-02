"""``voice.record``'s continuous capture transcribes in the profile that started it (#143671)."""

import threading

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override


def test_push_to_talk_transcribes_in_the_profile_that_started_it(tmp_path, monkeypatch):
    """The recorder fires its silence callback on an audio thread with no contextvars: the turn
    (and its STT resolution) must still run in the scope ``start_continuous`` was called from."""
    from hermes_cli import voice
    worker = tmp_path / "profiles" / "b"
    worker.mkdir(parents=True)
    monkeypatch.setattr(voice, "_continuous_active", False)
    monkeypatch.setattr(voice, "_continuous_recorder", None)
    monkeypatch.setattr(voice, "_continuous_callbacks", voice._NO_CALLBACKS)
    monkeypatch.setattr(voice, "_play_beep", lambda *_a, **_k: None)

    class Recorder:
        _silence_threshold, _silence_duration, is_recording = 200, 3.0, False
        on_silence = None

        def start(self, on_silence_stop=None):
            self.on_silence = on_silence_stop

        def stop(self):
            return "/nonexistent.wav"

        def cancel(self):
            pass
    rec = Recorder()
    monkeypatch.setattr(voice, "create_audio_recorder", lambda: rec)
    homes = []
    monkeypatch.setattr(voice, "_turn_transcript", lambda *_a, **_k: (homes.append(get_hermes_home()), ("", False, ""))[1])

    token = set_hermes_home_override(str(worker))
    try:
        voice.start_continuous(on_transcript=lambda _t: None, auto_restart=False)
    finally:
        reset_hermes_home_override(token)
    try:
        audio_thread = threading.Thread(target=rec.on_silence)
        audio_thread.start()
        audio_thread.join(10)
    finally:
        voice.stop_continuous()

    assert homes == [worker]
