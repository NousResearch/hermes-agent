"""``/voice off`` ends a voice call for good: no new recording, no late message (#181206)."""

import threading
from types import SimpleNamespace

import pytest

from tests.tools.test_voice_cli_integration import _make_voice_cli

READY = {"available": True, "audio_available": True, "stt_available": True, "details": "", "missing_packages": []}


class _Recorder:
    """Records nothing; knows whether its microphone is open."""

    def __init__(self, wav):
        self.wav, self.open, self.started = wav, False, threading.Event()

    def start(self, on_silence_stop=None):
        self.open = True
        self.started.set()

    def stop(self):
        self.wav.write_bytes(b"RIFF")
        return str(self.wav)

    def cancel(self):
        self.open = False

    shutdown = cancel


@pytest.fixture
def cli(monkeypatch, tmp_path):
    host = _make_voice_cli(_voice_mode=True, _voice_tts=True, _voice_continuous=True)
    host._init_voice_realtime_state()
    host._app = SimpleNamespace(invalidate=lambda: None)
    host._voice_recorder = _Recorder(tmp_path / "take.wav")
    host.recorders = [host._voice_recorder]

    def create():
        host.recorders.append(_Recorder(tmp_path / "next.wav"))
        return host.recorders[-1]

    monkeypatch.setattr("cli._cprint", lambda *_a: None)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"voice": {"beep_enabled": False}})
    monkeypatch.setattr("speech.voice.mode.check_voice_requirements", lambda **_kw: READY)
    monkeypatch.setattr("speech.voice.mode.create_audio_recorder", create)
    monkeypatch.setattr("speech.voice.mode.stop_playback", lambda: None)
    for hook in ("_sync_program_status", "_sync_program_resume", "_pet_react_turn_end", "_turn_summary_emit",
                 "_drain_interrupt_queue_to_pending_input", "_maybe_complete_loop_tick_after_turn", "_tts_lease_async"):
        monkeypatch.setattr(host, hook, lambda *_a, **_kw: None)
    monkeypatch.setattr(host, "_maybe_continue_goal_after_turn", lambda **_kw: None)
    monkeypatch.setattr(host, "_drain_process_notifications", lambda *_a: None)
    host._pending_tool_info, host._last_turn_interrupted = {}, False
    return host


def _voice_on_again(host):
    host._voice_mode = host._voice_continuous = True


@pytest.mark.parametrize("on_again", [False, True])
@pytest.mark.parametrize("off_lands", ["never", "while the reply is spoken", "while the stream opens"])
def test_voice_off_keeps_the_microphone_closed(cli, monkeypatch, off_lands, on_again):
    spawned = []

    class _Thread(threading.Thread):
        def start(self):
            spawned.append(self)
            super().start()

    def finish(name):
        threads = [thread for thread in spawned if name in thread.name]
        for thread in threads:
            thread.join(10)
        assert threads and not any(thread.is_alive() for thread in threads)

    def voice_off():
        cli._disable_voice_mode()
        finish("_bg_shutdown")  # the shutdown voice off starts finds no stream yet
        if on_again:
            _voice_on_again(cli)

    monkeypatch.setattr(threading, "Thread", _Thread)
    if off_lands == "while the stream opens":
        recorder, start = cli._voice_recorder, cli._voice_recorder.start
        monkeypatch.setattr(recorder, "start", lambda **kw: (voice_off(), start(**kw)))
    cli._voice_tts_done.clear()  # the restart waits for the reply; voice off is one of the things that end it
    cli._tui_after_turn()
    if off_lands == "while the reply is spoken":
        voice_off()
    else:
        cli._voice_tts_done.set()
    finish("_restart_recording")
    opened = off_lands == "never"
    assert any(r.open for r in cli.recorders) is cli._voice_recording is opened
    cli._voice_recording = False  # ends the level meter's loop


def _tui_take(monkeypatch, take, transcribe, submitted, wav):
    """The TUI gateway's own two ways to hear a take, through its real RPCs."""
    from hermes_cli import voice
    from tui_gateway import server

    idle = threading.Event()

    def emit(event, _sid, payload=None):
        if (payload or {}).get("text"):
            submitted.append(payload["text"])
        if (payload or {}).get("state") == "idle":
            idle.set()

    def toggle(action):
        server.handle_request({"id": "v", "method": "voice.toggle", "params": {"action": action}})

    def transcribe_then_off(*args, **kw):
        return transcribe(lambda: toggle("off"), lambda: toggle("on"))

    monkeypatch.setenv("HERMES_VOICE", "1")
    monkeypatch.setenv("HERMES_VOICE_TTS", "0")
    monkeypatch.setattr(server, "_emit", emit)
    monkeypatch.setattr(server, "_tts_lease_async", lambda *_a: None)
    if take == "tui spoken over the reply":
        def listen(_should_stop, on_trigger=None, **_kw):
            on_trigger("playback")
            return str(wav)

        monkeypatch.setattr("speech.voice.mode.full_duplex_listen", listen)
        monkeypatch.setattr("speech.voice.mode.transcribe_recording", transcribe_then_off)
        server._full_duplex_listener(server._fd_gen, {"session": None, "sid": "s", "transport": None, "turn": None})
        return
    before_upload = take == "tui, off before the upload"
    # Voice off stops the loop, which beeps too: by then there is nothing left to switch off.
    monkeypatch.setattr(voice, "_play_beep",
                        lambda frequency, **_kw: toggle("off") if before_upload and frequency == 660 else None)
    monkeypatch.setattr(voice, "_continuous_recorder", _Recorder(wav))
    monkeypatch.setattr(voice, "transcribe_recording", transcribe_then_off)
    for action in ("start",) if before_upload else ("start", "stop"):
        server.handle_request({"id": "v", "method": "voice.record", "params": {"action": action, "session_id": "s"}})
    if before_upload:
        voice._continuous_on_silence()
    assert idle.wait(10)


@pytest.mark.parametrize("on_again", [False, True])
@pytest.mark.parametrize("take", ["dictated", "dictated, off before the upload", "spoken over the reply", "tui dictated",
                                  "tui, off before the upload", "tui spoken over the reply"])
def test_a_take_being_transcribed_when_voice_goes_off_is_not_submitted(cli, monkeypatch, tmp_path, take, on_again):
    def transcribe(off, on):
        if "before the upload" in take:
            submitted.append("uploaded")
        off()
        if on_again:
            on()
        return {"success": True, "transcript": "something private"}

    submitted: list = []
    wav = tmp_path / "take.wav"
    wav.write_bytes(b"RIFF")
    if take.startswith("tui"):
        _tui_take(monkeypatch, take, transcribe, submitted, wav)
    else:
        monkeypatch.setattr("speech.voice.mode.transcribe_recording",
                            lambda *_a, **_kw: transcribe(cli._disable_voice_mode, lambda: _voice_on_again(cli)))
        if take.startswith("dictated"):
            if "before the upload" in take:
                monkeypatch.setattr(cli, "_voice_beep", lambda **_kw: cli._disable_voice_mode())
            cli._voice_recording = True
            cli._voice_stop_and_transcribe(hands_free=True)
        else:
            cli._voice_submit_barge_utterance(str(wav))
        submitted += cli._pending_input.queue
        assert not any(r.started.is_set() for r in cli.recorders)
    assert submitted == []
    assert not wav.exists()
