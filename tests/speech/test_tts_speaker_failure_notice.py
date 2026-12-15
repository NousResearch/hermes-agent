"""A reply whose speech fails tells the caller why, once, instead of going silent.

``stream_tts_to_speaker`` is what classic CLI voice mode speaks replies through. A rejected
provider key fails every sentence; the user must see the provider's reason one time (the text
reply stands), on both the per-sentence path and the chunked-streamer path.
"""

import json
import queue
import threading


def _speak(text: str) -> list[str]:
    from speech.synthesis.speaker import stream_tts_to_speaker

    errors: list[str] = []
    text_queue: queue.Queue = queue.Queue()
    text_queue.put(text)
    text_queue.put(None)
    done = threading.Event()
    stream_tts_to_speaker(text_queue, threading.Event(), done, error_callback=errors.append)
    assert done.is_set()
    return errors


def test_per_sentence_provider_error_is_reported_once(monkeypatch):
    calls: list[str] = []

    def _rejecting_tool(text, output_path=None, **_kw):
        calls.append(text)
        return json.dumps({"success": False, "error": "ElevenLabs TTS error (HTTP 401): Invalid API key"})

    monkeypatch.setattr("tools.tts_tool._load_tts_config", lambda: {"provider": "edge"})
    monkeypatch.setattr("speech.synthesis.streaming.resolve_streaming_provider", lambda cfg, preferred=None: None)
    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", _rejecting_tool)

    errors = _speak("The first sentence is here. The second sentence follows it.")

    assert len(calls) == 2  # every sentence was attempted
    assert errors == ["ElevenLabs TTS error (HTTP 401): Invalid API key"]


def test_streamer_error_is_reported_once(monkeypatch):
    class _RejectingStreamer:
        sample_rate = 24000
        channels = 1

        def stream(self, text):
            raise RuntimeError("status_code: 401, Invalid API key")
            yield b""  # a generator, so the error surfaces on the first chunk like a vendor SDK

    def _no_device():
        raise OSError("no audio device in test")

    monkeypatch.setattr("tools.tts_tool._load_tts_config", lambda: {"provider": "elevenlabs"})
    monkeypatch.setattr("speech.synthesis.streaming.resolve_streaming_provider",
                        lambda cfg, preferred=None: _RejectingStreamer())
    monkeypatch.setattr("tools.tts_tool._import_sounddevice", _no_device)

    errors = _speak("The first sentence is here. The second sentence follows it.")

    assert errors == ["status_code: 401, Invalid API key"]


def test_concurrent_failures_report_once():
    """Three prefetch threads failing together still give the user one line."""
    from speech.synthesis.speaker import _FailureNotice

    errors: list[str] = []
    notice = _FailureNotice(errors.append)
    barrier = threading.Barrier(8)

    def _fail(i: int) -> None:
        barrier.wait()
        notice(f"failure {i}")

    threads = [threading.Thread(target=_fail, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(errors) == 1
