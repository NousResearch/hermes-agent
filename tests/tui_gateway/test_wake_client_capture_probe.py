"""Desktop wake probes isolate native PortAudio checks and skip them for client capture (#130981)."""

import types

import pytest

from speech.wake_word import listener as wake_word
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport


def _dispatch_sync(request: dict, *, transport) -> dict:
    token = bind_transport(transport)
    try:
        return server.handle_request(request)
    finally:
        reset_transport(token)


@pytest.mark.parametrize("method", ["wake.status", "wake.start"])
@pytest.mark.parametrize(
    "capture, isolated_ready, expected_capture, expect_local_probe",
    [
        ("client", None, "client", False),
        ("auto", False, "client", False),
        ("auto", True, "local", True),
        ("local", None, "local", True),
    ],
)
def test_client_capture_avoids_backend_audio_probe(
    monkeypatch, method, capture, isolated_ready, expected_capture, expect_local_probe
):
    import pm

    calls = []

    class _SoundDevice:
        @staticmethod
        def query_devices(selector=None, kind=None):
            if selector is None and kind is None:
                return [{"name": "test mic", "max_input_channels": 1}]
            return {"name": "test mic", "max_input_channels": 1}

    def import_audio():
        calls.append("audio")
        return _SoundDevice(), object()

    def isolated_probe():
        if isolated_ready is None:
            pytest.fail("explicit capture must not run the auto-capture probe")
        return isolated_ready

    monkeypatch.setattr(pm, "available", lambda _feature: True)
    monkeypatch.setattr(wake_word, "_stt_ready", lambda: True)
    monkeypatch.setattr(wake_word, "_tts_ready", lambda: True)
    monkeypatch.setattr(wake_word, "_import_audio", import_audio)
    monkeypatch.setattr(
        wake_word, "_local_input_device_ready_isolated", isolated_probe
    )
    monkeypatch.setattr(wake_word, "_current_detector", lambda: None)
    monkeypatch.setattr(
        wake_word,
        "load_wake_word_config",
        lambda: {
            "capture": capture,
            "enabled": False,
            "phrase": "hey hermes",
            "provider": "openwakeword",
            "surface": "auto",
        },
    )

    transport = types.SimpleNamespace(_closed=False)
    server._wake_owner_transport = None
    server._wake_owner_surface = ""
    try:
        response = _dispatch_sync(
            {
                "id": f"{method}-{capture}",
                "method": method,
                "params": {"client_capture": True, "surface": "gui"},
            },
            transport=transport,
        )
    finally:
        server._wake_owner_transport = None
        server._wake_owner_surface = ""

    assert "error" not in response
    assert bool(calls) is expect_local_probe
    if method == "wake.status":
        assert response["result"]["capture"] == expected_capture
        if expected_capture == "client":
            assert response["result"]["input_device"] == {"selector": None}
            assert response["result"]["local_input_available"] is False
    else:
        assert response["result"] == {"started": False, "reason": "disabled"}
