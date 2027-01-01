"""Tests for Windows PortAudio input-device disambiguation by HostAPI priority."""

from __future__ import annotations

import types
from unittest.mock import MagicMock

import pytest

from speech import portaudio_device
from speech.portaudio_device import resolve_input_device


class _FakePortAudioError(Exception):
    pass


class _FakePortAudio:
    """Minimal sounddevice stand-in that reproduces PortAudio's ambiguous-name ValueError."""

    PortAudioError = _FakePortAudioError

    def __init__(
        self,
        devices: list[dict],
        hostapis: list[dict],
        *,
        default_hostapi: int | None = 0,
        default_input_index: int = 0,
        default_output_index: int = 2,
    ) -> None:
        self._devices = tuple(
            {"index": i, **dev} for i, dev in enumerate(devices)
        )
        self._hostapis = tuple(hostapis)
        self.default = types.SimpleNamespace(hostapi=default_hostapi)
        self._default_input_index = default_input_index
        self._default_output_index = default_output_index
        self.query_devices_calls: list[tuple[object, object]] = []
        self.opened_streams: list[dict] = []

    def query_devices(self, device=None, kind=None):
        self.query_devices_calls.append((device, kind))
        if device is None and kind is None:
            return self._devices
        if device is None:
            idx = self._default_input_index if kind == "input" else self._default_output_index
            return self._devices[idx]
        if isinstance(device, int):
            if device < 0 or device >= len(self._devices):
                raise ValueError(f"Invalid device index {device}")
            info = self._devices[device]
            if kind == "input" and int(info.get("max_input_channels") or 0) <= 0:
                raise ValueError(f"Device {device} is not an input device")
            if kind == "output" and int(info.get("max_output_channels") or 0) <= 0:
                raise ValueError(f"Device {device} is not an output device")
            return info

        needle = str(device).lower()
        channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
        matches = [
            dev
            for dev in self._devices
            if needle in str(dev.get("name") or "").lower()
            and (kind is None or int(dev.get(channel_key) or 0) > 0)
        ]
        if not matches:
            raise ValueError(f"No {kind or 'audio'} device matching {device!r}")
        if len(matches) > 1:
            names = ", ".join(f"{m['index']}: {m['name']}" for m in matches)
            raise ValueError(f"Multiple {kind or 'audio'} devices match {device!r}: {names}")
        return matches[0]

    def query_hostapis(self, index=None):
        if index is None:
            return self._hostapis
        return self._hostapis[index]


_WINDOWS_HOSTAPIS = [
    {"name": "MME"},
    {"name": "Windows DirectSound"},
    {"name": "Windows WASAPI"},
    {"name": "Windows WDM-KS"},
]


def _windows_sd(*, default_hostapi: int | None = 0) -> _FakePortAudio:
    devices = [
        {
            "name": "Microsoft Sound Mapper - Input",
            "hostapi": 0,
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 44100.0,
        },
        {
            "name": "Microphone (Realtek(R) Audio)",
            "hostapi": 0,
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 44100.0,
        },
        {
            "name": "Speakers (Realtek(R) Audio)",
            "hostapi": 2,
            "max_input_channels": 0,
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Microphone (Realtek(R) Audio)",
            "hostapi": 1,
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 44100.0,
        },
        {
            "name": "Microphone (Realtek(R) Audio)",
            "hostapi": 2,
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Microphone (Realtek(R) Audio)",
            "hostapi": 3,
            "max_input_channels": 2,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Microphone (Realtek(R) Audio) Array",
            "hostapi": 2,
            "max_input_channels": 4,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Headset Mic (HyperX QuadCast S)",
            "hostapi": 0,
            "max_input_channels": 1,
            "max_output_channels": 0,
            "default_samplerate": 44100.0,
        },
        {
            "name": "Headset Mic (HyperX QuadCast S)",
            "hostapi": 2,
            "max_input_channels": 1,
            "max_output_channels": 0,
            "default_samplerate": 48000.0,
        },
    ]
    return _FakePortAudio(devices, _WINDOWS_HOSTAPIS, default_hostapi=default_hostapi)


# ── Core resolution unit tests ───────────────────────────────────────────


def test_duplicate_mic_across_windows_hostapis_picks_wasapi():
    sd = _windows_sd()
    # Baseline: passing the raw name to PortAudio raises the classic duplicate error.
    with pytest.raises(ValueError, match="Multiple input devices match"):
        sd.query_devices("Microphone (Realtek(R) Audio)", "input")

    resolved = resolve_input_device("Microphone (Realtek(R) Audio)", sd, platform="win32")
    assert resolved == 4
    info = sd.query_devices(resolved, "input")
    assert sd.query_hostapis(info["hostapi"])["name"] == "Windows WASAPI"


@pytest.mark.parametrize(
    "selector",
    [
        "Default - Microphone (Realtek(R) Audio)",
        "Communications - Microphone (Realtek(R) Audio)",
        "DEFAULT - Microphone (Realtek(R) Audio)",
        "默认 - Microphone (Realtek(R) Audio)",
        "通信 - Microphone (Realtek(R) Audio)",
        "Default - Communications - Microphone (Realtek(R) Audio)",
        "  microphone   (realtek(r) audio)  ",
    ],
)
def test_electron_virtual_prefixes_and_normalization_resolve_to_wasapi(selector):
    sd = _windows_sd()
    assert resolve_input_device(selector, sd, platform="win32") == 4


@pytest.mark.parametrize(
    "selector",
    [
        "Default",
        "Communications",
        "default",
        "Default - ",
        "Communications - ",
        "默认 - ",
        "通信 - ",
        "Default - Communications - ",
    ],
)
def test_windows_default_aliases_resolve_to_system_default(selector):
    sd = _windows_sd()
    assert resolve_input_device(selector, sd, platform="win32") is None


def test_hyphenated_default_device_name_is_not_stripped():
    sd = _windows_sd()
    assert resolve_input_device("Default-Mic", sd, platform="win32") == "Default-Mic"


def test_chromium_usb_bus_suffix_resolves_to_wasapi():
    sd = _windows_sd()
    resolved = resolve_input_device(
        "Default - Headset Mic (HyperX QuadCast S) (03f0:0f8b)",
        sd,
        platform="win32",
    )
    assert resolved == 8


def test_mme_31_char_truncated_device_name_matches_when_wasapi_absent():
    full_name = "Microphone Array (Intel(R) Smart Sound Technology)"
    truncated = full_name[:31]
    sd = _FakePortAudio(
        [
            {
                "name": truncated,
                "hostapi": 0,
                "max_input_channels": 2,
                "max_output_channels": 0,
            }
        ],
        [{"name": "MME"}],
    )
    assert resolve_input_device(full_name, sd, platform="win32") == 0


def test_exact_normalized_match_beats_substring_match_even_on_lower_hostapi():
    sd = _FakePortAudio(
        [
            {
                "name": "Microphone (Realtek)",
                "hostapi": 0,
                "max_input_channels": 2,
                "max_output_channels": 0,
            },
            {
                "name": "Microphone (Realtek) Array",
                "hostapi": 1,
                "max_input_channels": 2,
                "max_output_channels": 0,
            },
        ],
        [{"name": "MME"}, {"name": "Windows WASAPI"}],
    )
    # Exact match wins over substring match even though the substring is on WASAPI.
    assert resolve_input_device("Microphone (Realtek)", sd, platform="win32") == 0
    # When only substring matches exist, WASAPI wins over MME.
    assert resolve_input_device("Realtek", sd, platform="win32") == 1


def test_hostapi_fallback_priority_without_wasapi():
    # Priority when WASAPI is absent: default hostapi > MME > DirectSound > other > WDM-KS.
    hostapis = [
        {"name": "MME"},
        {"name": "Windows DirectSound"},
        {"name": "Windows WDM-KS"},
        {"name": "ASIO"},
    ]
    devices = [
        {"name": "USB Mic", "hostapi": 2, "max_input_channels": 1},  # 0: WDM-KS
        {"name": "USB Mic", "hostapi": 3, "max_input_channels": 1},  # 1: ASIO (other)
        {"name": "USB Mic", "hostapi": 1, "max_input_channels": 1},  # 2: DirectSound
        {"name": "USB Mic", "hostapi": 0, "max_input_channels": 1},  # 3: MME
    ]

    # PortAudio default hostapi (DirectSound = 1) beats MME when WASAPI is absent.
    sd_default_ds = _FakePortAudio(devices, hostapis, default_hostapi=1)
    assert resolve_input_device("USB Mic", sd_default_ds, platform="win32") == 2

    # Without a matching default hostapi, MME beats DirectSound > ASIO > WDM-KS.
    sd_no_default = _FakePortAudio(devices, hostapis, default_hostapi=None)
    assert resolve_input_device("USB Mic", sd_no_default, platform="win32") == 3

    # Without WASAPI or MME, DirectSound beats ASIO > WDM-KS.
    sd_no_mme = _FakePortAudio(devices[:3], hostapis, default_hostapi=None)
    assert resolve_input_device("USB Mic", sd_no_mme, platform="win32") == 2

    # Without WASAPI, MME, or DirectSound, other API beats WDM-KS.
    sd_only_other_and_wdmks = _FakePortAudio(devices[:2], hostapis, default_hostapi=None)
    assert resolve_input_device("USB Mic", sd_only_other_and_wdmks, platform="win32") == 1

    # Only WDM-KS present -> resolves to WDM-KS index.
    sd_only_wdmks = _FakePortAudio(devices[:1], hostapis, default_hostapi=None)
    assert resolve_input_device("USB Mic", sd_only_wdmks, platform="win32") == 0


def test_hostapi_zero_arg_query_fallback_still_picks_wasapi():
    """Supports sounddevice stand-ins where query_hostapis() takes no index arg."""
    devices = (
        {"name": "USB Mic", "hostapi": 0, "max_input_channels": 1},
        {"name": "USB Mic", "hostapi": 1, "max_input_channels": 1},
    )
    hostapis = ({"name": "MME"}, {"name": "Windows WASAPI"})
    sd = types.SimpleNamespace(
        default=types.SimpleNamespace(hostapi=0),
        query_devices=lambda: devices,
        query_hostapis=lambda: hostapis,
    )
    assert resolve_input_device("USB Mic", sd, platform="win32") == 1


@pytest.mark.parametrize(
    "selector,expected",
    [
        (0, 0),
        (3, 3),
        ("0", 0),
        ("3", 3),
        (" 12 ", 12),
        (None, None),
        ("", None),
        ("   ", None),
        (False, None),
        (True, None),
    ],
)
def test_integer_string_integer_and_empty_selectors_bypass_device_scan(selector, expected):
    sd = _windows_sd()
    assert resolve_input_device(selector, sd, platform="win32") == expected
    assert sd.query_devices_calls == []


def test_output_only_devices_are_ignored():
    sd = _FakePortAudio(
        [
            {
                "name": "Speakers (Realtek)",
                "hostapi": 1,
                "max_input_channels": 0,
                "max_output_channels": 2,
            },
            {
                "name": "Speakers (Realtek)",
                "hostapi": 0,
                "max_input_channels": 2,
                "max_output_channels": 0,
            },
            {
                "name": "HDMI Output Only",
                "hostapi": 1,
                "max_input_channels": 0,
                "max_output_channels": 2,
            },
        ],
        [{"name": "MME"}, {"name": "Windows WASAPI"}],
    )
    # Output-only WASAPI entry is skipped; input-capable MME entry wins.
    assert resolve_input_device("Speakers (Realtek)", sd, platform="win32") == 1
    # Name matching only an output-only device stays unresolved (never returns output index).
    assert resolve_input_device("HDMI Output Only", sd, platform="win32") == "HDMI Output Only"


def test_unmatched_name_and_query_failures_fall_back_gracefully():
    sd = _windows_sd()
    assert resolve_input_device("Nonexistent Mic", sd, platform="win32") == "Nonexistent Mic"
    # Non-ASCII superscript digit does not crash int() conversion.
    assert resolve_input_device("²", sd, platform="win32") == "²"

    failing_sd = types.SimpleNamespace(
        query_devices=MagicMock(side_effect=RuntimeError("PortAudio busy"))
    )
    assert resolve_input_device("USB Mic", failing_sd, platform="win32") == "USB Mic"

    dict_sd = types.SimpleNamespace(query_devices=lambda: {"name": "USB Mic"})
    assert resolve_input_device("USB Mic", dict_sd, platform="win32") == "USB Mic"


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_non_windows_passthrough_skips_windows_disambiguation(plat):
    sd = _windows_sd()
    assert resolve_input_device("Microphone (Realtek(R) Audio)", sd, platform=plat) == (
        "Microphone (Realtek(R) Audio)"
    )
    assert resolve_input_device("Default - Microphone (Realtek(R) Audio)", sd, platform=plat) == (
        "Default - Microphone (Realtek(R) Audio)"
    )
    # Linux ALSA/PipeWire literally exposes a device named "default".
    assert resolve_input_device("default", sd, platform=plat) == "default"
    assert resolve_input_device(3, sd, platform=plat) == 3
    assert resolve_input_device("3", sd, platform=plat) == 3
    assert resolve_input_device(None, sd, platform=plat) is None
    assert resolve_input_device("", sd, platform=plat) is None
    assert sd.query_devices_calls == []


# ── Sibling integration tests (wake_word + voice.mode) ───────────────────


class _StaticInputStream:
    """Context-manager and start/stop InputStream stand-in for integration checks."""

    def __init__(self, np_mod, levels, **kwargs) -> None:
        self._np = np_mod
        self._levels = list(levels)
        self.kwargs = kwargs
        self.reads = 0
        self.active = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def abort(self) -> None:
        self.active = False

    def close(self) -> None:
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @property
    def read_available(self) -> int:
        return int(self.kwargs.get("blocksize") or 480)

    def read(self, frames: int):
        level = self._levels[min(self.reads, len(self._levels) - 1)]
        self.reads += 1
        return self._np.full((frames, 1), level, dtype=self._np.int16), False


def test_wake_word_detector_and_status_resolve_windows_wasapi(monkeypatch):
    import speech.wake_word.listener as ww

    np = pytest.importorskip("numpy")
    sd = _windows_sd()
    opened: list[dict] = []

    def _make_stream(**kwargs):
        # Verify the selector actually passes PortAudio validation before opening.
        sd.query_devices(kwargs["device"], "input")
        opened.append(kwargs)
        return _StaticInputStream(np, [500], **kwargs)

    sd.InputStream = _make_stream
    monkeypatch.setattr(portaudio_device, "_current_platform", lambda: "win32")
    monkeypatch.setattr(ww, "_import_audio", lambda: (sd, np))
    monkeypatch.setattr(ww, "_detector", None)

    class _NoopEngine:
        frame_length = 4

        def process(self, _frame):
            return False

        def reset(self):
            pass

        def close(self):
            pass

    selector = "Default - Microphone (Realtek(R) Audio)"
    status = ww.get_input_device_status({"input_device": selector})
    assert status["selector"] == selector
    assert status["name"] == "Microphone (Realtek(R) Audio)"
    assert status["hostapi"] == "Windows WASAPI"
    assert "error" not in status

    det = ww.WakeWordDetector(_NoopEngine(), lambda: None, input_device=selector)
    det.start()
    try:
        assert opened[0]["device"] == 4
        assert opened[0]["samplerate"] == 48000
        assert det.input_device_details["hostapi"] == "Windows WASAPI"
        assert "error" not in det.input_device_details
    finally:
        det.stop()


@pytest.mark.parametrize("path", ["recorder", "barge_in", "full_duplex"])
def test_voice_mode_capture_paths_disambiguate_windows_input_device(
    monkeypatch,
    tmp_path,
    path,
):
    import speech.voice.mode as vm

    np = pytest.importorskip("numpy")
    sd = _windows_sd()
    opened: list[dict] = []
    levels = [100] * 15 + [5000] * 30 + [0] * 500

    def _make_stream(**kwargs):
        # Fails with ValueError if raw ambiguous string ever reaches InputStream.
        sd.query_devices(kwargs["device"], "input")
        opened.append(kwargs)
        return _StaticInputStream(np, levels, **kwargs)

    sd.InputStream = _make_stream
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(portaudio_device, "_current_platform", lambda: "win32")
    monkeypatch.setattr(vm, "_import_audio", lambda allow_install=True: (sd, np))
    monkeypatch.setattr(vm.AudioRecorder, "_open_live_session", lambda self, rate: None)
    monkeypatch.setattr(
        vm,
        "_voice_config",
        lambda: {"input_device": "Communications - Microphone (Realtek(R) Audio)"},
    )
    out_wav = str(tmp_path / "captured.wav")
    monkeypatch.setattr(
        vm.AudioRecorder,
        "_write_wav",
        staticmethod(lambda audio, sample_rate=None: out_wav),
    )

    if path == "recorder":
        recorder = vm.AudioRecorder()
        recorder.start()
        recorder.shutdown()
    else:
        stops = iter([False] * len(levels) + [True] * 10_000)
        if path == "barge_in":
            assert vm.listen_for_speech(lambda: next(stops), capture=True) == out_wav
        else:
            assert vm.full_duplex_listen(lambda: next(stops), is_playing=lambda: False) == out_wav

    assert len(opened) == 1
    assert opened[0]["device"] == 4
    assert opened[0]["samplerate"] == 48000


def test_voice_mode_describe_audio_devices_resolves_duplicate_and_reports_missing(monkeypatch):
    import speech.voice.mode as vm

    sd = _windows_sd()
    monkeypatch.setattr(portaudio_device, "_current_platform", lambda: "win32")
    monkeypatch.setattr(vm, "_import_audio", lambda allow_install=True: (sd, None))

    # Ambiguous Windows name with Electron prefix resolves cleanly (no NOT FOUND).
    selector = "Default - Microphone (Realtek(R) Audio)"
    monkeypatch.setattr(vm, "_voice_config", lambda: {"input_device": selector})
    lines = vm._describe_audio_devices()
    assert lines[0] == (
        f"Audio input: Microphone (Realtek(R) Audio) [voice.input_device={selector!r}]"
    )

    # Unmatched name still surfaces NOT FOUND before record time.
    monkeypatch.setattr(vm, "_voice_config", lambda: {"input_device": "Missing USB Mic"})
    missing_lines = vm._describe_audio_devices()
    assert missing_lines[0].startswith("Audio input: NOT FOUND (")
    assert "Missing USB Mic" in missing_lines[0]
