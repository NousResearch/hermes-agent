"""A device Windows lists once per audio system is still one device when it is configured by name."""

import types

import pytest

from speech import portaudio_device

_APIS = ("MME", "Windows DirectSound", "Windows WASAPI", "Windows WDM-KS")
_MICS = ("Microphone (Realtek High Definition Audio)", "Microphone (USB Audio)", "Headset Microphone (USB Audio)")


class _WindowsSoundDevice:
    """sounddevice's own name matching over the list Windows gives it: MME cuts names at 31 characters."""

    PortAudioError = RuntimeError
    devices = [(name[:31] if api == "MME" else name, api) for api in _APIS for name in _MICS]

    def __init__(self):
        self.opened = []

    def query_devices(self, device=None, kind=None):
        if device is None:
            return [self.query_devices(i) for i in range(len(self.devices))]
        if isinstance(device, str):
            found, exact = [], []
            for i, (name, api) in enumerate(self.devices):
                full, pos = f"{name}, {api}".lower(), 0
                for word in device.lower().split():
                    pos = full.find(word, pos)
                    if pos < 0:
                        break
                    pos += len(word)
                else:
                    found.append(i)
                    if device.lower() in (name.lower(), full):
                        exact.append(i)
            if not found:
                raise ValueError(f"No {kind} device matching {device!r}")
            if len(found) > 1 and len(exact) != 1:
                raise ValueError(f"Multiple {kind} devices found for {device!r}")
            device = exact[0] if len(found) > 1 else found[0]
        return {"index": device, "name": self.devices[device][0], "default_samplerate": 44100.0}

    def InputStream(self, **kwargs):
        self.opened.append(self.query_devices(kwargs["device"], "input")["index"])
        return types.SimpleNamespace(start=lambda: None, stop=lambda: None, abort=lambda: None,
                                     close=lambda: None, active=True)


@pytest.mark.parametrize("selector, expected", [
    ("Microphone (Realtek High Definition Audio)", 0),  # longer than MME's names
    ("realtek", 0),
    ("Microphone (USB Audio)", 1),  # also inside the headset's name
    ("USB Audio", "USB Audio"),  # two different microphones: sounddevice's error names them
    ("Microphone (Realtek High Definition Audio 2)", "Microphone (Realtek High Definition Audio 2)"),
    ("Headset WASAPI", "Headset WASAPI"),  # works without help
    (7, 7),
    (None, None),
])
def test_a_name_means_one_device_or_stays_as_it_is(monkeypatch, selector, expected):
    sd = _WindowsSoundDevice()
    monkeypatch.setattr(portaudio_device, "sys", types.SimpleNamespace(platform="win32"))
    assert portaudio_device.resolve_device(sd, selector, "input") == expected
    monkeypatch.setattr(portaudio_device, "sys", types.SimpleNamespace(platform="linux"))
    assert portaudio_device.resolve_device(sd, selector, "input") == selector


@pytest.mark.platforms("windows")
def test_recording_and_the_wake_word_open_the_named_microphone(monkeypatch):
    import speech.voice.mode as vm
    import speech.wake_word.listener as ww

    sd, name = _WindowsSoundDevice(), _MICS[0]
    monkeypatch.setattr(vm, "_import_audio", lambda **_: (sd, None))
    monkeypatch.setattr(ww, "_import_audio", lambda: (sd, None))
    monkeypatch.setattr(vm, "_voice_config", lambda: {"input_device": name, "output_device": name})

    assert vm._describe_audio_devices()[0].endswith(f"[voice.input_device={name!r}]")
    vm.AudioRecorder().start()
    ww.WakeWordDetector(types.SimpleNamespace(frame_length=1280), lambda: None, input_device=name)._open_capture(1280)
    assert sd.opened == [0, 0]
    assert vm._output_device() == 0
