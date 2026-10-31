"""Tests for speech.wake_word.listener — the "Hey Hermes" hotword detector.

No live audio or network: the sounddevice import is faked, engines are stubbed,
and lazy-dep availability is monkeypatched. Covers config resolution, engine
dispatch, the requirements probe, the detector fire/cooldown loop, and the
process-wide singleton lifecycle.
"""

import multiprocessing
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

import pm
import importlib

pm_ensure = importlib.import_module("pm.install")
import speech.wake_word.listener as ww
from tests.waiting import wait_until


# ── Config helpers ───────────────────────────────────────────────────────


def test_config_defaults_and_clamping():
    assert ww._provider({"provider": "Porcupine"}) == "porcupine"
    assert ww._input_device({}) is None
    assert ww._input_device({"input_device": 7}) == 7
    assert ww._input_device({"input_device": " Microphone Array "}) == "Microphone Array"
    assert ww._input_device({"input_device": ""}) is None
    assert ww._input_device({"input_device": False}) is None
    assert ww._sensitivity({"sensitivity": 5}) == 1.0
    assert ww._sensitivity({"sensitivity": -1}) == 0.0
    # Invalid input falls back to the configured default, not a hardcoded 0.5.
    assert ww._sensitivity({"sensitivity": "nope"}) == ww._DEFAULTS["sensitivity"]
    assert ww._sensitivity({}) == ww._DEFAULTS["sensitivity"]


def test_wake_surface_enabled_gate():
    # Disabled → never, regardless of surface.
    assert ww.wake_surface_enabled("cli", {"enabled": False, "surface": "cli"}) is False
    # auto → every surface is eligible; ownership still admits only one.
    for s in ("cli", "tui", "gui"):
        assert ww.wake_surface_enabled(s, {"enabled": True, "surface": "auto"}) is True
    # Pinned surface → only that one.
    cfg = {"enabled": True, "surface": "tui"}
    assert ww.wake_surface_enabled("tui", cfg) is True
    assert ww.wake_surface_enabled("cli", cfg) is False
    assert ww.wake_surface_enabled("gui", cfg) is False
    # Missing/blank surface defaults to auto.
    assert ww.wake_surface_enabled("gui", {"enabled": True}) is True


def test_looks_like_path():
    from speech.wake_word.engines import _looks_like_path
    assert _looks_like_path("models/hey_hermes.onnx")
    assert _looks_like_path("custom.ppn")
    assert not _looks_like_path("hey_jarvis")


@pytest.mark.parametrize("system,machine,expected", [
    ("win32", "ARM64", "sherpa"),
    ("win32", "AMD64", "openwakeword"),
    ("darwin", "x86_64", "sherpa"),
    ("darwin", "arm64", "openwakeword"),
    ("linux", "x86_64", "openwakeword"),
    ("linux", "aarch64", "openwakeword"),
])
@pytest.mark.parametrize("saved", [None, "wake_word: {}\n", "wake_word:\n  provider: auto\n"])
def test_loaded_wake_defaults_resolve_supported_provider(tmp_path, monkeypatch, system, machine, expected, saved):
    from functools import partial

    from pm.extras import extra_supported

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    if saved is not None:
        path.write_text(saved, encoding="utf-8")
    cfg = ww.load_wake_word_config()
    assert cfg["provider"] == "auto"
    supported = partial(extra_supported, environment={"sys_platform": system, "platform_machine": machine},
                        importable=lambda _: False)
    assert ww._provider(cfg, supported=supported) == expected
    assert ww._provider({}, supported=supported) == expected
    assert supported(ww._PROVIDERS[expected][1])
    assert not ww.wake_surface_enabled("gui", cfg)
    assert cfg["provider"] == "auto"
    if saved is not None:
        assert path.read_text(encoding="utf-8") == saved


def test_load_wake_word_config_guards_non_dict(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda: {"wake_word": "oops"}
    )
    assert ww.load_wake_word_config() == {}


# ── Engine dispatch ──────────────────────────────────────────────────────


def test_build_engine_dispatch(monkeypatch):
    monkeypatch.setattr(ww, "_OpenWakeWordEngine", lambda cfg: "oww")
    monkeypatch.setattr(ww, "_PorcupineEngine", lambda cfg: "pv")
    monkeypatch.setattr(ww, "_SherpaKwsEngine", lambda cfg: "sherpa")
    expected = {"openwakeword": "oww", "porcupine": "pv", "sherpa": "sherpa"}[ww._provider({})]
    assert ww._build_engine(ww.load_wake_word_config()) == expected
    assert ww._build_engine({"provider": "auto"}) == expected
    assert ww._build_engine({"provider": "openwakeword"}) == "oww"
    assert ww._build_engine({"provider": "porcupine"}) == "pv"
    with pytest.raises(ValueError):
        ww._build_engine({"provider": "bogus"})


def test_engine_construction_ensures_audio_io_only_for_local_capture(monkeypatch, tmp_path):
    """Constructor-to-capture admission: an engine constructor ensures its own
    wake-* extra always, but audio-io (sounddevice+numpy) ONLY when the resolved
    capture mode is local. Client capture (desktop streams PCM via wake.feed)
    must never trigger installation of local audio libraries.

    Regression (Q033): the active engine constructors ensured only wake-*, so a
    freshly installed per-engine extra without sounddevice/numpy failed at
    capture; the extracted _ensure_dep fixed that but was dead code because
    wake_word shadowed the extracted classes.
    """
    from speech.wake_word import engines

    ensured: list[str] = []

    def _fake_ensure_import(feature, *a, **k):
        ensured.append(feature)

    monkeypatch.setattr(pm, "ensure_import", _fake_ensure_import)
    monkeypatch.setattr(pm, "available", lambda feature: feature in ensured)

    class _FakeModel:
        id = "hey_hermes"

        @staticmethod
        def from_model(model_path, libtensorflowlite_c_path=None):
            return _FakeModel()

        def process_streaming(self, embeddings):
            return iter(())

        def reset(self):
            pass

        def close(self):
            pass

    class _FakeFeatures:
        @staticmethod
        def from_builtin(models_dir=None, libtensorflowlite_c_path=None):
            return _FakeFeatures()

        def process_streaming(self, audio_chunk):
            return iter(())

        def reset(self):
            pass

        def close(self):
            pass

    mod = types.ModuleType("pyopen_wakeword")
    mod.OpenWakeWord = _FakeModel
    mod.OpenWakeWordFeatures = _FakeFeatures
    mod.Model = ()  # no built-in names here: these cases exercise paths/aliases
    monkeypatch.setitem(sys.modules, "pyopen_wakeword", mod)

    cfg = {"provider": "openwakeword"}

    # Client capture: engine extra only, never audio-io.
    engines._OpenWakeWordEngine({**cfg, "capture": "client"})
    assert "wake-openwakeword" in ensured
    assert "audio-io" not in ensured

    # Local capture: engine extra plus the capture deps.
    ensured.clear()
    engines._OpenWakeWordEngine({**cfg, "capture": "local"})
    assert "wake-openwakeword" in ensured
    assert "audio-io" in ensured

    # The caller has already selected client capture even when config says auto.
    ensured.clear()
    monkeypatch.setattr(ww, "_lock_path", lambda: tmp_path / "wake.lock")
    owner = object()
    try:
        ww.start_listening(lambda: None, owner=owner, config=cfg, external_audio=True)
        assert "wake-openwakeword" in ensured
        assert "audio-io" not in ensured
    finally:
        ww.stop_listening(owner=owner)


# ── Requirements probe ───────────────────────────────────────────────────


def _voice_loop_ready(monkeypatch, stt=True, tts=True):
    """Pin the STT/TTS probes so requirements tests don't depend on the
    test venv's installed voice stack."""
    monkeypatch.setattr(ww, "_stt_ready", lambda: stt)
    monkeypatch.setattr(ww, "_tts_ready", lambda: tts)
    monkeypatch.setattr("pm.extras._PLATFORM_GATES", {})


@pytest.mark.parametrize("system,machine", [("win32", "ARM64"), ("darwin", "x86_64")])
@pytest.mark.parametrize("provider", ["auto", *ww._PROVIDERS])
def test_loaded_provider_requirements_preserve_choices_and_require_keys(tmp_path, monkeypatch, system, machine, provider):
    from functools import partial

    from pm.extras import extra_supported

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("PORCUPINE_ACCESS_KEY", raising=False)
    saved = f"wake_word:\n  provider: {provider}\n  capture: client\n"
    path = tmp_path / "config.yaml"
    path.write_text(saved, encoding="utf-8")
    cfg = ww.load_wake_word_config()
    supported = partial(extra_supported, environment={"sys_platform": system, "platform_machine": machine},
                        importable=lambda _: False)
    monkeypatch.setattr(pm, "available", lambda _: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(ww, "_stt_ready", lambda: True)
    monkeypatch.setattr(ww, "_tts_ready", lambda: True)
    result = ww.check_wake_word_requirements(cfg, supported=supported)
    selected = ww._provider(cfg, supported=supported)
    assert result["provider"] == selected
    if provider != "auto":
        assert selected == provider
    if not supported(ww._PROVIDERS[selected][1]):
        assert not result["available"]
        assert "not supported on this platform" in result["hint"]
    elif selected == "porcupine":
        assert not result["available"]
        assert not result["access_key_set"]
        assert "PORCUPINE_ACCESS_KEY" in result["hint"]
        monkeypatch.setenv("PORCUPINE_ACCESS_KEY", "test-key")
        assert ww.check_wake_word_requirements(cfg, supported=supported)["available"]
    else:
        assert result["available"]
    assert not ww.wake_surface_enabled("gui", cfg)
    assert cfg["provider"] == provider
    assert path.read_text(encoding="utf-8") == saved


def test_requirements_openwakeword_available(monkeypatch):
    _voice_loop_ready(monkeypatch)
    monkeypatch.setattr(ww, "_audio_available", lambda: True)
    monkeypatch.setattr(pm, "available", lambda f: True)
    r = ww.check_wake_word_requirements(
        {"provider": "openwakeword", "phrase": "hey hermes"}
    )
    assert r["available"] is True
    assert r["provider"] == "openwakeword"
    assert r["phrase"] == "hey hermes"


def test_tts_ready_is_a_probe_never_an_installer(monkeypatch):
    """_tts_ready must NOT trigger lazy pip installs from a status poll.

    Regression: check_tts_requirements → _import_edge_tts → pm.ensure_import
    ran pip inside wake.status; a slow/failed install froze the poll and
    unmounted the desktop ear. Uninstalled-but-lazy-installable counts as
    ready WITHOUT calling ensure/check.
    """
    import types as _types

    monkeypatch.setattr(
        ww, "_tts_ready", ww.__dict__["_tts_ready"]
    )  # use the real implementation
    fake_tts = _types.SimpleNamespace(
        _get_provider=lambda cfg: "edge",
        _load_tts_config=dict,
        check_tts_requirements=lambda: (_ for _ in ()).throw(
            AssertionError("check_tts_requirements must not run when deps are missing")
        ),
    )
    monkeypatch.setitem(sys.modules, "tools.tts_tool", fake_tts)

    # Deps missing + lazy installs allowed → ready (installs at first speak).
    monkeypatch.setattr(pm, "available", lambda f: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)
    assert ww._tts_ready() is True

    # Deps missing + lazy installs disabled → not ready.
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: False)
    assert ww._tts_ready() is False

    # Deps present → falls through to the real requirements check.
    fake_tts.check_tts_requirements = lambda: True
    monkeypatch.setattr(pm, "available", lambda f: True)
    assert ww._tts_ready() is True


def test_requirements_fresh_install_lazy_allowed(monkeypatch):
    """Deps missing + lazy installs allowed → available, so /wake on can
    reach the engine constructor's ``pm.ensure_import()`` call.

    Regression: the audio probe imports sounddevice/numpy — packages the
    lazy installer would fetch — so gating ``available`` on it made the
    lazy-install path unreachable on a fresh machine (the /wake on handler
    printed the pip hint and bailed before ensure() ever ran).
    """
    def _boom():
        raise AssertionError("audio probe must not run while deps are missing")

    _voice_loop_ready(monkeypatch)
    monkeypatch.setattr(ww, "_audio_available", _boom)
    monkeypatch.setattr(pm, "available", lambda f: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)
    r = ww.check_wake_word_requirements({"provider": "openwakeword"})
    assert r["available"] is True
    assert r["deps_available"] is False
    assert r["hint"] == ""


@pytest.mark.parametrize("capture", ["local", "client"])
@pytest.mark.parametrize("provider", ["openwakeword", "oww", "local"])
def test_requirements_reject_unsupported_engine_without_attempting_install(monkeypatch, capture, provider):
    from pm import extras

    _voice_loop_ready(monkeypatch)
    monkeypatch.setattr(extras, "_PLATFORM_GATES", {"wake-openwakeword": "python_version < '0'"})
    monkeypatch.setattr(extras, "_importable", lambda anchor: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)
    monkeypatch.setenv("PORCUPINE_ACCESS_KEY", "test-key")

    def no_install(*args, **kwargs):
        pytest.fail("a requirements probe must not install dependencies")

    monkeypatch.setattr(pm_ensure, "sync_venv", no_install)
    result = ww.check_wake_word_requirements({"provider": provider, "capture": capture})
    assert result["available"] is False
    assert "not supported" in result["hint"]
    assert "wake_word.provider" in result["hint"]
    assert "sherpa" in result["hint"] and "porcupine" in result["hint"]
    assert "uv sync" not in result["hint"]
    for alternative in ("sherpa", "porcupine"):
        assert ww.check_wake_word_requirements({"provider": alternative, "capture": capture})["available"] is True


def test_requirements_lazy_disabled_returns_remedy_not_nameerror(monkeypatch):
    """Deps missing + lazy installs disabled → unavailable WITH a remedy hint.

    Regression (C29): a competing legacy hint ladder also ran on this path and
    referenced the deleted lazy-deps module by bare name — a NameError crashed
    the status probe instead of returning ``hint``.
    """
    _voice_loop_ready(monkeypatch)
    monkeypatch.setattr(ww, "_audio_available", lambda: True)
    monkeypatch.setattr(pm, "available", lambda f: False)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: False)
    r = ww.check_wake_word_requirements({"provider": "openwakeword"})
    assert r["available"] is False
    assert r["deps_available"] is False
    assert "hermes pm install --extra wake-openwakeword" in r["hint"]


def test_requirements_deps_present_but_no_audio_hint(monkeypatch):
    """Once deps ARE installed, a failing audio probe blocks with a mic hint
    (lazy installs can't fix a missing audio device)."""
    _voice_loop_ready(monkeypatch)
    monkeypatch.setattr(ww, "_audio_available", lambda: False)
    monkeypatch.setattr(ww, "_local_input_device_ready", lambda: False)
    monkeypatch.setattr(pm, "available", lambda f: True)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)
    r = ww.check_wake_word_requirements({"provider": "openwakeword", "capture": "local"})
    assert r["available"] is False
    assert "audio device" in r["hint"] or "microphone" in r["hint"].lower()


def test_portaudio_init_failure_counts_as_no_local_audio(monkeypatch, portaudio_init_fails):
    """A PortAudioError from ``import sounddevice`` (headless backend, no PulseAudio server)
    means "no local audio", so client capture can still arm (#165181)."""
    _voice_loop_ready(monkeypatch)
    monkeypatch.setattr(pm, "available", lambda f: True)
    monkeypatch.setattr(pm_ensure, "lazy_installs_allowed", lambda: True)

    assert ww._audio_available() is False
    with pytest.raises(OSError, match="PortAudio could not be initialized"):
        ww._import_audio()

    client = ww.check_wake_word_requirements({"provider": "openwakeword", "capture": "client"})
    assert client["available"] is True
    local = ww.check_wake_word_requirements({"provider": "openwakeword", "capture": "local"})
    assert local["available"] is False


# ── openWakeWord engine (pyopen-wakeword; bundled model, no runtime fetch) ──


def test_openwakeword_custom_model_path_used(monkeypatch, tmp_path):
    # A custom ``model`` path passes through to pyopen-wakeword as-is. The
    # shared feature models come from the wheel (from_builtin) — there is no
    # download_models step to regress.
    captured = {}

    class _FakeModel:
        def __init__(self, model_path, libtensorflowlite_c_path=None):
            self.id = os.path.splitext(os.path.basename(str(model_path)))[0]
            captured["path"] = str(model_path)

        @staticmethod
        def from_model(model_path, libtensorflowlite_c_path=None):
            return _FakeModel(model_path, libtensorflowlite_c_path)

        def process_streaming(self, embeddings):
            return iter(())

        def reset(self):
            pass

        def close(self):
            pass

    class _FakeFeatures:
        @staticmethod
        def from_builtin(models_dir=None, libtensorflowlite_c_path=None):
            return _FakeFeatures()

        def process_streaming(self, audio_chunk):
            return iter(())

        def reset(self):
            pass

        def close(self):
            pass

    mod = types.ModuleType("pyopen_wakeword")
    mod.OpenWakeWord = _FakeModel
    mod.OpenWakeWordFeatures = _FakeFeatures
    mod.Model = ()  # no built-in names here: these cases exercise paths/aliases
    monkeypatch.setitem(sys.modules, "pyopen_wakeword", mod)
    monkeypatch.setattr(pm, "ensure_import", lambda *a, **k: None)
    model_path = tmp_path / "hey_hermes.tflite"
    model_path.write_bytes(b"test model")
    eng = ww._OpenWakeWordEngine(
        {"provider": "openwakeword", "openwakeword": {"model": str(model_path)}}
    )
    assert captured["path"] == str(model_path)
    assert eng._labels == ["hey_hermes"]


def test_openwakeword_rejects_missing_model_before_native_construction(monkeypatch):
    """A bare unknown model name must not reach TFLite's unsafe file loader."""
    calls = []

    class _FakeModel:
        @staticmethod
        def from_model(model_path, libtensorflowlite_c_path=None):
            calls.append(model_path)
            return object()

    class _FakeFeatures:
        @staticmethod
        def from_builtin(models_dir=None, libtensorflowlite_c_path=None):
            return _FakeFeatures()

    mod = types.ModuleType("pyopen_wakeword")
    mod.OpenWakeWord = _FakeModel
    mod.OpenWakeWordFeatures = _FakeFeatures
    monkeypatch.setitem(sys.modules, "pyopen_wakeword", mod)
    monkeypatch.setattr(pm, "ensure_import", lambda *a, **k: None)

    with pytest.raises(ValueError, match="wake word model not found: hey_jarvis"):
        ww._OpenWakeWordEngine(
            {"provider": "openwakeword", "openwakeword": {"model": "hey_jarvis"}}
        )
    assert calls == []


def test_bundled_hey_hermes_model_ships_on_disk():
    # The "hey hermes" wake word works out of the box only if the model is
    # actually bundled. pyopen-wakeword runs TFLite only.
    path = ww._bundled_wakeword_path()
    assert os.path.exists(path), path
    assert os.path.getsize(path) > 1024, path


def _fake_pyopen_wakeword(monkeypatch, names=("okay_nabu", "hey_jarvis", "alexa")):
    """Install a fake ``pyopen_wakeword`` that records how the model was loaded.

    Mirrors the shipped API (``Model`` enum + ``OpenWakeWord.from_model`` /
    ``.from_builtin(model)``) so a test can tell a built-in name from a path.
    """
    calls: dict[str, str] = {}

    class _Member:
        def __init__(self, value):
            self.value = value

    class _Models:
        def __iter__(self):
            return iter(_Member(name) for name in names)

    class _FakeModel:
        def __init__(self, model_id):
            self.id = model_id

        @staticmethod
        def from_model(model_path, libtensorflowlite_c_path=None):
            calls["from_model"] = str(model_path)
            return _FakeModel(os.path.splitext(os.path.basename(str(model_path)))[0])

        @staticmethod
        def from_builtin(model, models_dir=None, libtensorflowlite_c_path=None):
            calls["from_builtin"] = model.value
            return _FakeModel(model.value)

        def process_streaming(self, embeddings):
            return iter(())

        def reset(self):
            pass

        def close(self):
            pass

    class _FakeFeatures:
        @staticmethod
        def from_builtin(models_dir=None, libtensorflowlite_c_path=None):
            return _FakeFeatures()

        def process_streaming(self, audio_chunk):
            return iter(())

        def reset(self):
            pass

        def close(self):
            pass

    mod = types.ModuleType("pyopen_wakeword")
    mod.OpenWakeWord = _FakeModel
    mod.OpenWakeWordFeatures = _FakeFeatures
    mod.Model = _Models()
    monkeypatch.setitem(sys.modules, "pyopen_wakeword", mod)
    monkeypatch.setattr(pm, "ensure_import", lambda *a, **k: None)
    return calls


def _openwakeword_engine(model):
    return ww._OpenWakeWordEngine({"provider": "openwakeword", "openwakeword": {"model": model}})


def test_builtin_openwakeword_name_arms_the_bundled_openwakeword_model(monkeypatch):
    # ``hey_jarvis`` is documented as a valid ``wake_word.openwakeword.model``
    # value, but a bare name is not a path: from_model() handed it to the native
    # TFLite loader and the process segfaulted (#147249).
    calls = _fake_pyopen_wakeword(monkeypatch)
    eng = _openwakeword_engine("hey_jarvis")
    assert calls == {"from_builtin": "hey_jarvis"}
    assert eng._labels == ["hey_jarvis"]


def test_builtin_name_match_ignores_case(monkeypatch):
    calls = _fake_pyopen_wakeword(monkeypatch)
    _openwakeword_engine("Hey_Jarvis")
    assert calls == {"from_builtin": "hey_jarvis"}


def test_unknown_bare_name_still_goes_to_from_model(monkeypatch):
    # Only names the shipped ``Model`` enum knows are built-ins. Everything else
    # keeps the old pass-through, so the missing-model guard stays the one place
    # that reports a typo.
    calls = _fake_pyopen_wakeword(monkeypatch)
    _openwakeword_engine("hey_jarviss")
    assert calls == {"from_model": "hey_jarviss"}


def test_a_model_file_named_like_a_builtin_still_loads_from_its_path(monkeypatch, tmp_path):
    calls = _fake_pyopen_wakeword(monkeypatch)
    custom = tmp_path / "alexa.tflite"
    custom.write_bytes(b"\x00" * 8)
    _openwakeword_engine(str(custom))
    assert calls == {"from_model": str(custom)}


def test_bundled_alias_still_loads_the_shipped_hey_hermes_model(monkeypatch):
    calls = _fake_pyopen_wakeword(monkeypatch)
    _openwakeword_engine("hermes")
    assert calls == {"from_model": ww._bundled_wakeword_path()}


# ── Detector loop ────────────────────────────────────────────────────────


class _FakeStream:
    """Always-readable input stream that yields trivial frames."""

    def __init__(self, **_kw):
        self.closed = False

    def start(self):
        pass

    def read(self, n):
        time.sleep(0.01)
        return [0] * n, False

    def stop(self):
        pass

    def close(self):
        self.closed = True


class _FakeEngine:
    frame_length = 4

    def __init__(self, fire=True):
        self._fire = fire
        self.closed = False
        self.resets = 0

    def process(self, frame):
        return self._fire

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


def _fake_audio(monkeypatch):
    fake_sd = types.SimpleNamespace(InputStream=lambda **kw: _FakeStream(**kw))
    monkeypatch.setattr(ww, "_import_audio", lambda: (fake_sd, None))


class _Frame(list):
    """List with numpy-ish abs()/max() so the silence probe sees real peaks."""

    def __abs__(self):
        return _Frame(abs(x) for x in self)

    def max(self):
        return max(self) if self else 0


class _SilentStream(_FakeStream):
    """Stream that always yields near-zero frames (dead macOS mic)."""

    def read(self, n):
        time.sleep(0.005)
        return _Frame([0] * n), False


class _LoudStream(_FakeStream):
    """Stream that yields audible frames."""

    def read(self, n):
        time.sleep(0.005)
        return _Frame([500] * n), False


def test_detector_opens_configured_input_device_and_reports_backend(monkeypatch):
    opened = []
    reads = []
    processed = []

    class _NativeRateStream(_LoudStream):
        def read(self, n):
            reads.append(n)
            return super().read(n)

    class _RecordingEngine(_FakeEngine):
        def process(self, frame):
            processed.append(frame)
            return False

    def _stream(**kwargs):
        opened.append(kwargs)
        return _NativeRateStream(**kwargs)

    fake_sd = types.SimpleNamespace(
        InputStream=_stream,
        query_devices=lambda selector, kind: {
            "name": "Microphone Array",
            "hostapi": 2,
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
        query_hostapis=lambda index: {"name": "Windows WASAPI"},
    )
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(ww, "_import_audio", lambda: (fake_sd, np))

    det = ww.WakeWordDetector(
        _RecordingEngine(fire=False),
        lambda: None,
        input_device="Microphone Array",
    )
    det.start()
    try:
        assert opened[0]["device"] == "Microphone Array"
        assert opened[0]["samplerate"] == 48000
        assert opened[0]["blocksize"] == 12
        deadline = time.monotonic() + 2.0
        while not processed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert reads[0] == 12
        assert len(processed[0]) == 4
        assert processed[0].tolist() == [500] * 4
        assert det.input_device_details == {
            "selector": "Microphone Array",
            "name": "Microphone Array",
            "hostapi_index": 2,
            "hostapi": "Windows WASAPI",
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        }
    finally:
        det.stop()


@pytest.mark.platforms("windows")
def test_windows_silent_hint_names_selected_device():
    hint = ww.silent_audio_hint(
        {
            "selector": 3,
            "name": "Microphone Array",
            "hostapi": "Windows WASAPI",
        }
    )
    assert "Microphone Array (Windows WASAPI)" in hint
    assert "wake_word.input_device" in hint
    assert "macOS" not in hint


@pytest.mark.platforms("macos")
def test_macos_silent_hint_points_at_privacy_settings():
    """On macOS a silent stream is almost always the TCC mic permission, so the
    hint names System Settings rather than the device."""
    hint = ww.silent_audio_hint(
        {"selector": 1, "name": "MacBook Pro Microphone", "hostapi": "Core Audio"}
    )
    assert "Privacy & Security" in hint
    assert "Microphone" in hint


@pytest.mark.platforms("linux")
def test_linux_silent_hint_names_selected_device():
    hint = ww.silent_audio_hint(
        {"selector": 2, "name": "HD Audio Capture", "hostapi": "ALSA"}
    )
    assert "HD Audio Capture (ALSA)" in hint
    assert "Privacy & Security" not in hint


def test_detector_flags_silent_stream_and_recovers(monkeypatch):
    """A stream of zeros sets audio_silent; audible input clears it."""
    monkeypatch.setattr(ww, "_SILENCE_ALERT_SECONDS", 0.001)  # trip on the first frame
    stream_cls = {"cls": _SilentStream}
    fake_sd = types.SimpleNamespace(InputStream=lambda **kw: stream_cls["cls"](**kw))
    monkeypatch.setattr(ww, "_import_audio", lambda: (fake_sd, None))

    det = ww.WakeWordDetector(_FakeEngine(fire=False), lambda: None)
    det.start()
    try:
        deadline = time.monotonic() + 2.0
        while not det.audio_silent and time.monotonic() < deadline:
            time.sleep(0.01)
        assert det.audio_silent is True
        assert ww.audio_is_silent() is False  # module accessor needs the singleton

        monkeypatch.setattr(ww, "_detector", det)
        assert ww.audio_is_silent() is True

        # Audio returns (permission granted / real mic) — flag clears.
        det.pause()
        stream_cls["cls"] = _LoudStream
        det.resume()
        deadline = time.monotonic() + 2.0
        while det.audio_silent and time.monotonic() < deadline:
            time.sleep(0.01)
        assert det.audio_silent is False
    finally:
        monkeypatch.setattr(ww, "_detector", None)
        det.stop()


# ── Singleton lifecycle ──────────────────────────────────────────────────


def test_detection_callback_can_pause_and_close_stream(monkeypatch, tmp_path):
    streams = []

    def _stream(**kw):
        stream = _FakeStream(**kw)
        streams.append(stream)
        return stream

    fake_sd = types.SimpleNamespace(InputStream=_stream)
    monkeypatch.setattr(ww, "_import_audio", lambda: (fake_sd, None))
    monkeypatch.setattr(ww, "_build_engine", lambda cfg: _FakeEngine(fire=True))
    monkeypatch.setattr(ww, "_lock_path", lambda: tmp_path / "wake.lock")
    owner = object()
    paused = threading.Event()

    def _on_wake():
        if ww.pause_listening(owner=owner):
            paused.set()

    ww.start_listening(_on_wake, owner=owner, config={})
    assert paused.wait(2)
    assert ww.is_listening() is False
    assert streams[0].closed is True
    assert ww.stop_listening(owner=owner) is True


def test_wedged_stream_halts_without_blocking_read_and_aborts_before_close(monkeypatch):
    """A PortAudio device that never delivers samples (#117096) must not wedge pause().

    ``read(n)`` on such a device blocks forever; the detector must never call it
    while ``read_available`` is short, must return from pause() promptly once the
    stop event is set, and must ``abort()`` the stream before ``close()``.
    """
    class _WedgedStream(_FakeStream):
        read_available = 0

        def __init__(self, **kw):
            super().__init__(**kw)
            self.calls = []
            self.read_calls = 0

        def read(self, n):
            self.read_calls += 1
            time.sleep(30)  # a real wedged ALSA/PipeWire read never returns
            return [0] * n, False

        def abort(self):
            self.calls.append("abort")

        def stop(self):
            self.calls.append("stop")

        def close(self):
            self.calls.append("close")
            self.closed = True

    streams = []

    def _stream(**kw):
        streams.append(_WedgedStream(**kw))
        return streams[-1]

    monkeypatch.setattr(ww, "_import_audio", lambda: (types.SimpleNamespace(InputStream=_stream), None))
    det = ww.WakeWordDetector(_FakeEngine(fire=False), on_wake=lambda: None)
    det.start()
    assert det.running is True
    time.sleep(0.2)
    t0 = time.monotonic()
    det.pause()
    assert time.monotonic() - t0 < 1.5, "pause() must not wait out the join timeout"
    assert det.running is False
    stream = streams[0]
    assert stream.read_calls == 0, "read() must not be entered while read_available < frame_length"
    assert stream.calls[:2] == ["abort", "close"]


def test_starved_read_available_falls_back_to_blocking_read(monkeypatch, caplog):
    """A stream that never advances read_available (#118552, Windows DirectSound) must
    not spin in the poll guard forever: after the stall window it warns once, then
    reads blocking — audio flows on such devices, so frames keep arriving."""
    class _StarvedStream(_FakeStream):
        read_available = 0

        def __init__(self, **kw):
            super().__init__(**kw)
            self.read_calls = 0

        def read(self, n):
            self.read_calls += 1
            time.sleep(0.01)
            return [0] * n, False

    streams = []

    def _stream(**kw):
        streams.append(_StarvedStream(**kw))
        return streams[-1]

    monkeypatch.setattr(ww, "_import_audio", lambda: (types.SimpleNamespace(InputStream=_stream), None))
    monkeypatch.setattr(ww, "_READ_STALL_FALLBACK_SECONDS", 0.1)
    det = ww.WakeWordDetector(_FakeEngine(fire=False), on_wake=lambda: None)
    with caplog.at_level("WARNING", logger="speech.wake_word.listener"):
        det.start()
        assert det.running is True
        deadline = time.monotonic() + 3
        while streams and streams[0].read_calls < 5 and time.monotonic() < deadline:
            time.sleep(0.02)
    assert streams[0].read_calls >= 5, "must block-read frames once read_available is starved"
    warnings = [r for r in caplog.records if "falling back to blocking reads" in r.message]
    assert len(warnings) == 1, "the stall fallback warns exactly once per capture"
    det.pause()
    assert det.running is False


def test_starved_and_wedged_read_is_released_by_halt_abort(monkeypatch):
    """Worst case for the #118552 fallback: read_available is starved AND the blocking
    read truly wedges. pause() must join out, abort the capture to unblock the reader,
    and leave ``running`` truthful — the #117096 guarantee survives the fallback."""
    class _StarvedWedgedStream(_FakeStream):
        read_available = 0

        def __init__(self, **kw):
            super().__init__(**kw)
            self.read_calls = 0
            self.calls = []
            self._unblock = threading.Event()

        def read(self, n):
            self.read_calls += 1
            self._unblock.wait(30)  # blocks like a wedged PortAudio read; abort releases
            return [0] * n, False

        def abort(self):
            self.calls.append("abort")
            self._unblock.set()

        def stop(self):
            self.calls.append("stop")

        def close(self):
            self.calls.append("close")
            self.closed = True

    streams = []

    def _stream(**kw):
        streams.append(_StarvedWedgedStream(**kw))
        return streams[-1]

    monkeypatch.setattr(ww, "_import_audio", lambda: (types.SimpleNamespace(InputStream=_stream), None))
    monkeypatch.setattr(ww, "_READ_STALL_FALLBACK_SECONDS", 0.1)
    monkeypatch.setattr(ww, "_HALT_JOIN_SECONDS", 0.2)
    det = ww.WakeWordDetector(_FakeEngine(fire=False), on_wake=lambda: None)
    det.start()
    assert det.running is True
    deadline = time.monotonic() + 3
    while streams and streams[0].read_calls < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert streams[0].read_calls == 1, "starved guard must have fallen back into read()"
    t0 = time.monotonic()
    det.pause()
    assert time.monotonic() - t0 < 2.5, "pause() must abort the wedged read, not block on it"
    stream = streams[0]
    assert "abort" in stream.calls, "halt must abort the capture to release the reader"
    if det._thread is not None:
        det._thread.join(timeout=2)
    assert det.running is False


def test_startup_failure_releases_owner_and_machine_lock(monkeypatch, tmp_path):
    class _BrokenSoundDevice:
        @staticmethod
        def InputStream(**_kw):
            raise OSError("no microphone")

    lock_path = tmp_path / "wake.lock"
    monkeypatch.setattr(ww, "_import_audio", lambda: (_BrokenSoundDevice, None))
    monkeypatch.setattr(ww, "_build_engine", lambda cfg: _FakeEngine(fire=False))
    monkeypatch.setattr(ww, "_lock_path", lambda: lock_path)
    owner = object()

    with pytest.raises(RuntimeError, match="Failed to open"):
        ww.start_listening(lambda: None, owner=owner, config={})

    assert ww.owns_listener(owner) is False
    handle = ww._acquire_machine_lock(lock_path)
    ww._release_machine_lock(handle)


def test_stream_failure_releases_owner_and_machine_lock(monkeypatch, tmp_path):
    class _FailingStream(_FakeStream):
        def read(self, _n):
            raise OSError("device disconnected")

    fake_sd = types.SimpleNamespace(InputStream=lambda **kw: _FailingStream(**kw))
    engine = _FakeEngine(fire=False)
    lock_path = tmp_path / "wake.lock"
    monkeypatch.setattr(ww, "_import_audio", lambda: (fake_sd, None))
    monkeypatch.setattr(ww, "_build_engine", lambda cfg: engine)
    monkeypatch.setattr(ww, "_lock_path", lambda: lock_path)
    owner = object()

    detector = ww.start_listening(lambda: None, owner=owner, config={})
    try:
        # The reader owns the bounded recovery budget and releases the lease
        # only after exhausting it. Join completion rather than assuming an
        # immediate release within the old two-second polling window.
        detector._thread.join(timeout=10)
        assert not detector.running
        assert ww.owns_listener(owner) is False
        assert engine.closed is True
        handle = ww._acquire_machine_lock(lock_path)
        ww._release_machine_lock(handle)
    finally:
        ww.stop_listening(owner=owner)


def _hold_machine_lock(path: str, ready, release) -> None:
    from speech.wake_word import listener as wake_word

    handle = wake_word._acquire_machine_lock(Path(path))
    ready.set()
    release.wait(10)
    assert handle is not None


def test_machine_lock_is_released_when_owner_process_exits(tmp_path):
    lock_path = tmp_path / "wake.lock"
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    release = ctx.Event()
    process = ctx.Process(
        target=_hold_machine_lock,
        args=(str(lock_path), ready, release),
    )
    process.start()
    try:
        assert ready.wait(10)
        with pytest.raises(ww.WakeWordInUse):
            ww._acquire_machine_lock(lock_path)
        release.set()
        process.join(10)
        assert process.exitcode == 0
        handle = ww._acquire_machine_lock(lock_path)
        ww._release_machine_lock(handle)
    finally:
        release.set()
        if process.is_alive():
            process.terminate()
        process.join(10)


# ── Client capture (remote desktop mic → wake.feed) ──────────────────────


def test_resolve_capture_mode_auto_and_prefer_client(monkeypatch):
    monkeypatch.setattr(ww, "_local_input_device_ready", lambda: False)
    # auto without prefer_client stays local (CLI/TUI/status semantics)
    assert ww.resolve_capture_mode({"capture": "auto"}) == "local"
    assert ww.resolve_capture_mode({"capture": "auto"}, prefer_client=True) == "client"
    assert ww.resolve_capture_mode({"capture": "local"}, prefer_client=True) == "local"
    assert ww.resolve_capture_mode({"capture": "client"}) == "client"
    assert ww.resolve_capture_mode({"capture": "auto"}, force_local=True) == "local"
    monkeypatch.setattr(ww, "_local_input_device_ready", lambda: True)
    assert ww.resolve_capture_mode({"capture": "auto"}) == "local"
    # A working backend mic wins under auto even for a preferring surface, so
    # local desktops keep PortAudio + wake_word.input_device selection.
    assert ww.resolve_capture_mode({"capture": "auto"}, prefer_client=True) == "local"
    # Explicit client still forces streaming (backend mic exists but is wrong).
    assert ww.resolve_capture_mode({"capture": "client"}, prefer_client=True) == "client"


def test_client_capture_feed_fires(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")

    monkeypatch.setattr(ww, "_build_engine", lambda cfg: _FakeEngine(fire=True))
    monkeypatch.setattr(ww, "_lock_path", lambda: tmp_path / "wake.lock")
    # External mode must not import sounddevice
    monkeypatch.setattr(
        ww,
        "_import_audio",
        lambda: (_ for _ in ()).throw(OSError("no local mic")),
    )
    owner = object()
    fired = threading.Event()

    def _on_wake():
        fired.set()

    ww.start_listening(_on_wake, owner=owner, config={}, external_audio=True)
    assert ww.is_listening() is True
    info = ww.detector_frame_info()
    fl = int(info["frame_length"])
    # Non-silent frame so silence flag does not dominate
    pcm = (np.ones(fl, dtype=np.int16) * 5000).tobytes()
    assert ww.feed_audio(owner=owner, pcm_int16=pcm) is True
    assert fired.wait(2.0)
    assert ww.stop_listening(owner=owner) is True


def test_feed_audio_rejects_wrong_owner(monkeypatch, tmp_path):
    monkeypatch.setattr(ww, "_build_engine", lambda cfg: _FakeEngine(fire=False))
    monkeypatch.setattr(ww, "_lock_path", lambda: tmp_path / "wake.lock")
    owner = object()
    ww.start_listening(lambda: None, owner=owner, config={}, external_audio=True)
    assert ww.feed_audio(owner=object(), pcm_int16=b"\x00\x00") is False
    assert ww.stop_listening(owner=owner) is True


class _BrokenEngine(_FakeEngine):
    def process(self, frame):
        raise RuntimeError("TfLiteTensorCopyToBuffer failed")


def test_a_failing_engine_warns_once_and_is_reported_while_listening(monkeypatch, tmp_path, caplog):
    """Regression (#127034): engine exceptions were logged at DEBUG, so an engine failing on every
    frame looked like a silent room while status said LISTENING."""
    monkeypatch.setattr(ww, "_build_engine", lambda cfg: _BrokenEngine(fire=False))
    monkeypatch.setattr(ww, "_lock_path", lambda: tmp_path / "wake.lock")
    owner = object()
    caplog.set_level("WARNING", logger=ww.logger.name)
    ww.start_listening(lambda: None, owner=owner, config={}, external_audio=True)
    try:
        detector = ww._current_detector()
        for _ in range(20):
            detector._audio_q.put(_Frame([16, 16, 16, 16]))
        # Every fed frame scored (and failed): the queue drains, and the error stays put.
        wait_until(lambda: detector._audio_q.empty() and ww.engine_error(), timeout=5,
                   what="the engine scoring the fed frames")
        assert ww.engine_error() == "RuntimeError: TfLiteTensorCopyToBuffer failed"
        warned = [r for r in caplog.records if "engine error" in r.getMessage()]
        assert len(warned) == 1 and warned[0].levelname == "WARNING"
    finally:
        ww.stop_listening(owner=owner)
    assert ww.engine_error() == ""


def test_client_capture_quiet_room_is_not_a_silent_mic():
    """Client capture sends nothing in a quiet room (and its own watchdog judges a dead mic), so
    missing or near-zero client frames must not flag audio_silent: `/wake status` printed
    "Audio: silent" and a mic-permission hint for a healthy quiet room."""
    det = ww.WakeWordDetector(_FakeEngine(fire=False), lambda: None, external_audio=True)
    for frame in (None, None, _Frame([0, 0, 0, 0]), None):
        det._note_silence(frame, 1)  # each one alone would trip a local mic's alert
    assert det.audio_silent is False

    local = ww.WakeWordDetector(_FakeEngine(fire=False), lambda: None)
    local._note_silence(_Frame([0, 0, 0, 0]), 1)
    assert local.audio_silent is True  # a local mic still gets the backend's dead-mic check
