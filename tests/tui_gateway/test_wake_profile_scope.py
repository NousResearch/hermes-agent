"""The wake-word RPCs run in the profile they are asked for (#143671).

One backend can serve several profiles; an unscoped handler read the launch profile's speech
setup and config, so a correctly configured served profile was refused as missing STT/TTS.
"""

import pytest

from hermes_constants import get_hermes_home


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A process launched on ``launch`` that also serves profile ``b``."""
    from tui_gateway import server
    launch, worker = tmp_path / "launch", tmp_path / "profiles" / "b"
    launch.mkdir()
    worker.mkdir(parents=True)
    monkeypatch.setattr(server, "_hermes_home", launch)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(server, "_profile_home", lambda name: worker if name == "b" else None)
    return launch, worker


def _call(method: str, **params) -> dict:
    from tui_gateway import server
    return server.handle_request({"id": method, "method": method, "params": params})


def test_wake_readiness_is_the_served_profiles(served, monkeypatch):
    """Speech is configured in ``b`` only: ``b`` is ready, the launch profile is not."""
    from speech.wake_word import listener
    _launch, worker = served

    def requirements(cfg):
        ready = get_hermes_home() == worker
        return {"available": ready, "phrase": "hey hermes", "provider": "openwakeword", "capture": "client",
                "hint": "" if ready else "Wake word needs speech-to-text and text-to-speech configured"}
    monkeypatch.setattr(listener, "check_wake_word_requirements", requirements)
    monkeypatch.setattr(listener, "load_wake_word_config", lambda: {"enabled": True})
    monkeypatch.setattr(listener, "get_input_device_status", lambda _cfg=None: {"selector": "client"})

    scoped = _call("wake.status", surface="gui", client_capture=True, profile="b")["result"]
    launch = _call("wake.status", surface="gui", client_capture=True)["result"]
    refused = _call("wake.start", surface="gui", client_capture=True)["result"]

    assert (scoped["available"], scoped["hint"]) == (True, "")
    assert launch["available"] is False
    assert refused == {"started": False, "reason": "unavailable", "capture": "client",
                       "hint": "Wake word needs speech-to-text and text-to-speech configured"}


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("launch, target, expected", [
    ("home-manager", "nixos", 0o660), ("true", "home-manager", 0o600),
    ("", "home-manager", 0o600), ("true", "nixos", 0o660), ("true", None, 0o600),
])
def test_wake_stop_config_mode(tmp_path, monkeypatch, launch, target, expected):
    from speech.wake_word import listener
    from tui_gateway import server
    root = tmp_path / ".hermes"
    named = root / "profiles" / "personal"
    named.mkdir(parents=True)
    home, worker, profile = (named, root, "default") if target == "nixos" else (root, named, "personal")
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED", launch)
    (home / ".managed").write_text(launch or "home-manager")
    monkeypatch.setattr(listener, "load_wake_word_config", lambda: {"enabled": True})
    if target is not None:
        (worker / ".managed").write_text(target)
    path = worker / "config.yaml"
    path.write_text("wake_word:\n  enabled: true\n")
    path.chmod(0o660)

    assert server._profile_home(profile) == worker
    resp = _call("wake.stop", persist=True, profile=profile)["result"]

    assert resp["disabled_persisted"] is True
    assert "enabled: false" in path.read_text()
    assert path.stat().st_mode & 0o777 == expected


def test_wake_stop_persists_off_into_the_served_profiles_config(served, monkeypatch):
    from speech.wake_word import listener
    launch, worker = served
    monkeypatch.setattr(listener, "load_wake_word_config", lambda: {"enabled": True})

    resp = _call("wake.stop", persist=True, profile="b")["result"]

    assert resp["disabled_persisted"] is True
    assert "enabled: false" in (worker / "config.yaml").read_text()
    assert not (launch / "config.yaml").exists()


@pytest.mark.parametrize(("method", "listener_fn", "params"), [
    ("wake.pause", "pause_listening", {}),
    ("wake.resume", "resume_listening", {}),
    ("wake.feed", "feed_audio", {"pcm": "AAAA", "sample_rate": 16000}),
])
def test_owner_gated_wake_rpcs_run_in_the_served_profile(served, monkeypatch, method, listener_fn, params):
    from speech.wake_word import listener
    _launch, worker = served
    seen = []

    def record(**_kwargs):
        seen.append(get_hermes_home())
        return True
    monkeypatch.setattr(listener, listener_fn, record)

    _call(method, profile="b", **params)

    assert seen == [worker]
