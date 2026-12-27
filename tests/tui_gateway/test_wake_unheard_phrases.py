"""A wake phrase the keyword model cannot spell is reported where the user sees wake state."""

import types
from contextlib import suppress

import pytest

from speech.wake_word import listener as wake_word
from speech.wake_word.phrases import NoHearablePhrase, UnheardPhrase
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport


class _DeafToJose:
    """An armed engine that dropped Hermes's "hey josé": the model has no piece for É."""

    frame_length = 1280
    last_match = None
    unheard = (UnheardPhrase("hey josé", "default", "cannot_spell"),
               UnheardPhrase("hey team", "b", "taken_by", "a"))

    def process(self, frame) -> bool:
        return False

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


def _call(method: str, transport) -> dict:
    token = bind_transport(transport)
    try:
        return server.handle_request({"id": method, "method": method,
                                      "params": {"surface": "gui", "client_capture": True}})["result"]
    finally:
        reset_transport(token)


def _ready(monkeypatch):
    monkeypatch.setattr(wake_word, "load_wake_word_config", lambda: {
        "enabled": True, "phrase": "hey worker", "surface": "auto", "capture": "client",
        "start_new_session": True})
    monkeypatch.setattr(wake_word, "check_wake_word_requirements", lambda _cfg: {
        "available": True, "phrase": "hey worker", "provider": "sherpa", "hint": "", "capture": "client"})


def test_wake_start_and_status_name_the_phrases_nobody_will_hear(monkeypatch):
    _ready(monkeypatch)
    monkeypatch.setattr(wake_word, "_build_engine", lambda _cfg: _DeafToJose())
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    server._wake_owner_transport, server._wake_owner_surface = None, ""
    try:
        started = _call("wake.start", transport)
        status = _call("wake.status", transport)
    finally:
        wake_word.stop_listening(owner=transport)
        server._wake_owner_transport, server._wake_owner_surface = None, ""

    dropped = [{"phrase": "hey josé", "profile": "default", "reason": "cannot_spell"},
               {"phrase": "hey team", "profile": "b", "reason": "taken_by", "taken_by": "a"}]
    assert started["started"] is True
    assert started["unheard"] == dropped
    assert status["listening"] is True
    assert status["unheard"] == dropped


def test_a_listener_that_can_hear_no_phrase_refuses_with_the_list(monkeypatch):
    _ready(monkeypatch)
    unheard = (UnheardPhrase("hey josé", "default", "cannot_spell"),)

    def deaf(_cfg):
        raise NoHearablePhrase(unheard)

    monkeypatch.setattr(wake_word, "_build_engine", deaf)
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    server._wake_owner_transport, server._wake_owner_surface = None, ""
    try:
        started = _call("wake.start", transport)
    finally:
        server._wake_owner_transport, server._wake_owner_surface = None, ""

    assert started == {"started": False, "reason": "unheard",
                       "unheard": [{"phrase": "hey josé", "profile": "default", "reason": "cannot_spell"}]}


def _deaf(_cfg):
    raise NoHearablePhrase((UnheardPhrase("hey josé", "default", "cannot_spell"),))


def _broken(_cfg):
    raise RuntimeError("engine exploded")


def _missing_model(_cfg):
    raise ValueError("Wake word model '/gone/hey.tflite' was not found.")


def _in_use(*_args, **_kwargs):
    raise wake_word.WakeWordInUse("another surface owns the mic")


# (name, wake_word.surface in config, engine, start_listening override)
_REFUSALS = [
    ("unheard", "auto", _deaf, None),
    ("disabled_for_surface", "tui", _deaf, None),
    ("misconfigured", "auto", _missing_model, None),
    ("failed", "auto", _broken, None),
    ("owned", "auto", _deaf, _in_use),
]


def _click(monkeypatch, *, surface: str, engine, start=None, persist_if=None) -> dict:
    """An explicit gesture (persist: true) from the GUI on a profile whose config has wake off."""
    monkeypatch.setattr(wake_word, "load_wake_word_config", lambda: {
        "enabled": False, "phrase": "hey worker", "surface": surface, "capture": "client",
        "start_new_session": True})
    monkeypatch.setattr(wake_word, "check_wake_word_requirements", lambda _cfg: {
        "available": True, "phrase": "hey worker", "provider": "sherpa", "hint": "", "capture": "client"})
    monkeypatch.setattr(wake_word, "_build_engine", engine)
    if start is not None:
        monkeypatch.setattr(wake_word, "start_listening", start)
    transport = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)
    server._wake_owner_transport, server._wake_owner_surface = None, ""
    token = bind_transport(transport)
    try:
        params = {"surface": "gui", "persist": True}
        if persist_if is not None:
            params["persist_if"] = persist_if
        return server.handle_request({"id": "click", "method": "wake.start", "params": params})
    finally:
        reset_transport(token)
        with suppress(Exception):
            wake_word.stop_listening(owner=transport)
        server._wake_owner_transport, server._wake_owner_surface = None, ""


@pytest.mark.parametrize("existing", ["wake_word:\n  phrase: hey worker\n", "wake_word:\n  enabled: false\n", None])
@pytest.mark.parametrize(("name", "surface", "engine", "start"), _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_a_gesture_that_does_not_arm_writes_nothing(monkeypatch, existing, name, surface, engine, start):
    # Nothing is persisted before the listener runs, so a refusal or failure leaves the file
    # byte-identical, and a profile with no config file still has none.
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.unlink(missing_ok=True)
    if existing is not None:
        config_path.write_text(existing, encoding="utf-8")

    reply = _click(monkeypatch, surface=surface, engine=engine, start=start)

    result = reply.get("result") or {}
    assert result.get("started") is not True
    assert name == "failed" or result.get("reason") == name
    assert name != "misconfigured" or "/gone/hey.tflite" in result["hint"]
    if existing is None:
        assert not config_path.exists()
    else:
        assert config_path.read_text(encoding="utf-8") == existing


def test_an_enabled_value_another_surface_writes_meanwhile_survives_a_failed_gesture(monkeypatch):
    # /wake on from the TUI lands while the GUI click's engine is still building.
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text("wake_word:\n  phrase: hey worker\n", encoding="utf-8")

    def deaf_after_tui_turned_it_on(cfg):
        from cli import save_config_value
        save_config_value("wake_word.enabled", True)
        _deaf(cfg)

    _click(monkeypatch, surface="auto", engine=deaf_after_tui_turned_it_on)

    assert read_user_config_raw(config_path)["wake_word"]["enabled"] is True


def test_a_gesture_that_arms_persists_enabled(monkeypatch):
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text("wake_word:\n  phrase: hey worker\n", encoding="utf-8")

    result = _click(monkeypatch, surface="auto", engine=lambda _cfg: _DeafToJose())["result"]

    assert result["started"] is True and result["enabled_persisted"] is True
    assert read_user_config_raw(config_path)["wake_word"]["enabled"] is True


def test_an_off_written_elsewhere_while_arming_wins_and_stops_the_listener(monkeypatch):
    # /wake off from the TUI lands while the GUI click's engine builds: the later intent (off)
    # wins. The post-start write must not overwrite it, and the listener it armed must stop.
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text("wake_word:\n  phrase: hey worker\n", encoding="utf-8")

    def engine_while_tui_turns_it_off(_cfg):
        from cli import save_config_value
        save_config_value("wake_word.enabled", False)
        return _DeafToJose()

    result = _click(monkeypatch, surface="auto", engine=engine_while_tui_turns_it_off)["result"]

    assert result == {"started": False, "reason": "disabled_elsewhere"}
    assert read_user_config_raw(config_path)["wake_word"]["enabled"] is False
    assert not wake_word.is_listening()


def test_a_listener_that_started_but_could_not_save_says_why(monkeypatch):
    # Not the same as "already enabled": the reply carries the write error so the switch can say
    # it is on for now only.
    import hermes_cli.config_backend as backend
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text("wake_word:\n  phrase: hey worker\n", encoding="utf-8")

    def read_only(*_args, **_kwargs):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(backend, "write_config_key", read_only)

    result = _click(monkeypatch, surface="auto", engine=lambda _cfg: _DeafToJose())["result"]

    assert result["started"] is True
    assert result["enabled_persisted"] is False
    assert result["persist_error"] == "read-only file system"
    assert result["persist_if"] == "null"  # the state to retry the save over: unset
    assert "enabled" not in read_user_config_raw(config_path)["wake_word"]


def test_a_retried_save_only_writes_over_the_state_it_was_refused_on(monkeypatch):
    # The first enable could not be saved over an unset key ("null"). Meanwhile another surface
    # wrote enabled: false. The retry must neither arm nor write: that off is the latest choice.
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text("wake_word:\n  enabled: false\n", encoding="utf-8")

    result = _click(monkeypatch, surface="auto", engine=lambda _cfg: _DeafToJose(), persist_if="null")["result"]

    assert result == {"started": False, "reason": "disabled_elsewhere"}
    assert config_path.read_text(encoding="utf-8") == "wake_word:\n  enabled: false\n"
    assert not wake_word.is_listening()

    config_path.write_text("wake_word:\n  phrase: hey worker\n", encoding="utf-8")  # still unset: retry may save
    result = _click(monkeypatch, surface="auto", engine=lambda _cfg: _DeafToJose(), persist_if="null")["result"]

    assert result["started"] is True and result["enabled_persisted"] is True


def test_an_unreadable_config_after_start_keeps_the_listener_and_says_so(monkeypatch):
    # The re-read for the compare-and-set fails after the detector already runs: the reply must
    # still be a start (with persist_error), never an error that leaves the listener orphaned.
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text("wake_word:\n  phrase: hey worker\n", encoding="utf-8")
    reads = iter([None])

    def saved_then_unreadable():
        value = next(reads, StopIteration)
        if value is StopIteration:
            raise OSError("config service unavailable")
        return value

    monkeypatch.setattr(server, "_saved_wake_enabled", saved_then_unreadable)

    result = _click(monkeypatch, surface="auto", engine=lambda _cfg: _DeafToJose())["result"]

    assert result["started"] is True
    assert result["persist_error"] == "config service unavailable"
