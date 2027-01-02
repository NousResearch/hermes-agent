"""Desktop/TUI first-contact profile-build onboarding via tui_gateway (#82750).

The messaging gateway stages the consent-gated profile-build offer on the
install's very first message (gateway/run_turn.py ``_hmwa_first_contact_notes``);
the TUI/Desktop surface must do the same through
``_stage_first_contact_onboarding_note`` in the prompt turn.
"""

from __future__ import annotations

import threading
import types

import pytest

from agent.onboarding import PROFILE_BUILD_FLAG, profile_build_directive
from hermes_yaml import safe_dump, safe_load
from tui_gateway import server


def _session(agent, history=None):
    return {
        "agent": agent,
        "session_key": "session-key",
        "history": list(history or []),
        "history_lock": threading.Lock(),
    }


@pytest.fixture()
def onboarding_home(monkeypatch, tmp_path):
    """A HERMES_HOME whose config.yaml offers profile builds (the default mode)."""
    (tmp_path / "config.yaml").write_text(
        safe_dump({"onboarding": {"profile_build": "ask"}})
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _stage(session, agent, history_empty):
    server._stage_first_contact_onboarding_note(session, agent, history_empty)


def test_stages_profile_build_directive_on_first_contact(monkeypatch, onboarding_home):
    """Fresh install + empty history: the opt-in directive is staged on the agent
    and the offered flag is persisted before the turn runs."""
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: False)

    agent = types.SimpleNamespace()
    _stage(_session(agent), agent, history_empty=True)

    assert agent._gateway_turn_context_notes == profile_build_directive().strip()
    loaded = safe_load((onboarding_home / "config.yaml").read_text())
    assert loaded["onboarding"]["seen"][PROFILE_BUILD_FLAG] is True


def test_skips_first_contact_when_prior_sessions_exist(monkeypatch, onboarding_home):
    """An install that already holds conversations must not re-offer; nothing is
    staged and the config is untouched."""
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: True)

    agent = types.SimpleNamespace()
    _stage(_session(agent), agent, history_empty=True)

    assert getattr(agent, "_gateway_turn_context_notes", "") == ""
    loaded = safe_load((onboarding_home / "config.yaml").read_text())
    assert "seen" not in loaded.get("onboarding", {})


def test_skips_first_contact_when_history_not_empty(monkeypatch, onboarding_home):
    """A continuing conversation (history present) is not first contact."""
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: False)

    agent = types.SimpleNamespace()
    _stage(
        _session(agent, history=[{"role": "user", "content": "prior"}]),
        agent,
        history_empty=False,
    )

    assert getattr(agent, "_gateway_turn_context_notes", "") == ""


def test_skips_when_offer_already_latched(monkeypatch, onboarding_home):
    """``onboarding.seen.profile_build_offered`` set: the plain intro rides
    instead of the directive, exactly as the gateway path behaves."""
    (onboarding_home / "config.yaml").write_text(
        safe_dump(
            {"onboarding": {"profile_build": "ask", "seen": {PROFILE_BUILD_FLAG: True}}}
        )
    )
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: False)

    agent = types.SimpleNamespace()
    _stage(_session(agent), agent, history_empty=True)

    from agent.onboarding import PLAIN_INTRO_NOTE

    assert agent._gateway_turn_context_notes == PLAIN_INTRO_NOTE.strip()


@pytest.mark.parametrize(
    ("extra", "has_help"),
    [
        ({"voice_turn": True}, False),
        ({"client_surface": "voice-live"}, False),
        ({"voice_turn": False, "client_surface": ""}, True),
        ({"voice_turn": False, "client_surface": "hud"}, True),
    ],
    ids=["voice-turn", "voice-live-surface", "typed", "typed-hud"],
)
@pytest.mark.parametrize("latched", [False, True], ids=["directive", "plain-intro"])
def test_spoken_first_contact_omits_help(monkeypatch, onboarding_home, extra, has_help, latched):
    """A spoken first message (voice conversation or live-voice delegation) gets
    a note without the /help mention; a typed first message keeps it."""
    if latched:
        (onboarding_home / "config.yaml").write_text(
            safe_dump(
                {"onboarding": {"profile_build": "ask", "seen": {PROFILE_BUILD_FLAG: True}}}
            )
        )
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: False)

    agent = types.SimpleNamespace()
    _stage({**_session(agent), **extra}, agent, history_empty=True)

    note = agent._gateway_turn_context_notes
    assert note.startswith("[System note: This is the user's very first message ever.")
    assert ("/help" in note) is has_help
    if not latched:
        assert note == profile_build_directive(slash_commands=has_help).strip()


def test_installs_prior_sessions_probe_counts_the_install(monkeypatch):
    """The DB probe is real: a state.db holding two rows means prior sessions,
    one row (the persisted current session) means a fresh install."""
    calls = {}

    class _Sessions:
        def __init__(self, n):
            self._n = n

        def count_at_least(self, minimum):
            calls["minimum"] = minimum
            return self._n >= minimum

    class _Ctx:
        def __init__(self, db):
            self._db = db

        def __enter__(self):
            return self._db

        def __exit__(self, *exc):
            return False

    fresh = _session(types.SimpleNamespace())
    monkeypatch.setattr(server, "_session_db", lambda _s: _Ctx(object()))
    monkeypatch.setattr(server, "_persistence_for", lambda _db: _Ctx(types.SimpleNamespace(sessions=_Sessions(1))))
    assert server._install_has_prior_sessions(fresh) is False
    assert calls["minimum"] == 2

    monkeypatch.setattr(server, "_persistence_for", lambda _db: _Ctx(types.SimpleNamespace(sessions=_Sessions(2))))
    assert server._install_has_prior_sessions(fresh) is True


class _StopAfterFirstContact(Exception):
    pass


@pytest.mark.parametrize(("voice_turn", "has_help"), [(True, False), (False, True)], ids=["spoken", "typed"])
def test_turn_admission_reads_voice_turn_before_it_is_popped(monkeypatch, onboarding_home, voice_turn, has_help):
    """Through real turn admission: the first-contact note is staged while the submit's
    ``voice_turn`` is still on the session (``_prepare_turn_input`` pops it later)."""
    monkeypatch.setattr(server, "_hermes_home", onboarding_home)
    for cache in ("_cfg_cache", "_cfg_sig", "_cfg_path"):
        monkeypatch.setattr(server, cache, None)
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: False)
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: [])
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    for name in ("_apply_pending_model_switch", "_sync_agent_model_with_config", "_sync_agent_compression_with_config",
                 "_sync_agent_fallback_with_config", "_sync_bot_capabilities"):
        monkeypatch.setattr(server, name, lambda sid, session: None)
    monkeypatch.setattr(server, "_adopt_out_of_band_turns", lambda session: None)

    def stop(*args):
        raise _StopAfterFirstContact()
    monkeypatch.setattr(server, "_stage_onboarding_turn_note", stop)

    agent = types.SimpleNamespace(platform="desktop")
    session = {**_session(agent), "voice_turn": voice_turn, "client_surface": ""}
    st = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    try:
        with pytest.raises(_StopAfterFirstContact):
            server._prepare_turn_input("sid", session, st, "hello", [])
    finally:
        server._release_turn_scopes("sid", session, st)
    assert ("/help" in agent._gateway_turn_context_notes) is has_help


def test_spoken_first_contact_consumes_the_one_time_offer(monkeypatch, onboarding_home):
    """The spoken variant of the offer latches the same flag: a later typed first
    message (e.g. a second fresh chat) gets the plain intro, not a second offer."""
    monkeypatch.setattr(server, "_install_has_prior_sessions", lambda _s: False)

    spoken = types.SimpleNamespace()
    _stage({**_session(spoken), "voice_turn": True}, spoken, history_empty=True)
    assert spoken._gateway_turn_context_notes == profile_build_directive(slash_commands=False).strip()
    loaded = safe_load((onboarding_home / "config.yaml").read_text())
    assert loaded["onboarding"]["seen"][PROFILE_BUILD_FLAG] is True

    typed = types.SimpleNamespace()
    _stage({**_session(typed), "voice_turn": False, "client_surface": ""}, typed, history_empty=True)
    from agent.onboarding import PLAIN_INTRO_NOTE
    assert typed._gateway_turn_context_notes == PLAIN_INTRO_NOTE.strip()
