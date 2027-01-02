"""Desktop/TUI sessions must adopt a ``fallback_providers`` chain added after the chat was opened.

Regression for #95066: ``_make_agent`` read the chain once, so a session born before ``hermes fallback
add`` kept an empty ``_fallback_chain`` forever and a Codex ``usage_limit_reached`` 429 ended in a
provider error instead of switching to the configured fallback.

Both tests drive ``_prepare_turn_input`` (turn admission, the production entry) up to the sync's
successor so the wiring — not just the helper — is pinned.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hermes_time import deadline_clock
from approval import context as approval_context
from tui_gateway import server

FALLBACK = [{"provider": "xai-oauth", "model": "grok-4.6"}]


class _StopAfterSync(Exception):
    pass


def _session(chain=None):
    agent = SimpleNamespace(
        _fallback_chain=list(chain or []), _fallback_model=(chain or [None])[0], _fallback_index=0,
        _fallback_activated=False, _rate_limited_until=0, _unavailable_fallback_keys=set(),
    )
    return {"agent": agent, "session_key": "session-95066"}, agent


def _admit_turn(monkeypatch, tmp_path, session, config_text: str) -> None:
    """Run turn admission against ``config_text`` as the live config.yaml; stop right after the sync."""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(config_text, encoding="utf-8")
    monkeypatch.setattr(server, "_active_config_path", lambda: cfg_path)
    monkeypatch.setattr(server, "_profile_runtime_scope_tokens", lambda profile_home: None)
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: [])
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    for name in ("_apply_pending_model_switch", "_sync_agent_model_with_config", "_sync_agent_compression_with_config"):
        monkeypatch.setattr(server, name, lambda sid, session: None)

    def stop(sid, session):
        raise _StopAfterSync()

    monkeypatch.setattr(server, "_sync_bot_capabilities", stop)
    st = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    # Admission binds the approval session key on THIS thread; production unwinds it in run_body's
    # finally, so run that same release or the key outlives the test and every later approval or
    # human-input hook in the process reads "session-95066".
    try:
        with pytest.raises(_StopAfterSync):
            server._prepare_turn_input("sid", session, st, "hello", [])
    finally:
        server._release_turn_scopes("sid", session, st)
    assert approval_context.get_current_session_key(default="") == ""


def test_chain_added_after_open_reaches_the_live_agent_at_turn_admission(monkeypatch, tmp_path):
    session, agent = _session()

    _admit_turn(monkeypatch, tmp_path, session,
                "fallback_providers:\n  - provider: xai-oauth\n    model: grok-4.6\n")

    assert agent._fallback_chain == FALLBACK
    assert agent._fallback_model == FALLBACK[0]
    assert agent._fallback_index == 0


def test_torn_config_keeps_the_last_known_good_chain_but_removal_still_applies(monkeypatch, tmp_path):
    session, agent = _session(FALLBACK)

    # Torn mid-edit write: an unparsable config.yaml must NOT read as "chain removed".
    _admit_turn(monkeypatch, tmp_path, session, "fallback_providers: [\n  - provider: {{{\n")
    assert agent._fallback_chain == FALLBACK
    assert agent._fallback_model == FALLBACK[0]

    # Control: a valid config with the chain removed clears it on the next turn.
    _admit_turn(monkeypatch, tmp_path, session, "model:\n  provider: openai\n")
    assert agent._fallback_chain == []
    assert agent._fallback_model is None

    # While a cooldown holds the agent on an activated fallback, the sync leaves the chain alone.
    agent._fallback_chain, agent._fallback_activated = list(FALLBACK), True
    agent._rate_limited_until = deadline_clock() + 600
    _admit_turn(monkeypatch, tmp_path, session, "model:\n  provider: openai\n")
    assert agent._fallback_chain == FALLBACK


def test_open_chat_sends_an_edited_pareto_floor_and_keeps_it_through_a_broken_config(monkeypatch, tmp_path):
    """``openrouter.min_coding_score`` decides the price tier of ``openrouter/pareto-code``: an edit reaches the
    chat's next turn on the same agent, so its cached prompt stays."""
    session, agent = _session()
    for text, floor in (("openrouter: {min_coding_score: 0.0}", 0.0), ("openrouter: {min_coding_score: 0.8}", 0.8),
                        ("openrouter: [", 0.8), ("{}", None)):
        _admit_turn(monkeypatch, tmp_path, session, text)
        assert agent.openrouter_min_coding_score == floor and session["agent"] is agent


def test_a_local_sessions_side_agents_use_the_current_pareto_floor(monkeypatch, tmp_path):
    """``/bg`` and the cold review of a chat opened at 0.3 build a fresh agent from the config it was opened with."""
    from gateway.session_execution import coding_score_floor
    opened_with, policy = {"openrouter": {"min_coding_score": 0.3}}, SimpleNamespace(ignore_user_config=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for text, floor in (("openrouter: {min_coding_score: 0.8}", 0.8), ("{}", None), ("openrouter: [", 0.3)):
        (tmp_path / "config.yaml").write_text(text)
        assert coding_score_floor(None, opened_with, policy) == floor
    assert coding_score_floor(None, opened_with, SimpleNamespace(ignore_user_config=True)) == 0.3
