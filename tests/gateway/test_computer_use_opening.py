"""A fresh interactive CLI admission can request exactly one normal tool round."""

import json
from types import SimpleNamespace

import pytest

from gateway.session_cli_turn import admit_cli_turn, cli_turn_scope, computer_prelude
from gateway.session_finite import finite_turn_scope
from gateway.session_policy import LocalSessionPolicy
from persistence.core.errors import AuthorityRefusal


def test_observation_is_explicit_and_bound_to_the_interactive_admission():
    fields = admit_cli_turn({"observe_computer": True})["cli_turn_v1"]
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA, program_schema

    schema = {**COMPUTER_USE_SCHEMA, **program_schema()}
    if "code" not in schema["parameters"]["properties"]:
        pytest.skip("requires quickjs-ng")
    tools = [{"type": "function", "function": schema}]

    def opening(toolsets=("computer_use",), source="cli", history=(), message="admission", catalog=tools):
        request = json.dumps({"toolsets": toolsets} if toolsets else {})
        policy = LocalSessionPolicy(source, "cli", ".", None, ("computer_use",), "{}", request, "{}")
        return list(computer_prelude(message, policy, catalog, history) or ())

    assert not opening()
    assert not admit_cli_turn({"observe_computer": True, "finite": True})
    with cli_turn_scope("admission", fields), finite_turn_scope(False):
        assert opening() == [("", "computer_use", {"action": "program", "code": "shot()", "capture_after": True})]
        assert not opening(toolsets=None)
        assert not opening(toolsets=("computer_use", "file"))
        assert not opening(source="oneshot")
        assert not opening(history=[{"role": "user", "content": "old task"}])
        assert not opening(message="another")
        assert not opening(catalog=[])
        props = {**schema["parameters"]["properties"], "device": {"type": "string"}}
        assert not opening(catalog=[{"function": {**schema, "parameters": {"properties": props}}}])
        assert not opening(catalog=[{"function": COMPUTER_USE_SCHEMA}])
        with finite_turn_scope(True):
            assert not opening()
    with pytest.raises(AuthorityRefusal):
        admit_cli_turn({"observe_computer": "no"})

def test_the_turn_runner_opens_only_an_owned_fresh_chat_and_onboarding_goes_first(tmp_path, monkeypatch):
    """TurnRunner's wiring: an approval-owned fresh admission gets the observation; a turn with no
    approval owner never does; the onboarding chat's scripted opening takes precedence."""
    from agent import onboarding_record
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_policy import _ACTIVE_POLICY
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    from session_rules.onboarding_flow import Facts
    from tests.gateway.test_agent_cache import _make_runner
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA, program_schema

    schema = {**COMPUTER_USE_SCHEMA, **program_schema()}
    if "code" not in schema["parameters"]["properties"]:
        pytest.skip("requires quickjs-ng")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    db.sessions.create(NewSession(session_id="onb", source="cli"))
    onboarding_record.start(db, "onb", Facts(os="linux"), persistence=db)
    tools = [{"type": "function", "function": schema}]

    def opening(owned=True, onboarding=False):
        ctx = SimpleNamespace(session_id="onb", source=None, inbound_message_id="admission")
        turn = TurnRunner(_make_runner(), ctx)
        turn._approval_owner = (SimpleNamespace(sessions={}), "onb", 1) if owned else None
        names = {"computer_use", "setup_beat"} if onboarding else {"computer_use"}
        agent = SimpleNamespace(tools=tools, valid_tool_names=names, _session_db=db, persistence=db,
                                session_id="onb", _gateway_turn_context_notes="")
        return [step[1:] for step in turn._opening_prelude(agent, []) or ()]

    request = json.dumps({"toolsets": ["computer_use"]})
    token = _ACTIVE_POLICY.set(LocalSessionPolicy("cli", "cli", ".", None, ("computer_use",), "{}", request, "{}"))
    try:
        with cli_turn_scope("admission", admit_cli_turn({"observe_computer": True})["cli_turn_v1"]), \
                finite_turn_scope(False):
            assert opening() == [("computer_use", {"action": "program", "code": "shot()", "capture_after": True})]
            assert opening(owned=False) == []
            assert opening(onboarding=True) == [("setup_beat", {"beat": "name"})]
    finally:
        _ACTIVE_POLICY.reset(token)
