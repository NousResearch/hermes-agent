"""A fresh interactive CLI admission can request exactly one normal tool round."""

import json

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
