"""A turn lost across an owner restart is a gateway verdict, and the operator is told how to clear it.

``unknown_execution`` is minted by the CLI's own pump (a prompt fenced behind a lost turn), so no
provider call failed: clients must offer the /discard recovery, not "Switch provider". The owner's
pause warning is the operator's only in-log cue, so it names the command that clears the pause.
"""
from types import SimpleNamespace

from agent.error_surface import LAYER_GATEWAY, build_error_surface_from_result
from agent.turn_failure_copy import SITE_FAILURE_CODES
from gateway.session_ingress import discard_command


def test_a_lost_turn_surfaces_on_the_gateway_layer():
    surface = build_error_surface_from_result(
        {"failed": True, "failure_reason": "unknown_execution", "error": "Your message was not run."})
    assert surface is not None and surface["layer"] == LAYER_GATEWAY, surface
    assert "unknown_execution" in SITE_FAILURE_CODES


def test_the_pause_warning_names_the_discard_command_for_this_profile():
    session_id = "20261203_abcdef"
    assert discard_command(SimpleNamespace(profile_id=None), session_id) == f"hermes sessions discard {session_id}"
    assert discard_command(SimpleNamespace(profile_id="default"), session_id) == f"hermes sessions discard {session_id}"
    named = discard_command(SimpleNamespace(profile_id="/home/op/.hermes/profiles/work"), session_id)
    assert named == f"hermes -p work sessions discard {session_id}"
