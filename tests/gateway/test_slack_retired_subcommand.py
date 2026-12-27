"""Slack's ``/hermes heartbeat …`` stays the retired command on input, so the gateway answers its
rename notice instead of handing ``heartbeat status`` to the model as chat."""

import pytest

from tests.gateway.test_slack import _slack_mod  # installs the Slack SDK mock first


@pytest.mark.parametrize("text, command", [
    ("heartbeat status", "/heartbeat status"),
    ("hb", "/hb"),
    ("proactive 10m check", "/proactive 10m check"),
])
def test_hermes_heartbeat_reaches_the_gateway_as_the_retired_command(text, command):
    from gateway.platforms.event import MessageEvent, MessageType
    from hermes_cli.commands import resolve_command, retired_command_notice
    from plugins.platforms.slack.adapter_slash_payload import slash_command_text

    normalized = slash_command_text({"command": "/hermes", "text": text})
    assert normalized == command
    name = MessageEvent(text=normalized, message_type=MessageType.COMMAND).get_command()
    # The inbound dispatch answers an unresolved name with this notice (gateway/run_inbound.py).
    assert resolve_command(name) is None
    assert retired_command_notice(name).startswith(f"`/{name}` is now `/loop")
