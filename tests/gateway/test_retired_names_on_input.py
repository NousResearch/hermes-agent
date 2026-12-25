"""A retired slash name typed through an adapter's own input normalizer (Slack ``/hermes <cmd>``,
Slack and Matrix ``!cmd``) stays a command, so the gateway answers its rename notice; read as chat it
would reach the model."""

import pytest

from tests.gateway.test_slack import _slack_mod  # installs the Slack SDK mock first


@pytest.mark.parametrize("payload, text", [
    ({"command": "/hermes", "text": "topup"}, "/topup"),
    ({"command": "/hermes", "text": "commands 2"}, "/commands 2"),
    ({"command": "/hermes", "text": "billing topup"}, "/billing topup"),
])
def test_slack_hermes_parent_keeps_a_retired_name_a_command(payload, text):
    from plugins.platforms.slack.adapter_slash_payload import slash_command_text
    assert slash_command_text(payload) == text


@pytest.mark.asyncio
async def test_slack_bang_retired_name_is_a_command():
    assert await _slack_mod._rewrite_known_bang_command("!topup") == "/topup"
    assert await _slack_mod._rewrite_known_bang_command("!commands 2") == "/commands 2"
    assert await _slack_mod._rewrite_known_bang_command("!wow nice") == "!wow nice"


def test_matrix_bang_retired_name_is_a_command():
    from plugins.platforms.matrix.adapter import _normalize_matrix_bang_command
    assert _normalize_matrix_bang_command("!commands 2") == "/commands 2"
    assert _normalize_matrix_bang_command("!topup") == "/topup"
    assert _normalize_matrix_bang_command("!wow nice") == "!wow nice"


def test_relayed_slack_hermes_parent_keeps_a_retired_name_a_command():
    from gateway.platforms.event import MessageType
    from gateway.relay.ws_transport import _normalize_slack_parent_command
    assert _normalize_slack_parent_command("/hermes topup", MessageType.TEXT) == ("/topup", MessageType.COMMAND)
