"""Local execution refusal and idle gateway routing."""
from unittest.mock import AsyncMock

import pytest

from gateway.session_commands import command_verdict
from hermes_cli.commands import resolve_command
from tests.gateway.test_fallback_command import send
from tests.gateway import test_fallback_command as command_cases

routed = command_cases.routed
manual = command_cases.manual


def test_local_refusal():
    definition = resolve_command("fallback")
    assert definition.gateway_only and definition.busy_policy == "reject"
    assert all(command_verdict("fallback", arg) == "refused" for arg in ("", "on", "off", "status"))


@pytest.mark.asyncio
async def test_curator_still_dispatches(manual, monkeypatch):
    handler = AsyncMock(return_value="curator reached")
    monkeypatch.setattr(manual[0], "_handle_curator_command", handler)
    assert await send(manual, "/curator") == "curator reached"
    handler.assert_awaited_once()
