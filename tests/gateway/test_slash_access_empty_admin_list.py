"""``allow_admin_from: []`` is a gated scope with no admin, unlike a scope that never sets the key."""

from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_slash_access_dispatch import _make_event, _make_runner, _make_source


@pytest.mark.asyncio
@pytest.mark.parametrize("admins", [[], [""]], ids=["empty", "blank-entry"])
@pytest.mark.parametrize("chat_type, prefix", [("dm", ""), ("group", "group_")])
async def test_an_explicit_empty_admin_list_leaves_only_the_allowed_commands(chat_type, prefix, admins):
    runner = _make_runner(platform_extra={
        f"{prefix}allow_admin_from": admins, f"{prefix}user_allowed_commands": ["status"]})
    runner._handle_restart_command = AsyncMock(return_value="RESTARTED")
    runner._handle_status_command = AsyncMock(return_value="STATUS")
    src = _make_source(user_id="999", chat_type=chat_type)

    assert "admin-only here" in await runner._handle_message(_make_event("/restart", src))
    assert await runner._handle_message(_make_event("/status", src)) == "STATUS"


@pytest.mark.asyncio
@pytest.mark.parametrize("admins", [{}, {"allow_admin_from": None}], ids=["no-key", "key-without-value"])
async def test_a_scope_without_an_admin_list_stays_ungated(admins):
    runner = _make_runner(platform_extra={**admins, "user_allowed_commands": ["status"]})
    runner._handle_restart_command = AsyncMock(return_value="RESTARTED")
    assert await runner._handle_message(_make_event("/restart", _make_source(user_id="999"))) == "RESTARTED"
