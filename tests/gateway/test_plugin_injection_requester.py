"""Requester identity propagation for plugin-triggered gateway turns."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hermes_state_runtime import list_session_admissions
from hermes_cli.plugins import PluginContext
from tests.gateway.test_automation_notification_category import _SOURCE, _native_owner


@pytest.mark.parametrize(
    ("requester_user_id", "expected_kwargs"),
    [
        (None, {}),
        (" 42 ", {"requester_user_id": "42"}),
    ],
)
def test_plugin_context_forwards_only_nonempty_requester_for_keyed_gateway_injection(
    requester_user_id, expected_kwargs,
):
    manager = SimpleNamespace(
        _cli_ref=None,
        has_gateway_message_injector=True,
        has_tui_message_injector=False,
        home_path=None,
        inject_gateway_message=MagicMock(return_value=True),
    )
    ctx = SimpleNamespace(
        _manager=manager,
        plugin_id="notify-plugin",
        _gateway_injection_allowed=lambda: True,
    )

    kwargs = {"session_key": "agent:main:telegram:group:42"}
    if requester_user_id is not None:
        kwargs["requester_user_id"] = requester_user_id
    assert PluginContext.inject_message(ctx, "plugin notice", **kwargs)
    manager.inject_gateway_message.assert_called_once_with(
        session_key="agent:main:telegram:group:42",
        plugin_home=None,
        content="plugin notice",
        plugin_id="notify-plugin",
        **expected_kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requester_user_id", "expected"),
    [(" 42 ", "42"), ("", None), ("   ", None), (None, None)],
)
async def test_scheduler_passes_only_nonempty_requester_to_automation_metadata(
    tmp_path, monkeypatch, requester_user_id, expected,
):
    runner, authority, _adapter, _source, metadata = await _native_owner(
        tmp_path, monkeypatch, "human-1"
    )
    runner._gateway_loop = asyncio.get_running_loop()
    runner._plugin_injection_context = None
    runner._running = True
    runner._draining = False
    runner._background_tasks = set()
    authority.admit_automation = AsyncMock(return_value=object())
    try:
        assert runner._schedule_plugin_message_injection(
            session_key=metadata["gateway_session_key"],
            content="plugin notice",
            plugin_id="notify-plugin",
            requester_user_id=requester_user_id,
        )
        task = next(iter(runner._background_tasks))
        await task

        event = authority.admit_automation.await_args.args[1]
        if expected is None:
            assert "requester_user_id" not in event.metadata
        else:
            assert event.metadata["requester_user_id"] == expected
    finally:
        authority.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requester_user_id", "accepted"),
    [("42", True), (None, False), ("7", False)],
)
async def test_shared_group_reset_borrows_predecessor_only_for_requester(
    tmp_path, monkeypatch, requester_user_id, accepted,
):
    fields = {**_SOURCE, "chat_type": "group", "thread_id": None}
    runner, authority, _adapter, _source, metadata = await _native_owner(
        tmp_path,
        monkeypatch,
        "human-1",
        fields,
        group_sessions_per_user=False,
    )
    runner._running = True
    runner._draining = False
    try:
        fresh = runner.session_store.reset_session(metadata["gateway_session_key"])
        assert fresh is not None

        result = await runner._dispatch_plugin_message_injection(
            session_key=metadata["gateway_session_key"],
            content="plugin notice",
            plugin_id="notify-plugin",
            requester_user_id=requester_user_id,
        )

        assert result is accepted
        rows = list_session_admissions(
            authority.db,
            session_id=authority.logical_owner(fresh.session_id),
            pending_only=False,
        )
        assert len(rows) == (1 if accepted else 0)
    finally:
        authority.db.close()
