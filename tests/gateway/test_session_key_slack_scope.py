"""Slack session keys round-trip: the parser must know the workspace slot the builder emits (#141356).

``build_session_key`` inserts the Slack workspace ``scope_id`` between the chat_type and the chat id
(``agent:main:slack:group:<T…>:<C…>``). The parser assumed ``parts[4]`` was always the chat id, so
every Slack key parsed to a chat id of the WORKSPACE and, for DMs and threads, to a thread slot
shifted by one — which is why async-delegation results never reached the chat that asked for them.
"""

from typing import Any

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key, parse_session_key

WORKSPACE = "T0123ABCD"
CHANNEL = "C0456EFGH"
DM = "D0789IJKL"
THREAD = "1700000000.000100"


@pytest.mark.parametrize(
    "source",
    [
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id=WORKSPACE),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="thread", scope_id=WORKSPACE,
                      thread_id=THREAD),
        SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", scope_id=WORKSPACE, thread_id=THREAD),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id=WORKSPACE,
                      user_id="U0123ABCD"),
        # A relay connector's tenant id need not look like a Slack workspace id.
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id="acme-tenant"),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", user_id="U0123ABCD"),
        SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", thread_id=THREAD),
        # A channel thread: the Slack adapter keys it as ``group`` plus the thread's ``thread_ts``.
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id=WORKSPACE,
                      thread_id=THREAD, user_id="U0123ABCD"),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id="acme-tenant",
                      thread_id=THREAD),
        SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="dm", thread_id="42"),
    ],
)
def test_parse_is_the_inverse_of_build(source):
    parsed = parse_session_key(build_session_key(source))
    assert parsed is not None
    assert parsed["platform"] == source.platform.value
    assert parsed["chat_id"] == source.chat_id
    assert parsed.get("scope_id") == source.scope_id
    # Slack thread ids are ``ts``-shaped, never a user id, so a Slack group key round-trips its thread too.
    if source.chat_type in {"dm", "thread"} or source.platform is Platform.SLACK:
        assert parsed.get("thread_id") == source.thread_id


class _LedgerRunner:
    """The runner surface the ledger's delivery entry reads; the group delivery itself is captured.
    No stored origin and nothing cached, so a delivery source comes from the key alone."""

    _ASYNC_GROUP_KEY_FIELDS = GatewayRunner._ASYNC_GROUP_KEY_FIELDS
    _event_route_key = staticmethod(GatewayRunner._event_route_key)
    _enrich_async_delegation_routing = GatewayRunner._enrich_async_delegation_routing
    _build_process_event_source = GatewayRunner._build_process_event_source
    _orphan_sweep_task = None

    class session_store:
        @staticmethod
        def _ensure_loaded():
            raise RuntimeError("store unavailable in this test")

    @staticmethod
    def _get_cached_session_source(session_key):
        return None

    def __init__(self):
        self.delivered: list[list[dict]] = []

    async def _deliver_async_delegation_group(self, group):
        self.delivered.append(group)
        return True


@pytest.mark.asyncio
async def test_threaded_slack_completion_and_auto_resume_route_to_the_thread(monkeypatch):
    """A Slack channel thread (``group`` + ``thread_ts``): the ledger delivery and the auto-resume continue
    both route back to the thread in its workspace, not to the parent channel. A Slack DM thread whose
    completion carries only its session key (#141356) gets its delivery source from that key."""
    import contextlib
    import contextvars

    import persistence_assembly
    from gateway import run_auto_resume
    from gateway.run_notifications_ledger import deliver_async_events

    key = f"agent:main:slack:group:{WORKSPACE}:{CHANNEL}:{THREAD}"
    runner: Any = _LedgerRunner()
    await deliver_async_events(runner, [{"session_key": key, "delegation_id": "d1"}], _pr=None,
                               monotonic=lambda: 0.0)
    [[evt]] = runner.delivered
    assert (evt["chat_type"], evt["chat_id"], evt["scope_id"], evt["thread_id"]) == (
        "group", CHANNEL, WORKSPACE, THREAD)

    routes = []
    monkeypatch.setattr(persistence_assembly, "open_persistence", lambda _scope: contextlib.nullcontext())
    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda: None)
    monkeypatch.setattr(run_auto_resume, "_continue_as_parent",
                        lambda _r, _db, _rec, _unit, route, _msg: routes.append(route) or {"status": "dispatched"})
    unit = {"origin_session": key, "task": {}, "parent_session_id": "parent-1"}
    assert contextvars.copy_context().run(run_auto_resume._start_continue, runner, {}, unit, "go on") is None
    [route] = routes
    assert (route["chat_id"], route["scope_id"], route["thread_id"]) == (CHANNEL, WORKSPACE, THREAD)

    dm_key = f"agent:main:slack:dm:{WORKSPACE}:{DM}:{THREAD}"
    source = runner._build_process_event_source({"session_key": dm_key})
    assert source is not None and source.platform is Platform.SLACK
    assert (source.chat_type, source.chat_id, source.scope_id, source.thread_id) == ("dm", DM, WORKSPACE, THREAD)
