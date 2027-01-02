"""Who may answer a shared-chat exec approval, per ``approvals.approvers`` in config.yaml.

Default (``["*"]``, or the key absent): any admitted member answers, exactly as before.
Opt-in (``[]`` or a list of ids): another member's /approve (or a button click, which runs
the same check) gets "Only <requester> can answer this approval." and the command stays pending.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import hermes_yaml as yaml

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

DEFAULT = "<no approvers key>"


def _runner(extra=None):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="***", extra=extra or {})})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner._running_agents = {}
    runner._background_tasks = set()
    return runner


def _event(text, user_id, user_name):
    # thread_id makes this a shared thread session: everyone in it maps to one session key.
    return MessageEvent(text=text, message_id="m1", source=SessionSource(
        platform=Platform.TELEGRAM, chat_id="-100group", chat_type="group", thread_id="t1",
        user_id=user_id, user_name=user_name))


def write_approvers(approvers):
    """Write the profile's config.yaml as a user would (``DEFAULT`` leaves the key out)."""
    from hermes_constants import get_hermes_home

    approvals = {"mode": "manual", **({} if approvers == DEFAULT else {"approvers": approvers})}
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"approvals": approvals}), encoding="utf-8")


def pending_from(user_id, user_name, session_key, platform="telegram"):
    """Enqueue an approval the way the agent thread does, inside the requester's turn, with its card
    shown whole (the Deny-only mark lifted)."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from approval import gate as approval_mod
    from approval.gateway_wait import _ApprovalEntry

    tokens = set_session_vars(platform=platform, user_id=user_id, user_name=user_name, session_key=session_key)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build"})
    finally:
        clear_session_vars(tokens)
    approval_mod._gateway_queues.setdefault(session_key, []).append(entry)
    approval_mod.restrict_gateway_approval_card_to_deny(session_key, entry.data["request_id"], restricted=False)
    return entry


@pytest.fixture(autouse=True)
def _clean_queues():
    from approval import gate as approval_mod

    approval_mod._gateway_queues.clear()
    yield
    approval_mod._gateway_queues.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(("clicker", "extra", "approvers", "allowed"), [
    ("bob", None, DEFAULT, True),                                 # default: anyone admitted, as before
    ("bob", None, ["*"], True),                                   # the default, spelled out
    ("bob", None, [], False),                                     # opt-in: another member is refused
    ("alice", None, [], True),                                    # opt-in: the requester
    ("bob", None, ["bob"], True),                                 # opt-in: a listed approver
    ("bob", {"group_allow_admin_from": ["bob"]}, [], True),       # opt-in: a platform admin
])
async def test_who_answers_a_shared_chat_approval(clicker, extra, approvers, allowed):
    write_approvers(approvers)
    runner = _runner(extra)
    event = _event("/approve", clicker, clicker.title())
    session_key = runner._session_key_for_source(event.source)
    assert session_key == runner._session_key_for_source(_event("x", "alice", "Alice").source)
    entry = pending_from("alice", "Alice", session_key)

    reply = await runner._handle_approve_command(event)

    assert entry.event.is_set() is allowed
    if not allowed:
        assert reply == "Only Alice can answer this approval."
        assert entry.result is None
        # Left pending: the requester can still answer it.
        await runner._handle_approve_command(_event("/approve", "alice", "Alice"))
        assert entry.event.is_set() and entry.result == "once"


@pytest.mark.asyncio
async def test_queued_approvals_of_two_requesters_do_not_block_each_other():
    """An answer is checked against the entries it selects, never against another requester's queued one."""
    write_approvers([])
    runner = _runner()
    bob_event = _event("/approve", "bob", "Bob")
    session_key = runner._session_key_for_source(bob_event.source)
    bobs = pending_from("bob", "Bob", session_key)
    alices = pending_from("alice", "Alice", session_key)

    # Both wait, so a plain /approve moves nothing and lists them; Alice may not pick Bob's, and someone who
    # may answer neither is refused instead of shown a list.
    assert "2. rm -rf build" in await runner._handle_approve_command(_event("/approve", "alice", "Alice"))
    assert await runner._handle_approve_command(_event("/approve 1", "alice", "Alice")) == "Only Bob can answer this approval."
    assert await runner._handle_approve_command(_event("/approve", "carol", "Carol")) == "Only Bob can answer this approval."
    assert not bobs.event.is_set() and not alices.event.is_set()
    # /approve all covers Alice's entry too, so Bob is refused and neither resolves.
    assert await runner._handle_approve_command(_event("/approve all", "bob", "Bob")) == "Only Alice can answer this approval."
    assert not bobs.event.is_set() and not alices.event.is_set()

    await runner._handle_approve_command(_event("/approve 1", "bob", "Bob"))
    assert bobs.result == "once" and not alices.event.is_set()
    # Bob's entry is gone, Alice's is now the oldest: Bob can no longer answer it, Alice can.
    assert await runner._handle_deny_command(_event("/deny", "bob", "Bob")) == "Only Alice can answer this approval."
    assert not alices.event.is_set()
    await runner._handle_deny_command(_event("/deny", "alice", "Alice"))
    assert alices.result == "deny"
