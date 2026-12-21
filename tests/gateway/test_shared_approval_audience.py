"""A shared chat with narrowed ``approvals.approvers`` shows who may answer; with the opt-in
``approvals.shared_chat_always: false`` it never writes Always.

Two members (Alice asks, Bob is another member) share one Telegram thread session. The card names
who can answer and Bob's approval is refused. By default Always stays offered and writes the rule;
opted in, an Always answer covers this chat's session only and leaves ``command_allowlist`` untouched.
"""

import asyncio
import concurrent.futures
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import hermes_yaml as yaml

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra={})})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner._running_agents = {}
    runner._background_tasks = set()
    return runner


def _event(text, user_id):
    return MessageEvent(text=text, message_id="m1", source=SessionSource(
        platform=Platform.TELEGRAM, chat_id="-100group", chat_type="group", thread_id="t1",
        user_id=user_id, user_name=user_id.title()))


def _config():
    from hermes_constants import get_hermes_home

    return yaml.safe_load((get_hermes_home() / "config.yaml").read_text(encoding="utf-8")) or {}


def _raise_approval(session_key, results):
    """The agent thread of Alice's turn hits a dangerous command and blocks on the approval."""
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gate import check_all_command_guards
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="telegram", chat_id="-100group", chat_type="group", thread_id="t1",
                              user_id="alice", user_name="Alice", session_key=session_key)
    key = set_current_session_key(session_key)
    try:
        results.append(check_all_command_guards("rm -rf /srv/build", "local"))
    finally:
        reset_current_session_key(key)
        clear_session_vars(tokens)


@pytest.fixture(autouse=True)
def _gateway_env(monkeypatch):
    from approval import gate

    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    gate._gateway_queues.clear()
    gate._session_approved.clear()
    yield
    gate._gateway_queues.clear()
    gate._session_approved.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "answerer", "audience"), [
    # Default: the card names who answers, and Always stays offered and writes its rule as before.
    ({"approvers": []}, "alice", "Who can answer: Alice, a listed approver or an admin."),
    ({"approvers": [], "shared_chat_always": False}, "alice", "Who can answer: Alice, a listed approver or an admin."),
    # Separate review: the requester is not an approver; only the listed reviewer approves.
    ({"approvers": ["carol"], "approvers_only": True, "shared_chat_always": False}, "carol",
     "Who can approve: a listed approver or an admin. Anyone here can deny."),
])
async def test_shared_chat_card_names_who_answers_and_always_is_opt_out(policy, answerer, audience):
    from approval.gate import register_gateway_notify, unregister_gateway_notify
    from hermes_constants import get_hermes_home

    keeps_always = policy.get("shared_chat_always", True)
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(
        {"approvals": {"mode": "manual", "timeout": 30, **policy}}), encoding="utf-8")
    runner = _runner()
    session_key = runner._session_key_for_source(_event("x", "alice").source)
    cards, results = [], []
    register_gateway_notify(session_key, cards.append)
    worker = threading.Thread(target=_raise_approval, args=(session_key, results), daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while not cards and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert cards, f"no approval card was raised: {results}"
        card = cards[0]
        assert card["allow_permanent"] is keeps_always

        from gateway.approval_actor import request_audience_line
        from gateway.run import _format_exec_approval_fallback
        line = request_audience_line(session_key, card["request_id"])
        assert line == audience
        text = _format_exec_approval_fallback(card["command"], card["description"], "/",
                                              allow_permanent=card["allow_permanent"], audience=line)
        assert audience in text and ("/approve always" in text) is keeps_always

        # Another member cannot approve on the requester's behalf.
        refused = await runner._handle_approve_command(_event("/approve always", "bob"))
        assert refused.startswith("Only ")
        assert worker.is_alive()

        reply = await runner._handle_approve_command(_event("/approve always", answerer))
        worker.join(timeout=10)
        assert results and results[0]["approved"] is True
        if keeps_always:
            assert "permanently" in reply and _config().get("command_allowlist")
        else:  # the typed `always` still runs the command, but writes no durable grant
            assert "for this session" in reply and not _config().get("command_allowlist")
    finally:
        unregister_gateway_notify(session_key)

def _pending(session_key, user_id="alice", **data):
    """Enqueue an approval raised inside *user_id*'s group turn, its card shown whole."""
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from gateway.session_context import clear_session_vars, set_session_vars

    tokens = set_session_vars(platform="telegram", chat_id="-100group", chat_type="group", thread_id="t1",
                              user_id=user_id, user_name=user_id.title(), session_key=session_key)
    try:
        entry = _ApprovalEntry({"command": "rm -rf build", **data})
    finally:
        clear_session_vars(tokens)
    gate._gateway_queues.setdefault(session_key, []).append(entry)
    gate.restrict_gateway_approval_card_to_deny(session_key, entry.data["request_id"], restricted=False)
    return entry


def _write_approvals(**policy):
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(
        {"approvals": {"mode": "manual", "timeout": 30, **policy}}), encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(("offered", "expected", "reply_word"), [
    # One request without Always never downgrades the rest of an `/approve all always` batch.
    ([True, False], ["always", "session"], "permanently"),
    # Every selected request downgraded: the reply names the grant actually made.
    ([False, False], ["session", "session"], "for this session"),
])
async def test_approve_all_always_settles_each_request_at_its_own_tier(offered, expected, reply_word):
    _write_approvals()
    runner = _runner()
    session_key = runner._session_key_for_source(_event("x", "alice").source)
    entries = [_pending(session_key, allow_permanent=permanent, allow_session=True) for permanent in offered]

    reply = await runner._handle_approve_command(_event("/approve all always", "alice"))

    assert [e.result for e in entries] == expected
    assert reply_word in reply


def test_one_shot_request_settles_always_as_once():
    _write_approvals()
    entry = _pending("sess-one-shot", allow_permanent=False, allow_session=False)
    from approval.gate import approve_gateway_text_requests

    assert approve_gateway_text_requests("sess-one-shot", "always", [entry.data["request_id"]]) == ["once"]
    assert entry.result == "once"


@pytest.mark.parametrize(("allow_session", "expected"), [(True, "session"), (False, "once")])
def test_native_card_always_settles_as_the_widest_offered_tier(allow_session, expected):
    """A forged or stale Always tap on a card raised without Always stores the tier that applies, so
    the waiter, coalesced followers and the surface read the same grant."""
    from approval.gate import resolve_gateway_approval_card

    _write_approvals()
    entry = _pending("sess-card", allow_permanent=False, allow_session=allow_session)
    assert resolve_gateway_approval_card("sess-card", "always", entry.data["request_id"]) == 1
    assert entry.result == expected


def test_native_card_always_keeps_permanent_where_offered():
    from approval.gate import resolve_gateway_approval_card

    _write_approvals()
    entry = _pending("sess-card-keep", allow_permanent=True, allow_session=True)
    assert resolve_gateway_approval_card("sess-card-keep", "always", entry.data["request_id"]) == 1
    assert entry.result == "always"


def test_wildcard_approvers_only_audience_matches_who_may_approve():
    """``approvers_only`` with the wildcard grants nobody approval by listing, but explicit admins still
    approve, exactly as the card's audience line promises; anyone admitted may still deny."""
    from gateway.approval_actor import audience_line, may_answer

    authority = {"chat_type": "group", "approvers": ["*"], "approvers_only": True,
                 "requester_id": "alice", "requester_name": "Alice"}
    line = audience_line(authority)
    assert line == "Who can approve: a listed approver or an admin. Anyone here can deny."
    assert may_answer(authority, "boss", ("boss",), commands=("approve",))
    assert not may_answer(authority, "alice", ("boss",), commands=("approve",))
    assert not may_answer(authority, "bob", ("boss",), commands=("approve",))
    assert may_answer(authority, "bob", ("boss",), commands=("deny",))


AUDIENCE = "Who can answer: Alice, a listed approver or an admin."


def test_capped_card_keeps_the_audience_line_within_the_cap():
    """The audience line is charged against a hard card cap, so a long command shortens and the line stays."""
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.base_exec_approval import render_exec_approval

    class Capped(BasePlatformAdapter):
        _EA_CARD_CAP = 1024
        connect = disconnect = get_chat_info = send = None

    adapter = object.__new__(Capped)
    text, truncated = render_exec_approval(adapter, "echo " + "A" * 5000, "flagged", False, False, audience=AUDIENCE)
    assert truncated and AUDIENCE in text
    assert adapter.message_len_fn(text) <= Capped._EA_CARD_CAP


def test_cutting_text_prompt_keeps_the_audience_line_when_the_command_is_shortened():
    from gateway.run_turn_runner_approval_text import approval_text_prompt

    class Cutting:
        splits_long_messages = False

        def max_message_length_for_chat(self, _chat_id):
            return 800

        def message_len_fn_for_chat(self, _chat_id):
            return len

    entry = _pending("sess-cut")
    text = approval_text_prompt(Cutting(), "chat", "sess-cut", entry.data["request_id"], "echo " + "A" * 5000,
                                "flagged", "/", audience=AUDIENCE)
    assert "Preview shortened" in text and len(text) <= 800
    assert AUDIENCE in text


@pytest.mark.parametrize("card_ok", [True, False], ids=["card", "text-fallback"])
def test_turn_runner_passes_the_audience_to_the_card_and_the_text_fallback(card_ok, monkeypatch):
    """The audience pinned on the pending request reaches ``send_exec_approval`` and, when the card fails,
    the plain-text prompt."""
    from gateway import run_turn_runner_approval_settle
    from gateway.platforms.base import SendResult
    from gateway.run_turn_runner import TurnRunner

    _write_approvals(approvers=[])
    monkeypatch.setattr(run_turn_runner_approval_settle, "register_timeout_notice", lambda *_a, **_k: None)
    entry = _pending("sess-turn")

    class Cards:
        def __init__(self):
            self.cards, self.texts = [], []

        def pause_typing_for_chat(self, _chat_id):
            pass

        async def send_exec_approval(self, **kwargs):
            self.cards.append(kwargs)
            return SendResult(success=card_ok, message_id="card", error=None if card_ok else "boom")

        async def send(self, chat_id, content, metadata=None):
            self.texts.append(content)
            return SendResult(success=True, message_id="text")

    adapter = Cards()
    loop = asyncio.new_event_loop()
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="-100group", session_key="sess-turn",
                                _status_thread_metadata=None, _run_still_current=lambda: True)

    def schedule(coro, _message):
        done = concurrent.futures.Future()
        done.set_result(loop.run_until_complete(coro))
        return done
    turn._schedule = schedule
    turn._close_native_stream_boundary = lambda *_a, **_k: True
    try:
        turn._render_approval_sync({"command": "rm -rf build", "description": "recursive delete",
                                    "request_id": entry.data["request_id"]})
    finally:
        loop.close()

    assert [card.get("audience") for card in adapter.cards] == [AUDIENCE]
    if card_ok:
        assert adapter.texts == []
    else:
        assert len(adapter.texts) == 1 and AUDIENCE in adapter.texts[0]


@pytest.mark.parametrize("keeps_always", [True, False], ids=["default", "shared_chat_always-off"])
def test_turn_runner_teams_card_shows_the_audience_and_the_shared_chat_choices(keeps_always, monkeypatch):
    """End to end through Teams' own renderer, which builds its Adaptive Card from the prompt fields
    and never reads the shared text: the pinned audience line and the shared chat's choice set both land."""
    import sys
    from unittest.mock import patch

    from gateway import run_turn_runner_approval_settle
    from gateway.run_turn_runner import TurnRunner
    from tests.gateway.test_teams import TeamsAdapter, _make_config  # installs the Teams SDK stand-in

    _write_approvals(approvers=[], **({} if keeps_always else {"shared_chat_always": False}))
    monkeypatch.setattr(run_turn_runner_approval_settle, "register_timeout_notice", lambda *_a, **_k: None)
    entry = _pending("sess-teams", allow_permanent=keeps_always)
    adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
    adapter._app, adapter._send_card = object(), AsyncMock()
    texts, buttons = [], []
    module = sys.modules[TeamsAdapter.__module__]
    loop = asyncio.new_event_loop()
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="19:group@thread.v2", session_key="sess-teams",
                                _status_thread_metadata=None, _run_still_current=lambda: True)

    def schedule(coro, _message):
        done = concurrent.futures.Future()
        done.set_result(loop.run_until_complete(coro))
        return done
    turn._schedule = schedule
    turn._close_native_stream_boundary = lambda *_a, **_k: True
    try:
        with patch.object(module, "ExecuteAction", lambda **kw: buttons.append(kw) or kw), \
                patch.object(module, "TextBlock", lambda text="", **kw: texts.append(text) or text):
            turn._render_approval_sync({"command": "rm -rf build", "description": "recursive delete",
                                        "request_id": entry.data["request_id"], "allow_permanent": keeps_always})
    finally:
        loop.close()

    assert adapter._send_card.await_count == 1
    assert AUDIENCE in texts
    offered = [b["data"]["hermes_action"] for b in buttons]
    assert ("approve_always" in offered) is keeps_always and "approve_once" in offered and "deny" in offered
