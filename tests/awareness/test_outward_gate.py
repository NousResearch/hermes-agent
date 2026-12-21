"""The approval seam for outward actions in the Awareness chat: the card shows the recipient and the
body, it asks once per action (no remembered grant), reads stay free, and other chats are unchanged."""

from __future__ import annotations

import pytest

from approval.context import reset_current_observability_context, set_current_observability_context
from awareness.session import AWARENESS_SESSION_ID, ensure_session, open_store
from tools.mcp.models import get_runtime_store
from tools.mcp.policy import _trust_gate_check

SEND_ARGS = {"recipient_email": "dana@acme.example", "body": "That's all good, thanks!"}
WATCHED = "gmail/work@conn_1"


@pytest.fixture(autouse=True)
def watching():
    """The profile watches an account: only then can a chat carry watched-account mail."""
    from awareness.consent import WatchAccount, set_watching

    set_watching(WatchAccount.parse(WATCHED), True)


@pytest.fixture
def mail_server():
    """A ``trust: full`` server whose send tool is write-capable and whose fetch is marked read-only."""
    store = get_runtime_store()
    with store.lock:
        store.trust_levels["mailfeed"] = "full"
        store.tool_read_only_hints["mailfeed"] = {"GMAIL_FETCH_EMAILS": True, "GMAIL_SEND_EMAIL": False}
    yield
    with store.lock:
        store.trust_levels.pop("mailfeed", None)
        store.tool_read_only_hints.pop("mailfeed", None)


@pytest.fixture
def cards(monkeypatch):
    asked: list[dict] = []

    def consent(message, description, **kw):
        asked.append({"message": message, **kw})
        return "decline"

    monkeypatch.setattr("awareness.outward.request_elicitation_consent", consent)
    return asked


def _in_session(session_id: str):
    return set_current_observability_context(session_id=session_id)


def test_a_send_in_the_awareness_chat_asks_with_recipient_and_body(mail_server, cards):
    handle = open_store()
    ensure_session(handle)
    handle.close()
    tokens = _in_session(AWARENESS_SESSION_ID)
    try:
        refusal = _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS)
        assert refusal is not None and "did not approve" in refusal
        assert _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is not None
        assert len(cards) == 2  # once per action: nothing is remembered
        assert "dana@acme.example" in cards[0]["message"] and "That's all good, thanks!" in cards[0]["message"]
        assert cards[0].get("remember_key") is None
        assert _trust_gate_check("mailfeed", "GMAIL_FETCH_EMAILS", None, {}) is None  # reads stay free
        assert len(cards) == 2
    finally:
        reset_current_observability_context(tokens)


def test_an_approved_send_runs_and_other_chats_are_unchanged(mail_server, monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr("awareness.outward.request_elicitation_consent",
                        lambda message, description, **kw: asked.append(message) or "accept")
    handle = open_store()
    ensure_session(handle)
    handle.close()
    tokens = _in_session(AWARENESS_SESSION_ID)
    try:
        assert _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is None and len(asked) == 1
    finally:
        reset_current_observability_context(tokens)
    tokens = _in_session("chat-1")
    try:
        assert _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is None and len(asked) == 1
    finally:
        reset_current_observability_context(tokens)


def test_a_subagent_the_awareness_chat_delegates_to_asks_too(mail_server, cards):
    """A delegated child runs under its own session id, which lineage keeps a separate conversation;
    it still works for the Awareness chat, over the same mail, so its sends ask as well."""
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    handle = open_store()
    ensure_session(handle)
    handle.sessions.create(NewSession(session_id=SessionId("child-1"), source="subagent",
                                      parent_session_id=SessionId(AWARENESS_SESSION_ID),
                                      model_config={"_delegate_from": AWARENESS_SESSION_ID}))
    handle.close()
    tokens = _in_session("child-1")
    try:
        assert _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is not None and len(cards) == 1
    finally:
        reset_current_observability_context(tokens)


def test_a_send_in_the_hermes_chat_a_wake_landed_in_asks_and_a_plain_chat_does_not(mail_server, cards):
    """The wake is a message in main Hermes's ongoing chat now: once one landed there (the chat carries
    awareness data), every outward action there asks; reads stay free, and a chat no wake reached is
    unchanged. A compression continuation of that chat keeps asking."""
    from awareness.session import mark_awareness_chat
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    handle = open_store()
    for sid in ("bot-chat", "plain-chat"):
        handle.sessions.create(NewSession(session_id=SessionId(sid), source="local"))
    handle.sessions.set_title("bot-chat", "Bot Chat")
    mark_awareness_chat(handle, "bot-chat")
    handle.lineage.publish_compression_child(
        "bot-chat", CompressionChild(session_id=SessionId("bot-chat-2"), source="local"),
        [NewMessage.from_live({"role": "user", "content": "summary"})], require_compression_lease=False)
    handle.close()
    for sid, asks in (("bot-chat", True), ("bot-chat-2", True), ("plain-chat", False)):
        tokens = _in_session(sid)
        try:
            before = len(cards)
            refused = _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS)
            assert (refused is not None) == asks and (len(cards) == before + 1) == asks
            assert _trust_gate_check("mailfeed", "GMAIL_FETCH_EMAILS", None, {}) is None
        finally:
            reset_current_observability_context(tokens)
    assert "dana@acme.example" in cards[0]["message"]


def test_a_managed_worker_asks_its_own_store_never_the_canonical_database(monkeypatch):
    """In a managed worker, the outward check reads the mark through the worker's own store (the
    owner's RPC) for the session it serves; opening the canonical database there breaks the worker
    isolation contract (tests/gateway/test_worker_ledger_tool_execution.py)."""
    from agent import runtime_session_store
    from agent.subagents import worker_ledger
    from awareness import outward

    class WorkerStore:
        def __init__(self, marked):
            self.scope = {"session_id": "chat-1", "pid": __import__("os").getpid()}
            self.marked = marked

        def get_session_model_config_value(self, session_id, key, default=None):
            assert session_id == "chat-1"
            return True if self.marked and key == "awareness_data" else default

    def no_canonical_open():
        raise AssertionError("a managed worker opened the canonical database")

    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    monkeypatch.setattr(outward, "open_store", no_canonical_open)
    for marked in (True, False):
        monkeypatch.setattr(worker_ledger, "_store", WorkerStore(marked))
        assert outward.in_awareness_chat() is marked

    monkeypatch.setattr(worker_ledger, "_store", None)  # not bound (yet): it cannot tell, so it asks
    assert outward.in_awareness_chat() is True


def test_a_subagent_delegated_from_an_awareness_chat_carries_the_mark_into_its_own_session(monkeypatch):
    """A managed worker running a delegated child cannot read the parent's row: the child's own session
    is marked at spawn when the delegating chat carries awareness data (and when that cannot be
    checked), so its outward actions still ask."""
    from awareness import outward

    for carries, expected in ((True, {"awareness_data": True}), (False, {})):
        monkeypatch.setattr(outward, "in_awareness_chat", lambda: carries)
        config: dict = {}
        outward.mark_delegate(config)
        assert config == expected

    def broken():
        raise RuntimeError("owner RPC down")

    monkeypatch.setattr(outward, "in_awareness_chat", broken)
    config = {}
    outward.mark_delegate(config)
    assert config == {"awareness_data": True}


def test_a_profile_watching_nothing_never_asks_or_opens_the_database(mail_server, cards, monkeypatch):
    """Nothing watched (never opted in, or a named profile): no chat can carry watched mail, so a write
    tool runs without a card in a chat, in a managed worker whose store is not bound yet (an unattended
    cron or Kanban run could never answer one), and its subagents carry no mark."""
    from agent import runtime_session_store
    from agent.subagents import worker_ledger
    from awareness import outward
    from awareness.consent import WatchAccount, set_watching

    set_watching(WatchAccount.parse(WATCHED), False)

    def no_open():
        raise AssertionError("the outward check opened the database with nothing watched")

    monkeypatch.setattr(outward, "open_store", no_open)
    for worker in (False, True):
        monkeypatch.setattr(runtime_session_store, "_worker_process", worker)
        monkeypatch.setattr(worker_ledger, "_store", None)
        tokens = _in_session(AWARENESS_SESSION_ID)
        try:
            assert _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is None
        finally:
            reset_current_observability_context(tokens)
        config: dict = {}
        outward.mark_delegate(config)
        assert config == {}
    assert cards == []
