"""The approval seam for outward actions in the Awareness chat: the card shows the recipient and the
body, it asks once per action (no remembered grant), reads stay free, and other chats are unchanged."""

from __future__ import annotations

import pytest

from approval.context import reset_current_observability_context, set_current_observability_context
from awareness.session import AWARENESS_SESSION_ID, ensure_session, open_store
from tools.mcp.models import get_runtime_store
from tools.mcp.policy import _trust_gate_check

SEND_ARGS = {"recipient_email": "dana@acme.example", "body": "That's all good, thanks!"}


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


def test_removing_a_standing_subscription_in_the_awareness_chat_asks_first(cards, monkeypatch):
    """``unsubscribe_event`` goes out like any write: in a chat holding watched mail it asks once per
    action, and a decline sends nothing and keeps the saved route."""
    from types import SimpleNamespace
    from tools.mcp import events, manager

    sent = []

    async def unsubscribe(session, args, server_name):
        sent.append(args)
        return {"unsubscribed": args}
    server = SimpleNamespace(session=object())
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: server)
    monkeypatch.setattr(events, "_unsubscribe_event", unsubscribe)
    handle = open_store()
    ensure_session(handle)
    handle.close()
    tokens = _in_session(AWARENESS_SESSION_ID)
    try:
        out = events._make_unsubscribe_event_handler("mailfeed", 5.0)({"name": "mail.received"})
    finally:
        reset_current_observability_context(tokens)
    assert "did not approve" in out and len(cards) == 1 and sent == []


def test_a_chat_that_holds_mail_keeps_asking_after_the_last_watch_is_removed(mail_server, cards, monkeypatch):
    """Unwatching every account stops new mail, but the chat's history still holds what was posted:
    its outward actions keep asking, in the chat itself and in a managed worker serving it, and a
    subagent it delegates is still marked. A chat no wake reached stays free."""
    from agent import runtime_session_store
    from agent.subagents import worker_ledger
    from awareness import outward
    from awareness.consent import WatchAccount, set_watching, watched_accounts
    from awareness.session import mark_awareness_chat
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    account = WatchAccount.parse("gmail/work@conn_1")
    set_watching(account, True)
    handle = open_store()
    for sid in ("bot-chat", "plain-chat"):
        handle.sessions.create(NewSession(session_id=SessionId(sid), source="local"))
    mark_awareness_chat(handle, "bot-chat")
    handle.close()
    set_watching(account, False)
    assert watched_accounts() == []

    for sid, asks in (("bot-chat", True), ("plain-chat", False)):
        tokens = _in_session(sid)
        try:
            before = len(cards)
            assert (_trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is not None) == asks
            assert len(cards) == before + int(asks)
            config: dict = {}
            outward.mark_delegate(config)
            assert config == ({"awareness_data": True} if asks else {})
        finally:
            reset_current_observability_context(tokens)

    class WorkerStore:  # the worker's own store for the chat it serves (reads go to the owner)
        scope = {"session_id": "bot-chat", "pid": __import__("os").getpid()}

        def get_session_model_config_value(self, session_id, key, default=None):
            return True if key == "awareness_data" else default

    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    monkeypatch.setattr(worker_ledger, "_store", WorkerStore())
    assert outward.in_awareness_chat() is True


def _asks(sid: str, cards: list) -> bool:
    tokens = _in_session(sid)
    try:
        before = len(cards)
        refused = _trust_gate_check("mailfeed", "GMAIL_SEND_EMAIL", None, SEND_ARGS) is not None
        assert refused == (len(cards) == before + 1)
        assert _trust_gate_check("mailfeed", "GMAIL_FETCH_EMAILS", None, {}) is None  # reads stay free
        return refused
    finally:
        reset_current_observability_context(tokens)


def test_a_branch_of_a_chat_that_holds_mail_asks_and_carries_the_mark_but_a_reset_does_not(mail_server, cards,
                                                                                           monkeypatch):
    """A /branch copies the parent's transcript, mail text and all: every branch writer (the lineage-kind
    create of the gateway and API, the ``_branched_from`` config of the CLI and TUI) marks the branch's
    own row, so its outward actions ask, in the chat and in a managed worker that reads only its own
    session; a branch of that branch and its compression continuation too. A branch of a plain chat and
    a /new reset of the mail-holding chat start unmarked and stay free."""
    from agent import runtime_session_store
    from agent.subagents import worker_ledger
    from awareness import outward
    from awareness.session import mark_awareness_chat
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession, SessionLineageKind
    from persistence.core.identity import SessionId

    handle = open_store()
    for sid in ("bot-chat", "plain-chat"):
        handle.sessions.create(NewSession(session_id=SessionId(sid), source="local"))
    mark_awareness_chat(handle, "bot-chat")
    handle.lineage.publish_compression_child(
        "bot-chat", CompressionChild(session_id=SessionId("bot-chat-2"), source="local"),
        [NewMessage.from_live({"role": "user", "content": "summary"})], require_compression_lease=False)

    def fork(sid, parent, kind):
        handle.sessions.create(NewSession(session_id=SessionId(sid), source="api_server",
                                          parent_session_id=SessionId(parent), lineage_kind=kind))

    fork("branch-api", "bot-chat-2", SessionLineageKind.BRANCH)
    handle.sessions.create(NewSession(session_id=SessionId("branch-cli"), source="cli",
                                      parent_session_id=SessionId("bot-chat-2"),
                                      model_config={"max_iterations": 9, "_branched_from": "bot-chat-2"}))
    fork("branch-of-branch", "branch-api", SessionLineageKind.BRANCH)
    fork("plain-branch", "plain-chat", SessionLineageKind.BRANCH)
    fork("reset", "bot-chat-2", SessionLineageKind.RESET)
    handle.lineage.publish_compression_child(
        "branch-api", CompressionChild(session_id=SessionId("branch-api-2"), source="api_server"),
        [NewMessage.from_live({"role": "user", "content": "summary"})], require_compression_lease=False)
    configs = {sid: dict(handle.sessions.get(sid).model_config or {})
               for sid in ("branch-api", "branch-cli", "branch-of-branch", "branch-api-2", "plain-branch", "reset")}
    handle.close()

    marked = {"branch-api", "branch-cli", "branch-of-branch", "branch-api-2"}
    for sid, config in configs.items():
        assert bool(config.get("awareness_data")) == (sid in marked), (sid, config)
    assert configs["branch-cli"]["max_iterations"] == 9 and configs["branch-cli"]["_branched_from"] == "bot-chat-2"
    for sid in configs:
        assert _asks(sid, cards) == (sid in marked), sid
    assert "dana@acme.example" in cards[0]["message"]

    class WorkerStore:  # the worker's own store: the one session it serves, read through the owner
        def __init__(self, sid):
            self.scope = {"session_id": sid, "pid": __import__("os").getpid()}

        def get_session_model_config_value(self, session_id, key, default=None):
            assert session_id == self.scope["session_id"]
            return configs[session_id].get(key, default)

    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    for sid in configs:
        monkeypatch.setattr(worker_ledger, "_store", WorkerStore(sid))
        assert outward.in_awareness_chat() is (sid in marked), sid


def test_a_branch_made_before_branches_carried_the_mark_still_asks(mail_server, cards):
    """A branch row written without the mark (before branches carried it) is followed up its
    ``_branched_from`` marker, from its compression continuation as well; a /new reset is not."""
    from awareness.session import mark_awareness_chat
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession, SessionLineageKind
    from persistence.core.identity import SessionId

    handle = open_store()
    handle.sessions.create(NewSession(session_id=SessionId("bot-chat"), source="local"))
    mark_awareness_chat(handle, "bot-chat")
    for sid, kind in (("old-branch", SessionLineageKind.BRANCH), ("old-reset", SessionLineageKind.RESET)):
        handle.sessions.create(NewSession(session_id=SessionId(sid), source="local",
                                          parent_session_id=SessionId("bot-chat"), lineage_kind=kind))
        handle.sessions.patch_model_config(SessionId(sid), {"awareness_data": None})  # the pre-fix row
        assert not (handle.sessions.get(sid).model_config or {}).get("awareness_data")
    handle.lineage.publish_compression_child(
        "old-branch", CompressionChild(session_id=SessionId("old-branch-2"), source="local"),
        [NewMessage.from_live({"role": "user", "content": "summary"})], require_compression_lease=False)
    handle.close()
    for sid, asks in (("old-branch", True), ("old-branch-2", True), ("old-reset", False)):
        assert _asks(sid, cards) is asks, sid
