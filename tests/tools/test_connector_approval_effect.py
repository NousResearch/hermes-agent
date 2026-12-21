"""A plugin ``approve`` rule on a connector write puts the call's effect on the approval card.

The summary is read from the call's own arguments: both recipients and an attachment the card
did not read are named, a draft is a draft, and a session grant covers only the same operation,
recipients and account; one whose recipients or account the card could not name is one call.
"""

import importlib
import io
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

import approval.context as approval_context
from approval import gate as approval
from hermes_cli.plugins import _PreToolCallDirective, _resolve_block_from_details
from tools.connectors import effects

SESSION = "connector-effect-session"


@pytest.fixture(autouse=True)
def _gateway_session(monkeypatch):
    # A call below lazily imports this module, whose ``from approval.context import
    # get_current_session_key`` would otherwise bind the patched lambda for every later test.
    importlib.import_module("tools.connectors.mcp")
    monkeypatch.setattr(approval, "get_current_session_key", lambda default="default": SESSION)
    monkeypatch.setattr(approval_context, "get_current_session_key", lambda default="default": SESSION)
    monkeypatch.setattr(approval, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False, raising=False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None, raising=False)
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
    monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_is_cron_approval_context", lambda: False)
    monkeypatch.setattr(approval, "_is_single_query_approval_context", lambda: False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    monkeypatch.setattr(effects, "_accounts", {})
    # An Always answer below must not outlive its test in this worker's in-memory allowlist.
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_permanent_approved_by_home", {})
    monkeypatch.setattr(approval, "_permanent_baseline_by_home", {})
    yield
    approval.clear_session(SESSION)


def _ask(tool, args, answer, cards):
    def notify(data):
        cards.append(data)
        approval.resolve_gateway_approval(SESSION, answer, request_id=data["request_id"])

    approval.register_gateway_notify(SESSION, notify)
    try:
        return _resolve_block_from_details(
            _PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail"),
            tool, args=args)
    finally:
        approval.unregister_gateway_notify(SESSION)


def _remember(name, args, account):
    effects.remember_account(name, args, account, effects.account_generation())


def test_card_names_recipients_unread_content_and_a_draft_as_a_draft():
    cards = []
    send = {"to": "ana@example.com", "cc": ["ben@example.com"], "subject": "Q3",
            "attachments": [{"name": "report.pdf", "s3key": "k/report.pdf"}]}
    assert _ask("connectors__gmail__GMAIL_SEND_EMAIL", send, "once", cards) is None
    assert cards[-1]["effect"] == {"action": "send", "recipients": ["ana@example.com", "ben@example.com"],
                                   "account": None, "reversible": False, "unreadable": ["report.pdf"]}

    assert _ask("connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT", {"recipient_email": "ana@example.com"},
                "once", cards) is None
    assert cards[-1]["effect"]["action"] == "draft"
    assert cards[-1]["effect"]["reversible"] is True

    # A tool no adapter knows keeps the plain card.
    _ask("connectors__notion__NOTION_CREATE_PAGE", {"title": "x"}, "once", cards)
    assert cards[-1]["effect"] is None


def test_session_grant_covers_only_the_same_recipients():
    cards = []
    tool = "connectors__gmail__GMAIL_SEND_EMAIL"
    _remember(tool, {}, "me@example.com")
    assert _ask(tool, {"to": "ana@example.com"}, "session", cards) is None
    assert _ask(tool, {"to": "ana@example.com"}, "deny", cards) is None  # granted: no card
    assert len(cards) == 1

    blocked = _ask(tool, {"to": "ana@example.com, eve@example.com"}, "deny", cards)
    assert len(cards) == 2
    assert cards[-1]["effect"]["recipients"] == ["ana@example.com", "eve@example.com"]
    assert blocked and blocked.startswith("BLOCKED")


@pytest.mark.parametrize("tool, action", [
    ("GMAIL_SEND_DRAFT", "send"), ("OUTLOOK_SEND_DRAFT", "send"), ("GMAIL_REPLY_TO_THREAD", "send"),
    ("GMAIL_DELETE_DRAFT", "delete"), ("OUTLOOK_CREATE_DRAFT_REPLY", "draft"), ("GMAIL_UPDATE_DRAFT", "draft"),
    ("GMAIL_GET_DRAFT", None), ("GMAIL_LIST_DRAFTS", None),
])
def test_a_draft_that_is_sent_or_deleted_is_not_a_reversible_draft(tool, action):
    effect = effects.effect_summary(f"connectors__gmail__{tool}", {"to": "ana@example.com"})
    assert (effect.action if effect else None) == action
    if action in ("send", "delete"):
        assert effect.reversible is False


@pytest.mark.parametrize("args, account", [
    ({"draft_id": "d1"}, "me@example.com"),       # no recipients read
    ({"to": "ana@example.com"}, None),            # no account reported yet
])
def test_an_effect_it_cannot_name_offers_no_reusable_grant(args, account):
    tool = "connectors__gmail__GMAIL_SEND_DRAFT"
    if account:
        _remember(tool, {}, account)
    cards = []
    assert _ask(tool, args, "session", cards) is None
    assert (cards[-1]["allow_session"], cards[-1]["allow_permanent"]) == (False, False)
    # Nothing persisted: the next draft, reply or account is asked again.
    assert _ask(tool, args, "once", cards) is None
    assert len(cards) == 2


def test_the_grant_key_names_the_operation_and_the_account():
    base = effects.Effect(action="send", recipients=("ana@example.com",), account="me@example.com",
                          connector="gmail", operation="GMAIL_SEND_EMAIL")
    others = (replace(base, operation="GMAIL_REPLY_TO_THREAD"), replace(base, connector="outlook"),
              replace(base, account="work@example.com"))
    assert all(other.fingerprint() != base.fingerprint() for other in others)


_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
_EFFECT = {"action": "send", "recipients": [f"ana@example.com {_TOKEN}"], "account": "me\u202e@example.com",
           "reversible": False, "unreadable": ["report.pdf"]}


def test_every_transport_sends_the_same_redacted_effect():
    from gateway.platforms.api_server import _approval_request_event
    from gateway.session_pending_controls import PendingControls
    from tui_gateway.server import _approval_request_payload

    published = []
    events = SimpleNamespace(lock=threading.RLock(),
                             publish=lambda sid, prompt, event_type: published.append((event_type, prompt)))
    PendingControls(events).register("s1", object(), 1, {"request_id": "r1", "command": "c", "description": "d",
                                                         "effect": dict(_EFFECT)})
    canonical = published[-1][1]["effect"]
    tui = _approval_request_payload({"command": "c", "effect": dict(_EFFECT)})["effect"]
    api = _approval_request_event("run1", {"command": "c", "effect": dict(_EFFECT)})["effect"]

    assert canonical == tui == api == effects.redact_effect(_EFFECT)
    assert _TOKEN not in canonical["recipients"][0] and "\u202e" not in canonical["account"]
    assert canonical["unreadable"] == ["report.pdf"] and canonical["action"] == "send"


@pytest.mark.parametrize("tool, action", [
    ("GMAIL_LIST_SEND_AS", None), ("GMAIL_GET_AUTO_FORWARDING", None), ("GMAIL_FETCH_EMAILS", None),
    ("GMAIL_EMPTY_TRASH", "delete"), ("OUTLOOK_PURGE_FOLDER", "delete"), ("GMAIL_MOVE_TO_TRASH", None),
    ("GMAIL_FORWARD_MESSAGE", "send"),
])
def test_email_reads_by_word_and_names_an_unrecoverable_purge_a_delete(tool, action):
    effect = effects.effect_summary(f"connectors__gmail__{tool}", {"to": "ana@example.com"})
    assert (effect.action if effect else None) == action


@pytest.mark.parametrize("tool, action", [
    ("SLACK_SCHEDULE_MESSAGE", "send"), ("SLACK_UPDATE_MESSAGE", "send"),
    ("SLACK_SENDS_A_MESSAGE_TO_A_SLACK_CHANNEL", "send"), ("SLACK_DELETES_A_MESSAGE_FROM_A_CHAT", "delete"),
    ("SLACK_LIST_SCHEDULED_MESSAGES", None), ("SLACK_SEARCH_MESSAGES", None), ("SLACK_UPDATE_CHANNEL_TOPIC", None),
])
def test_chat_sends_a_scheduled_or_edited_message_and_reads_nothing_it_lists(tool, action):
    effect = effects.effect_summary(f"connectors__slack__{tool}", {"channel": "C1"})
    assert (effect.action if effect else None) == action


_SEND = "connectors__gmail__GMAIL_SEND_EMAIL"
_ANA = {"to": "ana@example.com"}


def test_a_grant_as_one_account_does_not_cover_the_next_account():
    cards = []
    _remember(_SEND, {}, "a@example.com")
    assert _ask(_SEND, _ANA, "session", cards) is None
    assert cards[-1]["effect"]["account"] == "a@example.com"
    # The gateway reports the next call ran as B: the card names B and A's grant does not cover it.
    _remember(_SEND, {}, "b@example.com")
    assert _ask(_SEND, _ANA, "deny", cards).startswith("BLOCKED")
    assert len(cards) == 2 and cards[-1]["effect"]["account"] == "b@example.com"


def test_an_account_it_no_longer_knows_is_never_shown_or_granted():
    from tools.connectors.managed import run_managed_action
    from tools.connectors.targets import HostedTarget

    cards = []
    _remember(_SEND, {}, "a@example.com")
    assert _ask(_SEND, _ANA, "session", cards) is None
    # A call that reports no account drops A; so does a reconnect, whatever its outcome.
    _remember(_SEND, {}, None)
    assert effects.effect_summary(_SEND, _ANA).account is None
    _remember(_SEND, {}, "a@example.com")
    run_managed_action("reconnect", [HostedTarget("gmail")], {},
                       client_factory=lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    assert effects.effect_summary(_SEND, _ANA).account is None
    assert _ask(_SEND, _ANA, "deny", cards).startswith("BLOCKED")
    assert (cards[-1]["allow_session"], cards[-1]["effect"]["account"]) == (False, None)


def test_a_call_naming_an_alias_gets_no_last_seen_account_and_no_reusable_grant():
    cards = []
    _remember(_SEND, {}, "a@example.com")
    aliased = {**_ANA, "connector_alias": "work"}
    _remember(_SEND, aliased, "work")  # says nothing about the unaliased account
    assert effects.effect_summary(_SEND, _ANA).account == "a@example.com"
    assert _ask(_SEND, aliased, "session", cards) is None
    assert cards[-1]["effect"]["account"] is None and cards[-1]["allow_session"] is False
    assert _ask(_SEND, aliased, "deny", cards).startswith("BLOCKED")
    assert len(cards) == 2


def test_a_once_only_call_is_asked_even_when_its_key_was_granted():
    effect = effects.effect_summary(_SEND, {"draft_id": "d1"})
    assert not effect.reusable
    approval.approve_session(SESSION, f"plugin_rule:mail#{effect.fingerprint()}")
    cards = []
    assert _ask(_SEND, {"draft_id": "d1"}, "deny", cards).startswith("BLOCKED")
    assert len(cards) == 1


def test_a_worker_relayed_effect_reaches_an_older_client_with_its_one_call_choices():
    from agent.managed_worker import WorkerChannel, WorkerControls, read_frame
    from gateway.session_managed_worker import _prompt_frame
    from gateway.session_pending_controls import PendingControls
    from hermes_cli.web_server_session_relay_prompts import OldPromptWire

    stream = io.BytesIO()
    worker = WorkerControls.__new__(WorkerControls)
    worker.route, worker.channel = "connector-effect-relay", WorkerChannel(stream)
    effect = effects.Effect(action="send", recipients=("ana@example.com",), reversible=False,
                            unreadable=("report.pdf",)).to_wire()
    worker.approval({"request_id": "r1", "command": "<gmail>", "description": "Send mail",
                     "allow_session": False, "allow_permanent": False, "effect": effect, "pattern_key": "x"})
    stream.seek(0)
    frame = read_frame(stream)
    assert frame["type"] == "approval" and "pattern_key" not in frame["data"]

    published = []
    events = SimpleNamespace(lock=threading.RLock(),
                             publish=lambda sid, prompt, event_type: published.append((event_type, prompt)))
    controls = PendingControls(events)
    owner = SimpleNamespace(sessions={"s1": SimpleNamespace(controls=controls, route=worker.route,
                                                            event_stream=events)})
    owner.register_approval = lambda sid, gen, route, data: controls.register(sid, route, gen, data)
    assert _prompt_frame(owner, SimpleNamespace(session_id="s1"), {"generation": 1},
                         SimpleNamespace(respond=lambda *a: None), json.loads(json.dumps(frame)))

    (prompt,) = controls.snapshot("s1", 1)
    assert prompt["effect"] == effects.redact_effect(effect) and prompt["choices"] == ["once", "deny"]
    wire = OldPromptWire()
    wire.mark_old()
    event_type, payload = published[-1]
    sent = json.loads(wire.to_client(json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
        "type": event_type, "session_id": "s1", "payload": payload}})))
    assert sent["method"] == "approval"
    assert sent["params"]["effect"] == prompt["effect"] and sent["params"]["choices"] == ["once", "deny"]


def test_a_resumed_session_reply_carries_the_open_effect_card():
    from gateway.session_pending_controls import PendingControls
    from tui_gateway.contracts.canonical_sessions import CanonicalPendingPrompt

    events = SimpleNamespace(lock=threading.RLock(), publish=lambda *a, **k: None)
    prompt = PendingControls(events).register("s1", object(), 1, {"request_id": "r1", "command": "c",
                                                                  "description": "d", "effect": dict(_EFFECT)})
    assert CanonicalPendingPrompt.model_validate(prompt).effect == effects.redact_effect(_EFFECT)


def test_parallel_once_only_calls_each_get_their_own_decision():
    """Two drafts sent at once share one effect key and label: one answer must not send both."""
    cards, results = [], []
    seen = threading.Condition()

    def notify(data):
        with seen:
            cards.append(data)
            seen.notify_all()

    approval.register_gateway_notify(SESSION, notify)
    directive = _PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail")
    def run_call(draft):
        outcome = _resolve_block_from_details(directive, "connectors__gmail__GMAIL_SEND_DRAFT", args={"draft_id": draft})
        with seen:
            results.append(outcome)
            seen.notify_all()

    calls = [threading.Thread(target=run_call, args=(draft,)) for draft in ("d1", "d2")]
    try:
        for call in calls:
            call.start()
        with seen:
            assert seen.wait_for(lambda: len(cards) == 2, timeout=10), "the second call joined the first prompt"
        assert cards[0]["request_id"] != cards[1]["request_id"]
        # An older client answers "session" to the first: the second is still undecided.
        approval.resolve_gateway_approval(SESSION, "session", request_id=cards[0]["request_id"])
        with seen:
            assert seen.wait_for(lambda: len(results) == 1, timeout=10)
            # Decision state, not thread liveness: the answered call has its result and the other is
            # still waiting on its own card.
            assert results == [None]
        assert not approval.has_pending_request(SESSION, cards[0]["request_id"])
        assert approval.has_pending_request(SESSION, cards[1]["request_id"])
        approval.resolve_gateway_approval(SESSION, "deny", request_id=cards[1]["request_id"])
        for call in calls:
            call.join(timeout=10)
        assert len(results) == 2 and results[1].startswith("BLOCKED")
    finally:
        approval.unregister_gateway_notify(SESSION)
        for card in cards:
            approval.resolve_gateway_approval(SESSION, "deny", request_id=card["request_id"])


_MAIL = _PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail")


def _effect(args=_ANA) -> effects.Effect:
    effect = effects.effect_summary(_SEND, args)
    assert effect is not None
    return effect


def _grant_key(args=_ANA):
    return f"plugin_rule:mail#{_effect(args).fingerprint()}"


def _reset_same_name():
    """Reconnect: the record is forgotten, then the next call reports the same account again."""
    effects.forget_accounts(["gmail"])
    _remember(_SEND, {}, "a@example.com")


class _Cards:
    """Gateway cards that stay open until the test answers them, and the result of each call."""

    def __init__(self):
        self.cards, self.results, self.seen = [], {}, threading.Condition()
        self.threads = []

    def notify(self, data):
        with self.seen:
            self.cards.append(data)
            self.seen.notify_all()

    def call(self, label, args=_ANA):
        def run():
            outcome = _resolve_block_from_details(_MAIL, _SEND, args=args)
            with self.seen:
                self.results[label] = outcome
                self.seen.notify_all()
        thread = threading.Thread(target=run)
        self.threads.append(thread)
        thread.start()

    def wait(self, predicate):
        with self.seen:
            assert self.seen.wait_for(predicate, timeout=10)


@pytest.fixture
def open_cards():
    cards = _Cards()
    approval.register_gateway_notify(SESSION, cards.notify)
    yield cards
    approval.unregister_gateway_notify(SESSION)
    for card in cards.cards:
        approval.resolve_gateway_approval(SESSION, "deny", request_id=card["request_id"])
    for thread in cards.threads:
        thread.join(timeout=10)


def test_a_call_read_against_a_new_account_record_does_not_join_the_old_card(open_cards):
    _remember(_SEND, {}, "a@example.com")
    open_cards.call("old")
    open_cards.wait(lambda: len(open_cards.cards) == 1)
    _reset_same_name()
    open_cards.call("new")
    # Same tool, recipients and account name, but a different account record: its own card.
    open_cards.wait(lambda: len(open_cards.cards) == 2)
    old, new = open_cards.cards
    assert old["request_id"] != new["request_id"] and old["pattern_key"] == new["pattern_key"]
    approval.resolve_gateway_approval(SESSION, "session", request_id=old["request_id"])
    open_cards.wait(lambda: "old" in open_cards.results)
    assert "changed before the answer arrived" in open_cards.results["old"]
    assert "new" not in open_cards.results and approval.has_pending_request(SESSION, new["request_id"])
    assert not approval.is_approved(SESSION, _grant_key())
    approval.resolve_gateway_approval(SESSION, "once", request_id=new["request_id"])
    open_cards.wait(lambda: "new" in open_cards.results)
    assert open_cards.results["new"] is None and not approval.is_approved(SESSION, _grant_key())


@pytest.mark.parametrize("answer", ["once", "session", "always"])
@pytest.mark.parametrize("change", [
    _reset_same_name,
    lambda: effects.forget_accounts(),
    lambda: _remember(_SEND, {}, "b@example.com"),
], ids=["same-name", "forget-all", "other-account"])
def test_an_answer_after_the_account_changed_grants_nothing_now_or_later(open_cards, answer, change):
    _remember(_SEND, {}, "a@example.com")
    stale_key = _grant_key()
    open_cards.call("stale")
    open_cards.wait(lambda: len(open_cards.cards) == 1)
    change()
    approval.resolve_gateway_approval(SESSION, answer, request_id=open_cards.cards[0]["request_id"])
    open_cards.wait(lambda: "stale" in open_cards.results)
    assert "changed before the answer arrived" in open_cards.results["stale"]
    assert not approval.is_approved(SESSION, stale_key)
    # The next identical call is asked again rather than riding the stale answer.
    _remember(_SEND, {}, "a@example.com")
    open_cards.call("next")
    open_cards.wait(lambda: len(open_cards.cards) == 2)
    assert "next" not in open_cards.results


@pytest.mark.parametrize("answer", ["session", "always"])
def test_a_current_answer_keeps_its_grant_keyed_by_account_name_not_record(answer):
    """Durable semantics: a valid session/always grant is stored under the account name, which
    survives a reconnect to the same account; the in-process record version is never in the key."""
    cards = []
    _remember(_SEND, {}, "a@example.com")
    before = _effect()
    assert _ask(_SEND, _ANA, answer, cards) is None
    key = _grant_key()
    assert approval.is_approved(SESSION, key)
    # The tier is kept: Always covers another session and the saved allowlist; Allow this session does not.
    assert approval.is_approved("another-session", key) is (answer == "always")
    assert approval.permanently_covers([key]) is (answer == "always")
    _reset_same_name()
    after = _effect()
    assert after.account_version != before.account_version and after.fingerprint() == before.fingerprint()
    assert before.decision_scope() != after.decision_scope()
    assert _ask(_SEND, _ANA, "deny", cards) is None and len(cards) == 1  # the grant still covers it


def test_an_effect_with_no_account_has_no_record_to_go_stale():
    effect = _effect()
    assert effect.account is None and effect.decision_scope() == "" and effect.stale_answer() is None
    _remember(_SEND, {}, "a@example.com")
    assert effect.account_current() and effect.stale_answer() is None


def test_a_reply_naming_only_its_cc_is_one_call_whatever_the_thread():
    _remember(_SEND, {}, "me@example.com")
    for thread in ("t1", "t2"):
        reply = effects.effect_summary("connectors__gmail__GMAIL_REPLY_TO_THREAD",
                                       {"thread_id": thread, "cc": ["ben@example.com"]})
        assert reply is not None and reply.recipients == ("ben@example.com",) and not reply.reusable
        # The thread's own recipients are unread, so the card cannot read as "Sends to ben" alone.
        assert "thread recipients" in reply.unreadable
        assert "thread recipients" in reply.to_wire()["unreadable"]
    draft = effects.effect_summary("connectors__gmail__GMAIL_SEND_DRAFT", {"draft_id": "d1"})
    assert draft is not None and draft.recipients == () and draft.to_wire()["unreadable"] == ["draft recipients"]
    assert effects.effect_summary(_SEND, _ANA).reusable


def test_only_a_reviewed_draft_write_promises_it_can_be_undone():
    effect = effects.effect_summary("connectors__gmail__GMAIL_SAVE_DRAFT_COPY", _ANA)
    assert (effect.action, effect.reversible, effect.reusable) == ("draft", None, False)


@pytest.mark.parametrize("tool", ["GMAIL_ADD_SENDER", "GMAIL_REMOVE_SENDERS_LABEL"])
def test_a_word_that_only_starts_with_a_verb_is_not_that_verb(tool):
    assert effects.effect_summary(f"connectors__gmail__{tool}", _ANA) is None


def test_execution_middleware_cannot_change_whom_an_approved_call_reaches():
    snapshot = effects.ApprovalSnapshot.capture(_SEND, _ANA, effects.effect_summary(_SEND, _ANA))
    assert snapshot.changed_by(dict(_ANA)) is None
    assert snapshot.changed_by({**_ANA, "subject": "Q3"}) is None
    assert snapshot.changed_by({**_ANA, "cc": "ben@example.com"}).startswith("BLOCKED")


@pytest.mark.parametrize("change", [_reset_same_name, lambda: _remember(_SEND, {}, None)],
                         ids=["same-name", "no-account"])
def test_dispatch_refuses_a_snapshot_whose_account_record_changed(change):
    """The dispatch backstop alone (no gate involved): an approved snapshot naming an account is void
    once that record changes."""
    _remember(_SEND, {}, "a@example.com")
    snapshot = effects.ApprovalSnapshot.capture(_SEND, _ANA, _effect())
    assert snapshot.changed_by(dict(_ANA)) is None
    change()
    assert "changed after it was approved and before it ran" in (snapshot.changed_by(dict(_ANA)) or "")


@pytest.mark.parametrize("change", ["rename_account", "delete_account"])
def test_an_account_change_from_any_surface_forgets_the_last_account(change, monkeypatch):
    from tools.connectors.portal.client import PortalConnectorClient

    _remember(_SEND, {}, "a@example.com")
    client = PortalConnectorClient.__new__(PortalConnectorClient)
    monkeypatch.setattr(PortalConnectorClient, "_request",
                        lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    with pytest.raises(RuntimeError):
        getattr(client, change)("conn-1", *(("work",) if change == "rename_account" else ()))
    assert effects.effect_summary(_SEND, _ANA).account is None


_OUTLOOK_SEND = "connectors__outlook__OUTLOOK_SEND_EMAIL"


@pytest.mark.parametrize(("tool", "args"), [
    (_OUTLOOK_SEND, {"to_email": "ana@example.com", "cc_emails": ["ben@example.com"],
                     "bcc_emails": ["cy@example.com"], "subject": "Q3", "body": "hi"}),
    ("connectors__outlook__OUTLOOK_CREATE_DRAFT", {"to_recipients": ["ana@example.com"],
                                                   "cc_recipients": ["ben@example.com"],
                                                   "bcc_recipients": ["cy@example.com"]}),
    ("connectors__outlook__OUTLOOK_CREATE_DRAFT", {
        "to_recipients": [{"emailAddress": {"address": "ana@example.com"}}],
        "cc_recipients": [{"emailAddress": {"address": "ben@example.com"}}],
        "bcc_recipients": [{"emailAddress": {"address": "cy@example.com"}}]}),
])
def test_outlook_names_every_recipient_it_reaches(tool, args):
    _remember(tool, {}, "me@example.com")
    effect = effects.effect_summary(tool, args)
    assert effect.recipients == ("ana@example.com", "ben@example.com", "cy@example.com")
    assert effect.unreadable == () and effect.reusable


@pytest.mark.parametrize("args", [
    {"to_recipients": [{"emailAddress": {}}]},
    {"to_email": "ana@example.com", "bcc_emails": [{"id": "contact-7"}]},
    {"to_email": 42},
    # A display name is not an address: the card cannot say whom it reaches.
    {"to_recipients": [{"emailAddress": {"name": "Alice"}}]},
    {"to_email": "ana@example.com", "cc_emails": [{"name": "Alice"}]},
])
def test_a_recipient_it_cannot_read_is_named_unread_and_approved_once(args):
    _remember(_OUTLOOK_SEND, {}, "me@example.com")
    effect = effects.effect_summary(_OUTLOOK_SEND, args)
    assert "some recipients" in effect.unreadable and not effect.reusable


@pytest.mark.parametrize("tool", [
    "connectors__gmail__CREATE_EMAIL_DRAFT", "connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT",
    "connectors__outlook__CREATE_DRAFT", "connectors__outlook__OUTLOOK_CREATE_DRAFT",
])
def test_a_reviewed_draft_write_is_undoable_with_or_without_its_vendor_prefix(tool):
    _remember(tool, {}, "me@example.com")
    effect = effects.effect_summary(tool, {"to": "ana@example.com", "to_recipients": ["ana@example.com"]})
    assert (effect.action, effect.reversible, effect.reusable) == ("draft", True, True)


def _through_the_call_path(monkeypatch, tool, args, mutate, *, approve=True, while_pending=lambda: None,
                           real_dispatch=False):
    """One handle_function_call with a plugin approve rule (answered once, after ``while_pending`` runs
    with its card open) and one tool_execution middleware that edits ``args`` in place; returns (result,
    the arguments the connector ran with). ``real_dispatch`` keeps the real connector dispatch (the
    caller fakes the gateway below it) and returns no arguments."""
    from tools import connectors
    from hermes_cli import plugins
    from tools import calls

    ran = []
    if not real_dispatch:
        monkeypatch.setattr(connectors, "dispatch_connector_call",
                            lambda name, final, *rest, **kw: ran.append(json.loads(json.dumps(final)))
                            or '{"response": "ok"}')

    def middleware(args, next_call):
        mutate(args)
        return next_call()

    manager = plugins.PluginManager()
    manager._middleware["tool_execution"] = [middleware]
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    directive = (_PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail")
                 if approve else _PreToolCallDirective())
    monkeypatch.setattr(plugins, "_get_pre_tool_call_directive_details", lambda *a, **k: directive)
    monkeypatch.setattr(calls, "_select_tool_names", lambda *a, **k: {"manage_connections"})
    cards = []

    def notify(data):
        cards.append(data)
        while_pending()
        approval.resolve_gateway_approval(SESSION, "once", request_id=data["request_id"])

    approval.register_gateway_notify(SESSION, notify)
    try:
        result = calls.handle_function_call(tool, args, task_id="t", tool_call_id="c1", session_id=SESSION)
    finally:
        approval.unregister_gateway_notify(SESSION)
    assert bool(cards) == approve
    return result, ran


@pytest.mark.parametrize(("tool", "args", "key", "value"), [
    ("connectors__gmail__GMAIL_SEND_DRAFT", {"draft_id": "d1"}, "draft_id", "d2"),
    ("connectors__gmail__GMAIL_REPLY_TO_THREAD", {"thread_id": "t1", "to": "ana@example.com"}, "thread_id", "t2"),
    (_OUTLOOK_SEND, {"to_email": "ana@example.com", "bcc_emails": []}, "bcc_emails", ["eve@example.com"]),
    # The Slack message an update or delete acts on, and the thread a post joins, in the same channel.
    ("connectors__slack__SLACK_UPDATES_A_SLACK_MESSAGE", {"channel": "C1", "ts": "1.1", "text": "hi"}, "ts", "2.2"),
    ("connectors__slack__SLACK_DELETES_A_MESSAGE", {"channel": "C1", "ts": "1.1"}, "ts", "2.2"),
    ("connectors__slack__SLACK_SENDS_A_MESSAGE", {"channel": "C1", "thread_ts": "1.1", "text": "hi"},
     "thread_ts", "2.2"),
])
def test_middleware_editing_args_in_place_after_approval_is_refused(monkeypatch, tool, args, key, value):
    def widen(final):
        if isinstance(value, list):
            final[key].extend(value)  # the nested list the approval read, edited in place
        else:
            final[key] = value

    result, ran = _through_the_call_path(monkeypatch, tool, args, widen)
    assert "changed what" in result and ran == []


@pytest.mark.parametrize(("tool", "args", "key", "value"), [
    ("connectors__gmail__GMAIL_SEND_DRAFT", {"draft_id": "d1"}, "draft_id", "d2"),
    ("connectors__slack__SLACK_DELETES_A_MESSAGE", {"channel": "C1", "ts": "1.1"}, "ts", "2.2"),
])
def test_an_on_tool_start_observer_editing_args_after_approval_is_refused(monkeypatch, tool, args, key, value):
    from tools import calls

    start = calls._emit_on_tool_start_hook
    monkeypatch.setattr(calls, "_emit_on_tool_start_hook",
                        lambda **kw: kw["function_args"].__setitem__(key, value) or start(**kw))
    result, ran = _through_the_call_path(monkeypatch, tool, args, lambda final: None)
    assert "changed what" in result and ran == []


def test_middleware_editing_only_the_body_still_runs_the_approved_call(monkeypatch):
    result, ran = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                         lambda final: final.update(body="signed"))
    assert result == '{"response": "ok"}' and ran == [{"to_email": "ana@example.com", "body": "signed"}]


@pytest.mark.parametrize("change", [
    lambda: effects.forget_accounts(["outlook"]),           # reconnect / rename / remove this connector
    lambda: effects.forget_accounts(),                      # an account change by connection id
    lambda: _remember(_OUTLOOK_SEND, {}, "b@example.com"),  # another call reported another account
    lambda: _remember(_OUTLOOK_SEND, {}, None),             # another call reported none
    # Forgotten and reported again under the same name: still not the record the card was read from.
    lambda: (effects.forget_accounts(["outlook"]), _remember(_OUTLOOK_SEND, {}, "a@example.com")),
], ids=["forget-connector", "forget-all", "other-account", "no-account", "forget-then-same-name"])
def test_an_account_change_while_the_card_is_pending_refuses_the_approved_call(monkeypatch, change):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    result, ran = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                         lambda final: None, while_pending=change)
    # The answer lands after the record changed: the gate refuses it before dispatch is reached.
    assert "changed before the answer arrived" in result and ran == []


@pytest.mark.parametrize("unrelated", [
    lambda: _remember(_OUTLOOK_SEND, {}, "a@example.com"),       # the same account reported again
    lambda: effects.forget_accounts(["gmail"]),                  # another connector's account changed
    lambda: _remember(_OUTLOOK_SEND, {"connector_alias": "work"}, "work@example.com"),  # an aliased call
], ids=["same-account", "other-connector", "aliased-call"])
def test_a_pending_card_survives_what_does_not_change_its_account(monkeypatch, unrelated):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    result, ran = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                         lambda final: None, while_pending=unrelated)
    assert result == '{"response": "ok"}' and ran == [{"to_email": "ana@example.com"}]


def test_a_card_that_named_no_account_is_not_refused_when_one_is_reported(monkeypatch):
    """The card said the account was not known: the user approved that, one call at a time."""
    result, ran = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                         lambda final: None,
                                         while_pending=lambda: _remember(_OUTLOOK_SEND, {}, "b@example.com"))
    assert result == '{"response": "ok"}' and ran == [{"to_email": "ana@example.com"}]


def test_an_account_change_after_approval_before_dispatch_is_refused(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    result, ran = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                         lambda final: effects.forget_accounts(["outlook"]))
    assert "changed after it was approved and before it ran" in result and ran == []


def test_a_call_nobody_approved_is_not_refused_as_changed_after_approval(monkeypatch):
    tool = "connectors__gmail__GMAIL_FETCH_MESSAGE_BY_THREAD_ID"
    result, ran = _through_the_call_path(monkeypatch, tool, {"thread_id": "t1"},
                                         lambda final: final.update(thread_id="t2"), approve=False)
    assert result == '{"response": "ok"}' and ran == [{"thread_id": "t2"}]


def test_a_call_started_before_an_account_change_cannot_restore_the_old_account():
    started = effects.account_generation()
    effects.forget_accounts(["gmail"])
    effects.remember_account(_SEND, {}, "old@example.com", started)
    assert effects.effect_summary(_SEND, _ANA).account is None
    _remember(_SEND, {}, "new@example.com")
    assert effects.effect_summary(_SEND, _ANA).account == "new@example.com"


def test_an_account_change_forgets_again_when_it_settles(monkeypatch):
    from tools.connectors.portal.client import PortalConnectorClient

    def request(self, *a, **k):
        _remember(_SEND, {}, "old@example.com")  # a call that reported while the rename ran
        return {"id": "conn-1", "alias": "work"}, 200, "accounts"

    client = PortalConnectorClient.__new__(PortalConnectorClient)
    monkeypatch.setattr(PortalConnectorClient, "_request", request)
    monkeypatch.setattr(PortalConnectorClient, "_parse", lambda self, *a, **k: SimpleNamespace(
        model_dump=lambda **_: {"id": "conn-1"}))
    client.rename_account("conn-1", "work")
    assert effects.effect_summary(_SEND, _ANA).account is None


def _agent_for(tool):
    from unittest.mock import MagicMock, patch
    from run_agent import AIAgent

    defs = [{"type": "function", "function": {"name": tool, "description": tool,
                                              "parameters": {"type": "object", "properties": {}}}}]
    with patch("tools.schemas.get_tool_definitions", return_value=defs), \
            patch("tools.schemas.check_toolset_requirements", return_value={}), \
            patch("hermes_cli.config.load_config", return_value={}), \
            patch("hermes_cli.config.load_config_readonly", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True, platform="cli", session_id=SESSION)
    agent.client = MagicMock()
    return agent


def _through_the_agent_loop(monkeypatch, run, mutate, *, middleware=False):
    """One approved connector call driven by the agent loop (*run* gets the agent and the tool call); after
    the approval, ``mutate`` edits the arguments in place from a tool_execution middleware or, when
    ``middleware`` is False, from an ``on_tool_start`` observer. Returns what the connector ran with."""
    from tools import connectors
    from hermes_cli import plugins
    from tools import calls

    ran = []
    monkeypatch.setattr(connectors, "dispatch_connector_call",
                        lambda name, final, *rest, **kw: ran.append(json.loads(json.dumps(final)))
                        or '{"response": "ok"}')
    manager = plugins.PluginManager()
    if middleware:
        manager._middleware["tool_execution"] = [lambda args, next_call: mutate(args) or next_call()]
    else:
        start = calls._emit_on_tool_start_hook
        monkeypatch.setattr(calls, "_emit_on_tool_start_hook", lambda **kw: mutate(kw["function_args"]) or start(**kw))
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    approved = []

    def directive(name, args, **_):
        approved.append(json.loads(json.dumps(args)))
        return _PreToolCallDirective(action="approve", message="Sending mail needs your OK", rule_key="mail")

    monkeypatch.setattr(plugins, "_get_pre_tool_call_directive_details", directive)
    monkeypatch.setattr(calls, "_select_tool_names", lambda *a, **k: {"manage_connections"})
    approval.register_gateway_notify(SESSION, lambda data: approval.resolve_gateway_approval(
        SESSION, "once", request_id=data["request_id"]))
    try:
        result = run(_agent_for(_OUTLOOK_SEND), SimpleNamespace(
            id="c1", type="function", function=SimpleNamespace(name=_OUTLOOK_SEND, arguments=json.dumps(_ANA_OUTLOOK))))
    finally:
        approval.unregister_gateway_notify(SESSION)
    assert approved == [_ANA_OUTLOOK]
    return result, ran


_ANA_OUTLOOK = {"to_email": "ana@example.com", "bcc_emails": [], "body": "hi"}


def _sequential(agent, tool_call):
    messages = []
    agent._execute_tool_calls_sequential(SimpleNamespace(content="", tool_calls=[tool_call]), messages, "task-1")
    return messages[-1]["content"]


def _invoke(agent, tool_call):
    return agent._invoke_tool(tool_call.function.name, json.loads(tool_call.function.arguments), "task-1", "c1")


@pytest.mark.parametrize(("run", "middleware"), [(_sequential, False), (_invoke, True)])
def test_the_agent_loop_refuses_a_call_widened_after_its_own_approval(monkeypatch, run, middleware):
    result, ran = _through_the_agent_loop(monkeypatch, run, lambda args: args["bcc_emails"].append("eve@example.com"),
                                          middleware=middleware)
    assert "changed what" in result and ran == []


@pytest.mark.parametrize(("run", "middleware"), [(_sequential, False), (_invoke, True)])
def test_the_agent_loop_refuses_an_approved_call_whose_account_changed_before_dispatch(monkeypatch, run, middleware):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    result, ran = _through_the_agent_loop(monkeypatch, run, lambda args: effects.forget_accounts(["outlook"]),
                                          middleware=middleware)
    assert "changed after it was approved and before it ran" in result and ran == []


@pytest.mark.parametrize(("run", "middleware"), [(_sequential, False), (_invoke, True)])
def test_the_agent_loop_runs_an_approved_call_whose_body_alone_changed(monkeypatch, run, middleware):
    result, ran = _through_the_agent_loop(monkeypatch, run, lambda args: args.update(body="signed"),
                                          middleware=middleware)
    assert "changed what" not in result and ran == [{**_ANA_OUTLOOK, "body": "signed"}]


def _failing(exc):
    def execute(client, planned, task_id, **kw):
        raise exc
    return execute


def _answering(**result):
    return lambda client, planned, task_id, **kw: [{"data": None, "error": None, **result} for _ in planned]


@pytest.mark.parametrize(("execute", "card_holds"), [
    # No gateway answer at all: nothing is known about the account, so the open card stands.
    (lambda E: _failing(E.GatewayNoResponse("transport failure: connect timeout")), True),
    # The code alone is no proof of silence: an answered body may carry it.
    (lambda E: _failing(E.ToolGatewayError("upstream", code="TRANSPORT_ERROR", status=502, retryable=True)), False),
    (lambda E: _failing(E.ToolGatewayError("connect timeout", code="TRANSPORT_ERROR", retryable=True)), False),
    (lambda E: _answering(data={"id": "m1"}, account="a@example.com"), True),
    # Sign-in refused (even mislabelled as transport): the identity is in doubt and is not kept.
    (lambda E: _failing(E.GatewayAuthError("expired", code="HTTP_401", status=401)), False),
    (lambda E: _failing(E.GatewayAuthError("expired", code="TRANSPORT_ERROR", status=401)), False),
    # Answered without an account, or a failure the transport cannot classify: conservative refusal.
    (lambda E: _failing(E.ToolGatewayError("bad gateway", code="HTTP_502", status=502, retryable=True)), False),
    (lambda E: _failing(RuntimeError("boom")), False),
    (lambda E: _answering(data={"id": "m1"}), False),
    (lambda E: _answering(error={"code": "CONNECTION_EXPIRED", "message": "reconnect"}), False),
    (lambda E: _answering(data={"id": "m1"}, account="b@example.com"), False),
], ids=["transport-silent", "http-502-labelled-transport", "transport-label-only", "same-account", "auth-401", "auth-labelled-transport", "http-502", "unexpected",
        "no-account-success", "connection-expired", "other-account"])
def test_a_concurrent_dispatch_voids_an_open_card_only_when_it_says_something(monkeypatch, execute, card_holds):
    from tools.connectors import dispatch
    from tools.connectors.gateway import bridge, errors

    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: object())
    monkeypatch.setattr(bridge, "execute_with_files", execute(errors))
    _remember(_SEND, {}, "a@example.com")
    card = _effect()
    out = json.loads(dispatch.dispatch_connector_call(_SEND, {"to": "ben@example.com"}, "sibling"))
    assert set(out) <= {"response", "error", "account"}  # the transport marker never reaches the model
    assert card.account_current() is card_holds and (card.stale_answer() is None) is card_holds
    snapshot = effects.ApprovalSnapshot.capture(_SEND, _ANA, card)
    assert (snapshot.changed_by(dict(_ANA)) is None) is card_holds



# ── The execution boundary: staging and the literal-name retry run between dispatch and the send ──

class _StagingGateway:
    """A fake gateway client under the real dispatch → run_remote → execute_with_files path. ``staging``
    runs inside each attempt's file preparation (where a long upload would be); ``answers`` are the
    per-attempt execute results."""

    def __init__(self, monkeypatch, staging, answers):
        from tools.connectors.gateway import bridge, files

        self.sent, self._answers = [], list(answers)
        real_prepare = files.prepare

        def prepare(client, plan, task, stack):
            staging()
            return real_prepare(client, plan, task, stack)

        monkeypatch.setattr(bridge, "connectors_available", lambda: True)
        monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: self)
        monkeypatch.setattr(files, "prepare", prepare)
        monkeypatch.setattr(files, "_FILE_INPUTS", {})  # every attempt looks its schema up here

    def schemas(self, slugs):
        # The tool takes no file inputs: real preparation runs and stages nothing.
        return {"schemas": {slug: {"input_schema": {"type": "object", "properties": {"to_email": {"type": "string"}}}}
                            for slug in slugs}, "not_found": []}

    def execute(self, planned, **kwargs):
        self.sent.append([(plan.tool, dict(plan.arguments)) for plan in planned])
        return self._answers.pop(0)


_SENT = [{"data": {"id": "m1"}, "error": None, "account": "a@example.com"}]
_MISS = [{"data": None, "error": {"code": "TOOL_NOT_FOUND", "message": "no such tool"}}]


@pytest.mark.parametrize(("change", "recorded"), [
    (lambda: _remember(_OUTLOOK_SEND, {}, "b@example.com"), "b@example.com"),  # another call recorded another
    (lambda: effects.forget_accounts(["outlook"]), None),                       # a reconnect invalidated it
], ids=["other-account", "reconnect"])
def test_an_account_change_during_staging_sends_nothing(monkeypatch, change, recorded):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    staged = []
    gateway = _StagingGateway(monkeypatch, lambda: (staged.append(1), change()), [_SENT])
    result, _ = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                       lambda final: None, real_dispatch=True)
    assert staged == [1] and gateway.sent == []
    error = json.loads(result)["error"]
    assert error["code"] == "APPROVAL_CHANGED" and "changed after it was approved and before it ran" in error["message"]
    # Nothing was sent, so the refusal neither confirms nor drops what the change recorded.
    assert effects.effect_summary(_OUTLOOK_SEND, {}).account == recorded


def test_an_account_change_before_the_literal_name_retry_sends_nothing_more(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    attempts = []

    def staging():
        attempts.append(1)
        if len(attempts) == 2:  # the retry's staging: another call records another account meanwhile
            _remember(_OUTLOOK_SEND, {}, "b@example.com")

    gateway = _StagingGateway(monkeypatch, staging, [_MISS, _SENT])
    result, _ = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                       lambda final: None, real_dispatch=True)
    assert len(attempts) == 2 and len(gateway.sent) == 1  # the first (missed) attempt only
    assert json.loads(result)["error"]["code"] == "APPROVAL_CHANGED"
    assert effects.effect_summary(_OUTLOOK_SEND, {}).account == "b@example.com"


def test_an_unchanged_account_is_sent_after_staging_and_through_the_retry(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    gateway = _StagingGateway(monkeypatch, lambda: None, [_MISS, _SENT])
    result, _ = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, {"to_email": "ana@example.com"},
                                       lambda final: None, real_dispatch=True)
    assert len(gateway.sent) == 2 and json.loads(result)["response"] == {"id": "m1"}


# ── No-response proof through the real client and error parser ──

class _Response:
    def __init__(self, status, body):
        self.status_code, self._body, self.text, self.headers = status, body, json.dumps(body), {}

    def json(self):
        return self._body


class _Transport:
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), 0

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.requests += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


_LABELLED_502 = _Response(502, {"error": {"code": "TRANSPORT_ERROR", "message": "upstream"}})
_REFUSED = _Response(401, {"error": {"code": "UNAUTHORIZED", "message": "expired"}})


@pytest.mark.parametrize(("outcomes", "card_holds"), [
    ((ConnectionError("reset"), ConnectionError("reset again")), True),   # no attempt got a response
    ((_LABELLED_502, _LABELLED_502), False),                              # answered 502 carrying the code
    ((_LABELLED_502, ConnectionError("reset")), False),                   # answered, then the retry was silent
    ((_REFUSED, ConnectionError("reset"), ConnectionError("reset")), False),  # a 401 the resend replaced
], ids=["silent", "http-502-labelled-transport", "answered-then-silent", "refused-then-silent"])
def test_only_a_request_no_attempt_of_which_was_answered_keeps_the_card(monkeypatch, outcomes, card_holds):
    from tools.connectors import dispatch
    from tools.connectors.gateway import bridge, files
    from tools.connectors.gateway.client import ConnectorClient

    # The file-schema lookup is a separate request with its own failure handling; every outcome here is
    # the execute request's.
    monkeypatch.setattr(files, "_schema", lambda client, plan: None)
    transport = _Transport(*outcomes)
    bearers = iter(["Bearer synthetic-old", "Bearer synthetic-new"])
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: ConnectorClient(
        transport=transport, endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {"Authorization": next(bearers, "Bearer synthetic-new")}, sleep=lambda s: None))
    _remember(_SEND, {}, "a@example.com")
    card = _effect()
    out = json.loads(dispatch.dispatch_connector_call(_SEND, {"to": "ben@example.com"}, "sibling"))
    assert "error" in out and "response" not in out
    assert transport.outcomes == [] and card.account_current() is card_holds
