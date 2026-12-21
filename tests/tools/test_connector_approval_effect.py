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
    monkeypatch.setattr(effects, "_forgets", {})
    monkeypatch.setattr(effects, "_versions", {})
    monkeypatch.setattr(effects, "_cleared", 0)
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
    effects.remember_account(name, args, account, effects.account_generation(name))


def _sibling_call(name, args, card_args=None):
    """The open card for *name* (on *card_args*, else *args*), then another call of it through
    dispatch with no approval: what that call's outcome does to the card."""
    from tools.connectors import dispatch

    card = effects.effect_summary(name, card_args or args)
    assert card is not None
    return card, json.loads(dispatch.dispatch_connector_call(name, args, "sibling"))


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
    started = effects.account_generation(_SEND)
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
    from tools.connectors.gateway import bridge, errors

    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: object())
    monkeypatch.setattr(bridge, "execute_with_files", execute(errors))
    _remember(_SEND, {}, "a@example.com")
    card, out = _sibling_call(_SEND, {"to": "ben@example.com"}, card_args=_ANA)
    assert set(out) <= {"response", "error", "account"}  # the transport marker never reaches the model
    assert card.account_current() is card_holds and (card.stale_answer() is None) is card_holds
    snapshot = effects.ApprovalSnapshot.capture(_SEND, _ANA, card)
    assert (snapshot.changed_by(dict(_ANA)) is None) is card_holds



# ── The execution boundary: every execute transmission rechecks the approved account ──

_GATEWAY = "https://tool-gateway.test"
_NO_FILES = {"type": "object", "properties": {"to_email": {"type": "string"}, "to": {"type": "string"}}}


class _Response:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.text, self.headers = status, body, json.dumps(body), headers or {}

    def json(self):
        return self._body


class _Wire:
    """The gateway's connector routes behind a real :class:`ConnectorClient`. ``schemas`` answers with
    *schema* (or raises/returns each of *schema_outcomes* in turn); every execute transmission takes the
    next of *outcomes*: a response, an exception to raise, or a callable run then answered by its result."""

    def __init__(self, *outcomes, schema=_NO_FILES, schema_outcomes=(), stage=None):
        self.outcomes, self.schema, self.schema_outcomes, self.stage = list(outcomes), schema, list(schema_outcomes), stage
        self.executes, self.routes, self.keys = [], [], []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        route = url.removeprefix(f"{_GATEWAY}/v1/connectors/")
        self.routes.append(route)
        if route == "schemas":
            if self.schema_outcomes:
                return self._answer(self.schema_outcomes.pop(0))
            return _Response(200, {"schemas": {slug: {"connector": slug.split("_")[0].lower(), "tool": slug,
                                                      "inputSchema": self.schema} for slug in json["tools"]}})
        if route == "files/stage":
            return _Response(200, self.stage)
        self.executes.append(json)
        self.keys.append((headers or {}).get("x-idempotency-key"))
        return self._answer(self.outcomes.pop(0))

    @staticmethod
    def _answer(outcome):
        if callable(outcome) and not isinstance(outcome, _Response):
            outcome = outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _real_client(monkeypatch, wire, *, bearers=None, sleep=lambda seconds: None, storage=None, legacy=False):
    """Route the real dispatch → run_remote → execute_with_files → ConnectorClient path to *wire*."""
    import httpx

    from tools.connectors.gateway import bridge, client as client_mod, files
    from tools.connectors.gateway.client import ConnectorClient

    bearers = bearers or (lambda url: {"Authorization": "Bearer synthetic"})
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", {_GATEWAY} if legacy else set())
    monkeypatch.setattr(files, "_FILE_INPUTS", {})  # a cold schema cache: every attempt looks it up
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    factory = None if storage is None else (lambda: httpx.Client(transport=storage, trust_env=False))
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: ConnectorClient(
        transport=wire, endpoint_resolver=lambda: _GATEWAY, header_provider=bearers, sleep=sleep,
        storage_factory=factory))


def _sent(account="a@example.com"):
    return _Response(200, {"result": {"connector": "outlook", "tool": "OUTLOOK_SEND_EMAIL", "data": {"id": "m1"},
                                      "account": account}})


def _legacy(error=None, account="a@example.com"):
    result = {"index": 0, "connector": "outlook", "tool": "OUTLOOK_SEND_EMAIL", "data": None if error else {"id": "m1"},
              "account": account}
    if error:
        result["error"] = {"code": error, "message": "no such tool"}
    return _Response(200, {"results": [result], "successCount": 0 if error else 1, "errorCount": 1 if error else 0})


_MISS = _Response(404, {"code": "TOOL_NOT_FOUND", "message": "no such tool", "family": "product"})
_SINGLE_FORM_REJECTED = _Response(400, {"error": {"code": "VALIDATION_ERROR", "message": "tools: Required"}})
_LABELLED_502 = _Response(502, {"error": {"code": "TRANSPORT_ERROR", "message": "upstream"}})
_REFUSED = _Response(401, {"error": {"code": "UNAUTHORIZED", "message": "expired"}})


def _approved_send(monkeypatch, args=None):
    result, _ = _through_the_call_path(monkeypatch, _OUTLOOK_SEND, args or {"to_email": "ana@example.com"},
                                       lambda final: None, real_dispatch=True)
    return json.loads(result)


def _recorded():
    return effects.effect_summary(_OUTLOOK_SEND, {}).account


def _to_b():
    _remember(_OUTLOOK_SEND, {}, "b@example.com")


def _then(change, response):
    return lambda: (change(), response)[1]


def _retry_backoff(monkeypatch, change):
    wire = _Wire(_Response(429, {"error": {"code": "RATE_LIMITED", "message": "slow"}}, {"Retry-After": "1"}), _sent())
    _real_client(monkeypatch, wire, sleep=lambda seconds: change())
    return wire


def _retry_503(monkeypatch, change):
    wire = _Wire(_then(change, _Response(503, {"error": {"code": "UNAVAILABLE", "message": "busy"}})), _sent())
    _real_client(monkeypatch, wire)
    return wire


def _bearer_refresh(monkeypatch, change):
    wire = _Wire(_REFUSED, _sent())

    def provider(url):
        if not wire.executes:  # the schema lookup and the first execute
            return {"Authorization": "Bearer synthetic-old"}
        change()  # the sign-in is refreshed after the 401
        return {"Authorization": "Bearer synthetic-new"}
    _real_client(monkeypatch, wire, bearers=provider)
    return wire


def _legacy_fallback(monkeypatch, change):
    wire = _Wire(_then(change, _SINGLE_FORM_REJECTED), _legacy())
    _real_client(monkeypatch, wire)
    return wire


def _literal_retry(monkeypatch, change):  # a miss answered without an account, then the literal-name retry
    wire = _Wire(_then(change, _MISS), _sent())
    _real_client(monkeypatch, wire)
    return wire


def _failed_then_resent(failure):
    """A first execute that fails in transport (*failure* builds the exception), then the retry."""
    def build(monkeypatch, change):
        wire = _Wire(_then(change, failure()), _sent())
        _real_client(monkeypatch, wire)
        return wire
    return build



def _chunked():
    import requests

    return requests.exceptions.ChunkedEncodingError("cut off")


def _refused_connect():
    """What ``requests`` raises for a refused connection: no request byte left, so no answer exists."""
    import requests
    from urllib3.exceptions import MaxRetryError, NewConnectionError

    reason = NewConnectionError(None, "Failed to establish a new connection: [Errno 111] Connection refused")
    return requests.ConnectionError(MaxRetryError(None, "/v1/connectors/execute", reason))


def _connect_timeout():
    import requests

    return requests.ConnectTimeout("connect timed out")


def _response_bearing_connection_error(status=200):
    """A status arrived and its body was lost (a 200 by default: the call ran, its reply did not arrive)."""
    import requests

    return requests.ConnectionError("broken mid-body", response=_Response(status, {}))


def _read_timeout():
    import requests

    return requests.ReadTimeout("read timed out")


# Each builds a wire whose first execute is answered and whose next transmission is a resend; the
# account *change* runs while the client waits to resend.
_RESENDS = {"retry-backoff": _retry_backoff, "retry-503": _retry_503, "bearer-refresh": _bearer_refresh,
            "legacy-fallback": _legacy_fallback, "literal-retry": _literal_retry,
            "transient-retry": _failed_then_resent(_chunked),
            "reset-retry": _failed_then_resent(lambda: ConnectionError("reset")),
            "timeout-retry": _failed_then_resent(_read_timeout),
            "oserror-retry": _failed_then_resent(lambda: OSError("broken pipe")),
            "lost-200-retry": _failed_then_resent(_response_bearing_connection_error),
            "refused-connect-retry": _failed_then_resent(_refused_connect),
            "connect-timeout-retry": _failed_then_resent(_connect_timeout)}
_RESEND_PATHS = list(_RESENDS)
# The resends whose earlier transmission was answered with a refusal of the request itself (a 429,
# a refused bearer, a rejected single-call form, a miss) or proven never to connect: the call never
# ran. Every other earlier transmission (cut off, reset, read timeout, answered 5xx, a 200 whose body
# was lost) may have run it.
_NEVER_RAN = {"retry-backoff", "bearer-refresh", "legacy-fallback", "literal-retry", "refused-connect-retry",
              "connect-timeout-retry"}


@pytest.mark.parametrize("path", _RESEND_PATHS)
def test_an_account_change_before_a_resend_sends_nothing_more(monkeypatch, path):
    from tools.connectors.gateway import errors

    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _RESENDS[path](monkeypatch, _to_b)
    out = _approved_send(monkeypatch)
    error = out["error"]
    assert len(wire.executes) == 1 and wire.outcomes  # the resend never left the client
    assert set(out) == {"error"} and "account_unreported" not in error
    if path in _NEVER_RAN:
        assert error["code"] == "APPROVAL_CHANGED" and "changed after it was approved and before it ran" in error["message"]
        assert "hint" not in error
    else:  # only the replay was stopped: never reported as a call that did not run
        assert error == {"code": errors.REPLAY_STOPPED_CODE, "message": errors.REPLAY_STOPPED_MESSAGE,
                         "hint": errors.REPLAY_STOPPED_HINT}
        assert "before it ran" not in error["message"] and "may have completed" in error["message"]
        assert "Do NOT retry or resubmit it" in error["message"]
        assert error["hint"].startswith("Check whether the original action took effect")
    assert _recorded() == "b@example.com"  # the refusal does not overwrite what the change recorded


@pytest.mark.parametrize("first", [_refused_connect, _connect_timeout], ids=["refused", "connect-timeout"])
@pytest.mark.parametrize("then", [_connect_timeout, _refused_connect], ids=["connect-timeout", "refused"])
def test_a_legacy_fallback_after_proof_nothing_ran_is_refused_as_changed_before_it_ran(monkeypatch, first, then):
    """Two single-call sends proven never to run, the legacy array send, then another call records B
    before the legacy retry: the guard refuses it, and the call never ran."""
    wire = _Wire(first(), _SINGLE_FORM_REJECTED, _then(_to_b, then()), _legacy())
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 3 and len(wire.outcomes) == 1  # the legacy retry never left the client
    assert set(out) == {"error"} and _recorded() == "b@example.com"  # the newer record stands
    assert out["error"]["code"] == "APPROVAL_CHANGED" and "hint" not in out["error"]
    assert "may have completed" not in json.dumps(out)


# ── A fallback is a fresh-key request: never sent while an earlier send may have run the call ──

def _tool(body):
    return (body.get("call") or body["tools"][0])["tool"]


_UNCERTAIN_FIRSTS = {"lost-200": _response_bearing_connection_error, "reset": lambda: ConnectionError("reset"),
                     "read-timeout": _read_timeout,
                     "answered-503": lambda: _Response(503, {"error": {"code": "UNAVAILABLE", "message": "busy"}})}
_PROVEN_FIRSTS = {"refused-connect": _refused_connect, "connect-timeout": _connect_timeout}
# The answer that invites each fallback, whether the origin is already known to want the array form, and
# what the fallback would get.
_FALLBACKS = {"legacy-form": (_SINGLE_FORM_REJECTED, False, _legacy()),
              "literal": (_MISS, False, _sent()),
              "legacy-literal": (_legacy("TOOL_NOT_FOUND", account=None), True, _legacy())}


def _fallback_after(monkeypatch, first, fallback, change):
    invite, legacy, answer = _FALLBACKS[fallback]
    wire = _Wire(first(), _then(change, invite), answer)
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    return wire, _approved_send(monkeypatch)


@pytest.mark.parametrize("first", list(_UNCERTAIN_FIRSTS))
@pytest.mark.parametrize("fallback", list(_FALLBACKS))
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_no_fallback_is_sent_after_a_send_that_may_have_run(monkeypatch, first, fallback, changed):
    """A lost 200, a reset, a read timeout or an answered 503, then the same-key retry answered with a
    miss or a rejected single-call form. That answer refused only its own transmission: the fallback
    (a different body under a fresh key) is never sent, and the outcome is reported unknown. Only an
    account change is blamed; the newer record stands. With the account unchanged, the answer that
    invited the fallback named no account, so the old record is dropped: it is not reused for a grant."""
    from tools.connectors.gateway import client as client_mod, errors

    wire, out = _fallback_after(monkeypatch, _UNCERTAIN_FIRSTS[first], fallback, _to_b if changed else lambda: None)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the send and its retry; no fallback
    assert wire.keys[0] and wire.keys == [wire.keys[0]] * 2 and wire.executes[0] == wire.executes[1]
    message = errors.REPLAY_STOPPED_MESSAGE if changed else errors.FALLBACK_WITHHELD_MESSAGE
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": message, "hint": errors.REPLAY_STOPPED_HINT}}
    if not changed:  # nothing about the account changed, so nothing blames it
        assert "account" not in json.dumps(out).lower() and "approved" not in json.dumps(out)
    assert "earlier_send_uncertain" not in json.dumps(out) and "account_unreported" not in json.dumps(out)
    assert _recorded() == ("b@example.com" if changed else None)
    # A form rejection after an answer that may have run is no proof the origin is old: not remembered.
    assert client_mod._LEGACY_EXECUTE_ORIGINS == ({_GATEWAY} if _FALLBACKS[fallback][1] else set())


@pytest.mark.parametrize("first", list(_PROVEN_FIRSTS))
@pytest.mark.parametrize("fallback", list(_FALLBACKS))
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_a_fallback_after_a_send_proven_never_to_run_is_sent_under_a_fresh_key(monkeypatch, first, fallback, changed):
    """The positive control: the first send never connected and the retry was refused outright, so
    nothing ran and the fallback goes under its own key. A change before it is refused as before it ran."""
    from tools.connectors.gateway import client as client_mod

    wire, out = _fallback_after(monkeypatch, _PROVEN_FIRSTS[first], fallback, _to_b if changed else lambda: None)
    assert wire.keys[0] and wire.keys[:2] == [wire.keys[0]] * 2 and wire.executes[0] == wire.executes[1]
    assert client_mod._LEGACY_EXECUTE_ORIGINS == ({_GATEWAY} if fallback != "literal" else set())
    if changed:
        assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the guard refused the fallback
        assert set(out) == {"error"} and out["error"]["code"] == "APPROVAL_CHANGED" and "hint" not in out["error"]
        assert _recorded() == "b@example.com"
        return
    assert len(wire.executes) == 3 and not wire.outcomes and wire.keys[2] not in wire.keys[:2]
    assert out == {"response": {"id": "m1"}, "account": "a@example.com"} and _recorded() == "a@example.com"
    if fallback == "legacy-form":
        assert "call" in wire.executes[0] and "tools" in wire.executes[2]
        assert _tool(wire.executes[2]) == _tool(wire.executes[0])
    else:  # the literal name, after the conventional prefix missed
        assert _tool(wire.executes[2]) == "OUTLOOK_SEND_EMAIL" != _tool(wire.executes[0])


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call-miss", "legacy-miss"])
def test_an_unapproved_call_gets_no_fallback_after_an_uncertain_send_and_no_private_mark(monkeypatch, legacy):
    """No approval guard at all: the fallback is still withheld, and the bridge's own entries (before
    dispatch filters them) carry neither the uncertainty mark nor any fallback state."""
    from tools.connectors.gateway import bridge, errors, merge

    miss = _legacy("TOOL_NOT_FOUND", account=None) if legacy else _MISS
    wire = _Wire(_read_timeout(), miss, _legacy() if legacy else _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    planned = merge.partition_calls([{"name": _OUTLOOK_SEND, "arguments": {"to_email": "ana@example.com"}}]).remote
    entries = bridge.run_remote(planned, "call-1", availability=None, client_factory=None)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    # The miss was answered and named no account: the withheld fallback is an answered failure for dispatch.
    assert entries == [{"index": 0, "name": _OUTLOOK_SEND, "error": {
        "code": "OUTCOME_UNKNOWN", "message": errors.FALLBACK_WITHHELD_MESSAGE, "hint": errors.REPLAY_STOPPED_HINT}}]


@pytest.mark.parametrize(("reported", "changed"), [("b@example.com", True), ("a@example.com", False)],
                         ids=["reports-another-account", "reports-the-approved-account"])
def test_an_account_bearing_miss_after_a_send_that_may_have_run_gets_no_literal_retry(monkeypatch, reported, changed):
    """A read timeout, then the same-key retry's array-form miss names an account. The miss's account
    is recorded first, so only a changed one is blamed; the literal retry is never sent either way."""
    from tools.connectors.gateway import errors

    wire = _Wire(_read_timeout(), _legacy("TOOL_NOT_FOUND", account=reported), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1 and wire.keys == [wire.keys[0]] * 2
    message = errors.REPLAY_STOPPED_MESSAGE if changed else errors.FALLBACK_WITHHELD_MESSAGE
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": message, "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() == reported


@pytest.mark.parametrize(("failure", "maybe_ran"), [
    (lambda: _response_bearing_connection_error(401), False),  # a refusal of the request itself, body lost
    (lambda: _response_bearing_connection_error(429), False),
    (lambda: _response_bearing_connection_error(200), True),   # answered as run, body lost
    (lambda: _response_bearing_connection_error(502), True),
    (_refused_connect, False),                      # proven never connected
    (_connect_timeout, False),
    (_read_timeout, True),                                     # connected, then cut off
    (lambda: ConnectionError("reset"), True),
], ids=["lost-401", "lost-429", "lost-200", "lost-502", "refused-connect", "connect-timeout", "read-timeout", "reset"])
@pytest.mark.parametrize("earlier", [False, True], ids=["first", "after-uncertain"])
def test_a_failed_transmission_may_have_run_only_without_a_4xx_or_proof_it_never_connected(
        failure, maybe_ran, earlier):
    from tools.connectors.gateway import client as client_mod
    from tools.connectors.gateway.errors import ToolGatewayError

    wire = _Wire(failure())
    attempts = client_mod._Attempts(maybe_ran=earlier)
    client = client_mod.ConnectorClient(transport=wire, endpoint_resolver=lambda: _GATEWAY)
    try:
        client._transmit("POST", f"{_GATEWAY}/v1/connectors/execute", {}, {}, timeout=1.0, retry_transport=True,
                         attempts=attempts)
    except ToolGatewayError:
        pass
    assert attempts.maybe_ran is (maybe_ran or earlier)  # earlier uncertainty is never cleared
    assert attempts.last_unresolved is maybe_ran  # this transmission's own evidence, whatever came before


@pytest.mark.parametrize("path", _RESEND_PATHS)
def test_an_unchanged_account_is_resent(monkeypatch, path):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _RESENDS[path](monkeypatch, lambda: None)
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and not wire.outcomes and out["response"] == {"id": "m1"}


@pytest.mark.parametrize(("change", "recorded"), [
    (_to_b, "b@example.com"),                             # another call recorded another account
    (lambda: effects.forget_accounts(["outlook"]), None),  # a reconnect invalidated it
], ids=["other-account", "reconnect"])
def test_an_account_change_during_staging_sends_nothing(monkeypatch, change, recorded):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema_outcomes=[_then(change, _Response(200, {"schemas": {
        "OUTLOOK_OUTLOOK_SEND_EMAIL": {"connector": "outlook", "tool": "OUTLOOK_OUTLOOK_SEND_EMAIL",
                                       "inputSchema": _NO_FILES}}}))])
    _real_client(monkeypatch, wire)
    error = _approved_send(monkeypatch)["error"]
    assert wire.routes == ["schemas"] and wire.executes == []
    assert error["code"] == "APPROVAL_CHANGED"
    assert _recorded() == recorded


# ── The literal-name retry keeps what its answered miss said about the account ──

def test_an_account_a_miss_reports_stops_the_literal_retry(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_legacy("TOOL_NOT_FOUND", account="b@example.com"), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    error = _approved_send(monkeypatch)["error"]
    assert len(wire.executes) == 1 and error["code"] == "APPROVAL_CHANGED"
    assert _recorded() == "b@example.com"


@pytest.mark.parametrize(("miss", "legacy"), [
    (_MISS, False),                                    # a single-call miss answered with no account
    (_legacy("TOOL_NOT_FOUND", account=None), True),   # the array form's miss, no account either
], ids=["single-call-miss", "legacy-miss"])
@pytest.mark.parametrize("cut_off", ["lost-200", "chunked"])
def test_a_stopped_replay_of_the_literal_retry_keeps_the_newer_account(monkeypatch, miss, legacy, cut_off):
    """The miss was answered with no account, so an unanswered literal retry would drop the record. A
    stopped replay is not that: the guard refused it because account B was recorded meanwhile, so the
    record must stay B (clearing it would let the next card ask with no account, and B is the newest
    evidence), and the result must not read as a call that never ran."""
    from tools.connectors.gateway import errors

    failure = _response_bearing_connection_error() if cut_off == "lost-200" else _chunked()
    wire = _Wire(miss, _then(_to_b, failure), _legacy() if legacy else _sent())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and len(wire.outcomes) == 1  # the miss, the cut-off literal send; no replay
    assert out == {"error": {"code": errors.REPLAY_STOPPED_CODE, "message": errors.REPLAY_STOPPED_MESSAGE,
                             "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() == "b@example.com"


def test_a_miss_reporting_the_approved_account_is_retried(monkeypatch):
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_legacy("TOOL_NOT_FOUND"), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    out = _approved_send(monkeypatch)
    assert len(wire.executes) == 2 and out["response"] == {"id": "m1"} and _recorded() == "a@example.com"


@pytest.mark.parametrize(("miss", "legacy", "recorded"), [
    # The miss reported another account and the retry got no response: the record is the miss's.
    (_legacy("TOOL_NOT_FOUND", account="b@example.com"), True, "b@example.com"),
    # The miss was answered without an account: the request as a whole was, so the record is dropped.
    (_MISS, False, None),
], ids=["miss-reports-account", "miss-without-account"])
def test_an_answered_miss_then_a_silent_retry_keeps_the_miss_evidence(monkeypatch, miss, legacy, recorded):
    wire = _Wire(miss, _refused_connect(), _refused_connect())
    _real_client(monkeypatch, wire, legacy=legacy)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert "error" in out and not wire.outcomes
    assert _recorded() == recorded and card.account_current() is False


# ── No-response proof through the real client transport ──

def _http_error(status):
    import requests

    return requests.HTTPError("answered", response=_Response(status, {}))








@pytest.mark.parametrize(("outcomes", "card_holds"), [
    ((_refused_connect(), _refused_connect()), True),                    # no attempt ever connected
    ((_connect_timeout(), _refused_connect()), True),
    # A reset or read timeout may cut off a status line already read: no proof of silence.
    ((ConnectionError("reset"), ConnectionError("reset again")), False),
    ((TimeoutError("read"), TimeoutError("read")), False),
    ((_connect_timeout(), _read_timeout()), False),
    ((_LABELLED_502, _LABELLED_502), False),                              # answered 502 carrying the code
    ((_LABELLED_502, _refused_connect()), False),                         # answered, then the retry was silent
    ((_REFUSED, _refused_connect(), _refused_connect()), False),          # a 401 the resend replaced
    ((_SINGLE_FORM_REJECTED, _refused_connect(), _refused_connect()), False),  # answered, then legacy silent
    ((RuntimeError("transport bug"),), False),                            # unexpected: no proof, not retried
    ((_http_error(502), _http_error(502)), False),                        # an exception carrying a response
    ((_response_bearing_connection_error(), _refused_connect()), False),
    ((_response_bearing_connection_error(401),), False),                  # a refused sign-in: not retried
    # Transient but ambiguous: retried once under the same key, and never proof of silence.
    ((_chunked(), _refused_connect()), False),
    ((OSError("broken pipe"), _refused_connect()), False),
    ((_refused_connect(), _chunked()), False),
], ids=["silent", "connect-timeout-then-silent", "reset", "timeout", "connect-then-read-timeout",
        "http-502-labelled-transport", "answered-then-silent", "refused-then-silent", "legacy-fallback-then-silent",
        "unexpected", "response-bearing", "response-bearing-connection-error", "response-bearing-401",
        "chunked-then-silent", "oserror-then-silent", "silent-then-chunked"])
def test_only_a_request_no_attempt_of_which_was_answered_keeps_the_card(monkeypatch, outcomes, card_holds):
    from tools.connectors.gateway import files

    # The file-schema lookup is a separate request with its own regression below.
    monkeypatch.setattr(files, "_schema", lambda client, plan: None)
    bearers = iter(["Bearer synthetic-old", "Bearer synthetic-new"])
    wire = _Wire(*outcomes)
    _real_client(monkeypatch, wire, bearers=lambda url: {"Authorization": next(bearers, "Bearer synthetic-new")})
    _remember(_SEND, {}, "a@example.com")
    card, out = _sibling_call(_SEND, {"to": "ben@example.com"}, card_args=_ANA)
    assert "error" in out and "response" not in out and set(out) <= {"error", "account"}
    assert wire.outcomes == [] and card.account_current() is card_holds


@pytest.mark.parametrize(("schema_outcomes", "card_holds"), [
    ((_refused_connect(), _refused_connect()), True),                   # proven silent: the card stands
    ((_LABELLED_502, _LABELLED_502), False),                             # answered
    ((RuntimeError("transport bug"),), False),                           # no proof of silence
], ids=["silent", "answered", "unexpected"])
def test_a_cold_schema_lookup_failure_treats_the_card_like_a_send_failure(monkeypatch, schema_outcomes, card_holds):
    wire = _Wire(_sent(), schema_outcomes=schema_outcomes)
    _real_client(monkeypatch, wire)
    _remember(_SEND, {}, "a@example.com")
    card, out = _sibling_call(_SEND, {"to": "ben@example.com"}, card_args=_ANA)
    assert out["error"]["code"] == "TRANSPORT_ERROR" and set(out) == {"error"}
    assert wire.executes == [] and wire.schema_outcomes == []
    assert card.account_current() is card_holds


# ── A real attachment staged before a refusal: uploaded, unwound, never executed ──

_ATTACHING = {"type": "object", "properties": {
    "to_email": {"type": "string"},
    "attachment": {"$ref": "#/$defs/File"}},
    "$defs": {"File": {"type": "object", "file_uploadable": True, "description": "A file.",
                       "properties": {"name": {"type": "string"}, "mimetype": {"type": "string"},
                                      "s3key": {"type": "string"}}}}}
_UPLOAD_URL = "https://region-2.storage.example.test/put?X-Amz-Signature=abc"
_PDF = b"%PDF-1.4 local"
_PDF_SHA = "624a66fbcb4d9419cb47ddc87ece7d9619c3dd48bdb68668ee59d9a5ddf9f02a"
_STAGED = {"stageId": "stg_0123456789ABCDEFGHIJKLMNOP", "expiresAt": "2026-10-14T00:05:00Z",
           "manifestSha256": "e4726360463ca84807a890c2a25d764f0868919ebbfd40bb23f05cf0885602b2",
           "uploads": [{"path": "q3.pdf", "sha256": _PDF_SHA, "uploadUrl": _UPLOAD_URL,
                        "headers": {"Content-Type": "application/pdf"}}], "present": [],
           "descriptor": {"name": "q3.pdf", "mimetype": "application/pdf", "s3key": "k1"}}


@pytest.fixture
def _local_files(monkeypatch):
    from tools import terminal_tool

    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    for name in ("HERMES_MEDIA_DELIVERY_STRICT", "TERMINAL_ENV", "TERMINAL_DOCKER_VOLUMES", "TERMINAL_CWD"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("change", [_to_b, lambda: None], ids=["changed-during-upload", "unchanged"])
def test_a_local_attachment_is_uploaded_but_the_call_is_not_run_after_an_account_change(
        monkeypatch, tmp_path, _local_files, change):
    import httpx

    puts = []

    def storage(request):
        puts.append(request.content)
        change()  # another call records another account while the attachment uploads
        return httpx.Response(200)

    pdf = tmp_path / "q3.pdf"
    pdf.write_bytes(_PDF)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema=_ATTACHING, stage=_STAGED)
    _real_client(monkeypatch, wire, storage=httpx.MockTransport(storage))
    out = _approved_send(monkeypatch, {"to_email": "ana@example.com", "attachment": str(pdf)})
    assert puts == [_PDF] and wire.routes[:2] == ["schemas", "files/stage"]
    if change is _to_b:
        assert wire.executes == [] and out["error"]["code"] == "APPROVAL_CHANGED"
    else:
        assert len(wire.executes) == 1 and wire.executes[0]["call"]["arguments"]["attachment"] == _STAGED["descriptor"]


def test_a_device_transfer_is_closed_when_the_staged_call_is_refused(monkeypatch, _local_files):
    from contextlib import contextmanager

    from tools.connectors.gateway import files

    lifecycle = []

    def device(request):
        lifecycle.append(request["operation"])
        if request["operation"] == "scan":
            return {"files": [{"path": "q3.pdf", "size": len(_PDF), "sha256": _PDF_SHA,
                               "mimetype": "application/pdf"}], "skipped": []}
        _to_b()  # the account changes while the device uploads
        return {}

    @contextmanager
    def transfer(task, name, paths):
        lifecycle.append("open")
        try:
            yield device
        finally:
            lifecycle.append("closed")

    monkeypatch.setattr(files, "device_transfer", transfer)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema=_ATTACHING, stage=_STAGED)
    _real_client(monkeypatch, wire)
    out = _approved_send(monkeypatch, {"to_email": "ana@example.com", "attachment": "/Users/me/q3.pdf",
                                       "device": "user"})
    assert lifecycle == ["open", "scan", "upload", "closed"]
    assert wire.executes == [] and out["error"]["code"] == "APPROVAL_CHANGED"


# ── The production requests transport, behind an in-memory adapter (no sockets) ──

class _StalledBody(io.RawIOBase):
    def readable(self):
        return True

    def readinto(self, buffer):
        raise TimeoutError("read timed out")


class _Adapter:
    """A synthetic ``requests`` adapter: each transmission takes the next ``(status, headers, body)``;
    a body of ``None`` sends the status and headers, then times out reading the body, and an exception
    is raised as the transport failure. *after_send* runs once each transmission is answered."""

    def __init__(self, *answers, after_send=lambda: None):
        self.answers, self.after_send, self.sent = list(answers), after_send, []

    def send(self, request, **kwargs):
        import urllib3
        from requests.adapters import HTTPAdapter

        self.sent.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            self.after_send()
            raise answer
        status, headers, body = answer
        raw = urllib3.HTTPResponse(body=_StalledBody() if body is None else io.BytesIO(body), headers=headers,
                                   status=status, preload_content=False, decode_content=False)
        self.after_send()
        return HTTPAdapter().build_response(request, raw)

    def close(self):
        pass


def _production_client(monkeypatch, adapter, origin=_GATEWAY):
    """The real default transport (``requests`` sessions) with every transmission answered by *adapter*
    (``None`` keeps the real adapter, for a test that scripts the sockets instead)."""
    import requests

    from tools.connectors.gateway import bridge, client as client_mod, files
    from tools.connectors.gateway.client import ConnectorClient

    if adapter is not None:
        monkeypatch.setattr(requests.Session, "get_adapter", lambda self, url: adapter)
    monkeypatch.setattr(client_mod, "_LEGACY_EXECUTE_ORIGINS", set())
    monkeypatch.setattr(files, "_schema", lambda client, plan: None)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda *a, **k: ConnectorClient(
        endpoint_resolver=lambda: origin, header_provider=lambda url: {"Authorization": "Bearer synthetic"},
        sleep=lambda seconds: None))


_JSON = {"Content-Type": "application/json"}
_OK = json.dumps(_sent()._body).encode()


@pytest.mark.parametrize(("answers", "posts", "card_holds"), [
    # Headers arrive, then the body read times out: the status is evidence, never silence.
    (((401, _JSON, None),), 1, False),                        # a refused sign-in is not resent
    (((502, _JSON, None), (502, _JSON, None)), 2, False),      # retried once, still answered
    (((200, _JSON, None), (200, _JSON, _OK)), 2, True),        # retried under the same key, replayed
], ids=["401-then-body-timeout", "502-then-body-timeout", "200-then-body-timeout-then-replay"])
def test_a_body_that_fails_after_the_status_arrived_is_not_read_as_silence(monkeypatch, answers, posts, card_holds):
    adapter = _Adapter(*answers)
    _production_client(monkeypatch, adapter)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(adapter.sent) == posts and not adapter.answers
    assert len({request.headers["x-idempotency-key"] for request in adapter.sent}) == 1
    assert ("response" in out) is card_holds and card.account_current() is card_holds


@pytest.mark.parametrize("redirect", [307, 308])
def test_an_execute_redirect_is_not_followed_past_the_account_check(monkeypatch, redirect):
    from tools.connectors.gateway import errors

    adapter = _Adapter((redirect, {"Location": f"{_GATEWAY}/v1/connectors/execute"}, b""), (200, _JSON, _OK),
                       after_send=_to_b)  # another call records account B once the first POST is answered
    _production_client(monkeypatch, adapter)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert [request.method for request in adapter.sent] == ["POST"] and len(adapter.answers) == 1
    # A redirect read whole carries no result for the call, so its outcome is unknown, never a retry.
    assert out == {"error": {"code": "OUTCOME_UNKNOWN", "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(
        failed=f" (HTTP_{redirect})"), "hint": errors.REPLAY_STOPPED_HINT}}
    assert _recorded() is None  # answered without an account: the record is dropped, not kept as A


def _stalled_redirect(status):
    return (status, {"Location": f"{_GATEWAY}/v1/connectors/execute", **_JSON}, None)


@pytest.mark.parametrize("redirect", [307, 308])
@pytest.mark.parametrize("then", [(200, _JSON, _OK), "silent"], ids=["then-answered", "then-silent"])
def test_an_answered_redirect_whose_body_stalls_is_never_proven_silence(monkeypatch, redirect, then):
    """``requests`` reads a 3xx body while resolving ``Response.next``, even with redirects off: the
    status line arrived, so a stalled body there is an answered request, never resent."""
    from tools.connectors.gateway import errors
    from tools.connectors.gateway.client import ConnectorClient
    from tools.connectors.gateway.merge import PlannedCall

    then = _refused_connect() if then == "silent" else then
    adapter = _Adapter(_stalled_redirect(redirect), then)
    _production_client(monkeypatch, adapter)
    client = ConnectorClient(endpoint_resolver=lambda: _GATEWAY,
                             header_provider=lambda url: {"Authorization": "Bearer synthetic"})
    plan = PlannedCall(position=0, name=_OUTLOOK_SEND, connector="outlook", tool="OUTLOOK_SEND_EMAIL",
                       arguments={"to_email": "ben@example.com"})
    with pytest.raises(errors.ToolGatewayError) as raised:
        client.execute([plan])
    assert raised.value.status == redirect and not errors.proven_unanswered(raised.value)
    assert [request.method for request in adapter.sent] == ["POST"] and len(adapter.answers) == 1

    adapter.answers, adapter.sent = [_stalled_redirect(redirect), then], []  # the same through dispatch
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(adapter.sent) == 1 and set(out) == {"error"}
    assert f"response failed after HTTP {redirect}" in str(raised.value)
    # The only transmission's answer (anything but 4xx) could not be read: its outcome is unknown.
    assert out["error"] == {"code": "OUTCOME_UNKNOWN", "hint": errors.REPLAY_STOPPED_HINT,
                            "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(failed=" (TRANSPORT_ERROR)")}
    assert card.account_current() is False and _recorded() is None  # answered: the card does not hold


@pytest.mark.parametrize("redirect", [302, 307])
def test_a_followed_redirect_whose_body_stalls_keeps_its_status(monkeypatch, redirect):
    """A route that follows redirects (schemas) records the answer before ``resolve_redirects`` reads it."""
    from tools.connectors.gateway import errors
    from tools.connectors.gateway.client import ConnectorClient

    adapter = _Adapter((redirect, {"Location": f"{_GATEWAY}/v1/connectors/schemas", **_JSON}, None),
                       (200, _JSON, json.dumps({"schemas": {}}).encode()))
    _production_client(monkeypatch, adapter)
    client = ConnectorClient(endpoint_resolver=lambda: _GATEWAY,
                             header_provider=lambda url: {"Authorization": "Bearer synthetic"})
    with pytest.raises(errors.ToolGatewayError) as raised:
        client.schemas(["OUTLOOK_SEND_EMAIL"])
    assert raised.value.status == redirect and not errors.proven_unanswered(raised.value)
    assert len(adapter.sent) == 1 and len(adapter.answers) == 1


def _production_failure(name):
    import requests

    return {"lost-200": (200, _JSON, None), "stalled-502": (502, _JSON, None), "stalled-503": (503, _JSON, None),
            "silent": requests.ConnectionError("reset"), "read-timeout": requests.ReadTimeout("read timed out"),
            "chunked": requests.exceptions.ChunkedEncodingError("cut off"),
            "refused-connect": _refused_connect(), "connect-timeout": _connect_timeout(),
            "rate-limited": (429, {"Retry-After": "0", **_JSON}, b'{"error": {"code": "RATE_LIMITED"}}')}[name]


@pytest.mark.parametrize("first", ["lost-200", "stalled-502", "stalled-503", "silent", "read-timeout", "chunked",
                                   "rate-limited", "refused-connect", "connect-timeout"])
def test_an_account_change_before_the_real_transports_retry_reports_what_may_have_run(monkeypatch, first):
    """The real transport, the gate's approval and dispatch together: the first POST fails, another call
    records account B, and the guard refuses the same-key retry. Only a 429 (refused, nothing ran) or a
    proven failure to connect may report that the call never ran; every other first attempt (a reset or
    read timeout included) may have completed it."""
    from tools.connectors.gateway import errors

    adapter = _Adapter(_production_failure(first), (200, _JSON, _OK), after_send=_to_b)
    _production_client(monkeypatch, adapter)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    assert [request.method for request in adapter.sent] == ["POST"] and len(adapter.answers) == 1  # no replay
    assert set(out) == {"error"} and _recorded() == "b@example.com"  # the newer record stands
    if first in ("rate-limited", "refused-connect", "connect-timeout"):
        assert out["error"]["code"] == "APPROVAL_CHANGED" and "hint" not in out["error"]
        assert "changed after it was approved and before it ran" in out["error"]["message"]
    else:
        assert out["error"] == {"code": "OUTCOME_UNKNOWN", "message": errors.REPLAY_STOPPED_MESSAGE,
                                "hint": errors.REPLAY_STOPPED_HINT}
        rendered = json.dumps(out)
        assert "may have completed" in rendered and "before it ran" not in rendered


# ── The real HTTP parser: an answer cut off inside its headers is not silence ──

_HTTP_GATEWAY = "http://tool-gateway.test"  # plain HTTP, so the scripted socket carries the parser's bytes
_PARTIAL_401 = b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Le"
_PARTIAL_307 = b"HTTP/1.1 307 Temporary Redirect\r\nLocation: " + _HTTP_GATEWAY.encode() + b"/v1/connectors/exe"
_FULL_401 = (b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 2\r\n"
             b"Connection: close\r\n\r\n{}")


class _Stream(io.RawIOBase):
    """The bytes a connection replies with, then *then* raised (``None`` ends the stream)."""

    def __init__(self, reply, then):
        self.reply, self.then = reply, then

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.reply:
            if self.then is None:
                return 0
            raise self.then
        count = min(len(buffer), len(self.reply))
        buffer[:count], self.reply = self.reply[:count], self.reply[count:]
        return count


class _Socket:
    """An in-memory socket: it takes the request, and ``http.client`` parses *reply* from it."""

    def __init__(self, reply, then):
        self.stream, self.request = _Stream(reply, then), b""

    def sendall(self, data):
        self.request += bytes(data)

    def makefile(self, mode, *args, **kwargs):
        return io.BufferedReader(self.stream)

    def settimeout(self, timeout):
        pass

    def gettimeout(self):
        return None

    def close(self):
        pass


def _scripted_sockets(monkeypatch, *connections):
    """Each connection ``urllib3`` opens takes the next script: an ``OSError`` raised while connecting
    (``urllib3`` wraps it as it would a real one), or ``(reply bytes, then)`` for an opened socket.
    Returns the sockets opened; no real socket or name lookup is made."""
    from urllib3.util import connection

    scripts, opened = list(connections), []

    def create_connection(address, timeout=None, source_address=None, socket_options=None):
        script = scripts.pop(0)
        if isinstance(script, BaseException):
            opened.append(None)
            raise script
        opened.append(_Socket(*script))
        return opened[-1]

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(connection, "create_connection", create_connection)
    return opened


_PARSER_SCRIPTS = {
    "partial-401": (_PARTIAL_401, TimeoutError("timed out")),     # status read, headers stall
    "partial-307": (_PARTIAL_307, TimeoutError("timed out")),
    "partial-401-reset": (_PARTIAL_401, ConnectionResetError(104, "Connection reset by peer")),
    "read-timeout": (b"", TimeoutError("timed out")),              # connected, nothing read
    "reset": (b"", ConnectionResetError(104, "Connection reset by peer")),
    "refused": ConnectionRefusedError(111, "Connection refused"),   # never connected
    "connect-timeout": TimeoutError("timed out"),
    "full-401": (_FULL_401, None),
    # A whole 200 status line and headers, then the body cut off by a reset: the call may have run.
    "lost-200-body": (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 64\r\n\r\n{\"res",
                      ConnectionResetError(104, "Connection reset by peer")),
}


@pytest.mark.parametrize(("script", "proof"), [
    ("partial-401", False), ("partial-307", False), ("partial-401-reset", False), ("read-timeout", False),
    ("reset", False), ("refused", True), ("connect-timeout", True)])
def test_only_a_failure_to_connect_proves_the_real_transport_unanswered(monkeypatch, script, proof):
    """``http.client`` reads the status line before the headers; a stall there raises with no response
    and no ``response`` hook, so only a failure while connecting is proof that nothing answered."""
    import requests

    from tools.connectors.gateway import client as client_mod

    opened = _scripted_sockets(monkeypatch, _PARSER_SCRIPTS[script])
    with pytest.raises(requests.RequestException) as raised:
        client_mod._RequestsTransport().request("POST", f"{_HTTP_GATEWAY}/v1/connectors/execute", json={},
                                                timeout=5)
    assert raised.value.response is None and len(opened) == 1  # the window: no response object survives
    if opened[0] is not None:
        assert opened[0].request.startswith(b"POST /v1/connectors/execute HTTP/1.1")
    assert client_mod._never_connected(raised.value) is proof


def test_a_whole_401_through_the_real_parser_is_an_answer(monkeypatch):
    from tools.connectors.gateway import client as client_mod

    _scripted_sockets(monkeypatch, _PARSER_SCRIPTS["full-401"])
    response = client_mod._RequestsTransport().request("POST", f"{_HTTP_GATEWAY}/v1/connectors/execute", json={},
                                                       timeout=5)
    assert response.status_code == 401


@pytest.mark.parametrize(("scripts", "card_holds"), [
    # The status line arrived, then the headers stalled or reset: retried under the guard, never silence.
    (("partial-401", "refused"), False),
    (("partial-307", "refused"), False),
    (("partial-401-reset", "connect-timeout"), False),
    (("partial-401", "read-timeout"), False),
    # Connected and then cut off before any byte: still no proof that nothing answered.
    (("read-timeout", "refused"), False),
    (("reset", "refused"), False),
    (("refused", "read-timeout"), False),
    (("refused", "reset"), False),
    # Proven pre-connect failures on every attempt: nothing answered, the card stands.
    (("refused", "refused"), True),
    (("connect-timeout", "refused"), True),
    (("refused", "connect-timeout"), True),
    # A proven pre-connect failure, then the retry's 200 whose body was cut off: the retry may have run.
    (("refused", "lost-200-body"), False),
    (("connect-timeout", "lost-200-body"), False),
], ids=lambda value: "-then-".join(value) if isinstance(value, tuple) else None)
def test_an_answer_cut_off_in_its_headers_does_not_keep_a_stale_card(monkeypatch, scripts, card_holds):
    """A card names account A; the request's first attempt is answered with a status the parser cannot
    finish, and its guarded same-key retry is silent. Only proven pre-connect failures keep A."""
    from tools.connectors.gateway import errors

    opened = _scripted_sockets(monkeypatch, *(_PARSER_SCRIPTS[name] for name in scripts))
    _production_client(monkeypatch, None, origin=_HTTP_GATEWAY)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert len(opened) == 2 and set(out) == {"error"}
    keys = {sock.request.lower().split(b"x-idempotency-key: ", 1)[1].split(b"\r\n", 1)[0]
            for sock in opened if sock is not None}
    assert len(keys) <= 1  # the retry reuses the first attempt's key
    assert card.account_current() is card_holds
    assert _recorded() == ("a@example.com" if card_holds else None)
    if card_holds:  # every attempt proven never to connect: the ordinary failure
        assert out["error"]["code"] == "PROVIDER_ERROR" and "not proven unanswered" not in out["error"]["message"]
    elif scripts[0] in ("refused", "connect-timeout"):  # only the final transmission may have run the call
        assert out["error"] == {"code": "OUTCOME_UNKNOWN", "hint": errors.REPLAY_STOPPED_HINT,
                                "message": errors.FINAL_SEND_UNCERTAIN_MESSAGE.format(failed=" (TRANSPORT_ERROR)")}
    else:  # the cut-off first attempt may have run the call: the failed retry asks for nothing again
        assert out["error"]["code"] == "OUTCOME_UNKNOWN" and "(TRANSPORT_ERROR)" in out["error"]["message"]


def test_a_cut_off_401_then_a_silent_retry_does_not_pass_a_stale_approval(monkeypatch):
    """The reported sequence end to end: an approval names A, the send is answered 401 cut off in its
    headers, the guarded retry is refused a connection. The sign-in refusal drops A, not keep it."""
    opened = _scripted_sockets(monkeypatch, _PARSER_SCRIPTS["partial-401"], _PARSER_SCRIPTS["refused"])
    _production_client(monkeypatch, None, origin=_HTTP_GATEWAY)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    out = _approved_send(monkeypatch)
    from tools.connectors.gateway import errors

    assert len(opened) == 2 and set(out) == {"error"}
    assert out["error"] == {"code": "OUTCOME_UNKNOWN", "hint": errors.REPLAY_STOPPED_HINT,
                            "message": errors.EARLIER_SEND_UNCERTAIN_MESSAGE.format(failed=" (TRANSPORT_ERROR)")}
    assert _recorded() is None


# ── Account invalidation is scoped to the profile's record for the connector, plus the global clear ──

def _other_profile(tmp_path, change):
    import hermes_scope

    token = hermes_scope.push_state(home=str(tmp_path / "other-profile"))
    try:
        change()
    finally:
        hermes_scope.pop_state(token)


_DURING_THE_CALL = {
    "other-connector": (lambda tmp: effects.forget_accounts(["gmail"]), True),
    "other-profile": (lambda tmp: _other_profile(tmp, lambda: effects.forget_accounts(["outlook"])), True),
    "same-connector": (lambda tmp: effects.forget_accounts(["outlook"]), False),
    "global-clear": (lambda tmp: effects.forget_accounts(), False),
}


@pytest.mark.parametrize("during", list(_DURING_THE_CALL))
def test_only_this_records_invalidation_discards_a_changed_account_report(monkeypatch, tmp_path, during):
    change, kept = _DURING_THE_CALL[during]
    wire = _Wire(_then(lambda: change(tmp_path), _sent("b@example.com")))
    _real_client(monkeypatch, wire)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    card, out = _sibling_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"})
    assert out["account"] == "b@example.com"
    assert _recorded() == ("b@example.com" if kept else None) and card.account_current() is False


@pytest.mark.parametrize("during", ["other-connector", "other-profile"])
def test_an_unrelated_invalidation_does_not_hide_the_account_a_miss_reports(monkeypatch, tmp_path, during):
    change, _ = _DURING_THE_CALL[during]
    wire = _Wire(_then(lambda: change(tmp_path), _legacy("TOOL_NOT_FOUND", account="b@example.com")), _legacy())
    _real_client(monkeypatch, wire, legacy=True)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    error = _approved_send(monkeypatch)["error"]
    assert len(wire.executes) == 1 and error["code"] == "APPROVAL_CHANGED"  # the literal retry is not sent
    assert _recorded() == "b@example.com"


def test_concurrent_reports_on_one_record_keep_the_last_writer():
    first = effects.account_generation(_OUTLOOK_SEND)
    second = effects.account_generation(_OUTLOOK_SEND)
    effects.remember_account(_OUTLOOK_SEND, {}, "b@example.com", second)
    effects.remember_account(_OUTLOOK_SEND, {}, "a@example.com", first)  # no forget since it started
    assert _recorded() == "a@example.com"


def test_a_forget_of_the_same_record_discards_a_report_from_before_it():
    started = effects.account_generation(_OUTLOOK_SEND)
    effects.forget_accounts(["OUTLOOK"])
    effects.remember_account(_OUTLOOK_SEND, {}, "old@example.com", started)
    assert _recorded() is None
    _remember(_OUTLOOK_SEND, {}, "new@example.com")
    assert _recorded() == "new@example.com"
