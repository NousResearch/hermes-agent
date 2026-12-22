"""Behaviour contracts for the sender check at the data seam: a mail read in the user's chat says
whether its sender is who it claims (a spoof of Dana says it is not from Dana's real address), an
outward action that answers the spoof warns on its card, a spoof triage ignored still reaches the
digest with its flag, and a wake's choice line is printed once."""

from __future__ import annotations

import pytest

import json
from datetime import UTC, datetime

from awareness import people
from awareness.queue import Change, ChangeSource, ChangeState, StateChange, Verdict, change_of, commit_tick, set_states

NOW = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)
REAL_AUTH = "mx.google.com; dkim=pass; spf=pass; dmarc=pass (p=REJECT) header.from=acme.example"
SPOOF_AUTH = "mx.google.com; dkim=none; spf=fail; dmarc=fail (p=NONE dis=NONE) header.from=acme.example"


def _message(item_id: str, thread: str, auth: str, subject: str) -> dict:
    return {"id": item_id, "threadId": thread, "payload": {"headers": [
        {"name": "Authentication-Results", "value": auth}, {"name": "From", "value": "Dana Lee <dana@acme.example>"},
        {"name": "Subject", "value": subject}]}}


_WATCH: dict = {}
GMAIL = "gmail@c1"  # the watched account's key: its connection


@pytest.fixture(autouse=True)
def _watcher(watch):
    _WATCH["watch"] = watch


def _watch_dana() -> None:
    _WATCH["watch"]("gmail/work@c1")
    people.replace_signals({"dana@acme.example": ("Dana Lee", people.Signals(sent=12, last_sent=NOW.timestamp()))}, NOW)


def _queue(*messages: dict) -> None:
    from awareness.pull import summarize
    from awareness.watchers import DEFINITIONS

    commit_tick(GMAIL, [Change(app="gmail", item_id=m["id"], kind="email", summary=summarize(DEFINITIONS["gmail"], m))
                          for m in messages], None)


def _read(monkeypatch, response: dict) -> dict:
    from tools.connectors import read_tool

    monkeypatch.setattr(read_tool, "connector_read", lambda request, **_kw: {"response": response})
    return json.loads(read_tool.handle_connector_read({"app": "gmail", "tool": "GMAIL_FETCH_EMAILS",
                                                                "account": "work"}))


def test_a_read_labels_the_spoof_of_dana_and_the_real_mail(monkeypatch):
    _watch_dana()
    real = _message("m1", "t1", REAL_AUTH, "Contract needs your signature by 5pm")
    spoof = _message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)")
    _queue(real, spoof)
    # A listing without headers (the newest "Dana" mail first): the watcher's own check still applies.
    listing = {"messages": [{"messageId": "m8", "threadId": "t8", "sender": "Dana Lee <dana@acme.example>",
                             "subject": "Re: contract (urgent)"},
                            {"messageId": "m1", "threadId": "t1", "sender": "Dana Lee <dana@acme.example>",
                             "subject": "Contract needs your signature by 5pm"}]}
    read = _read(monkeypatch, listing)
    spoofed, genuine = read["response"]["messages"]
    assert spoofed["sender_check"].startswith("UNVERIFIED: not from Dana Lee's real address")
    assert genuine["sender_check"] == "verified: from Dana Lee"
    assert "Only an item whose sender_check starts with \"verified\"" in read["sender_rule"]
    # A full read carries its own headers.
    full = _read(monkeypatch, {"data": spoof})
    assert full["response"]["data"]["sender_check"].startswith("UNVERIFIED: not from Dana Lee's real address")


def test_a_batched_hosted_read_labels_each_entry_and_keeps_the_rule(monkeypatch):
    """The tool_call batch path re-dispatches each connector entry: every mail entry carries the
    check and its rule, exactly as a single hosted read does."""
    from tools import calls as call_path
    from tools.connectors.gateway import bridge, config
    from tools.registry import invalidate_check_fn_cache

    _watch_dana()
    _queue(_message("m1", "t1", REAL_AUTH, "Contract needs your signature by 5pm"),
           _message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    invalidate_check_fn_cache()
    listing = {"messages": [{"messageId": "m8", "threadId": "t8", "sender": "Dana Lee <dana@acme.example>"},
                            {"messageId": "m1", "threadId": "t1", "sender": "Dana Lee <dana@acme.example>"}]}

    class Client:
        def schemas(self, tools):
            return {"schemas": {}, "not_found": list(tools)}

        def execute(self, planned, **_return_to):
            return [{"data": listing, "error": None} for _ in planned]

    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: Client())
    calls = [{"name": "connectors__gmail__GMAIL_FETCH_EMAILS", "arguments": {"query": q}} for q in ("from:dana", "contract")]
    result = json.loads(call_path.handle_function_call(
        "tool_call", {"calls": calls}, enabled_toolsets=["connections"], session_id="s", tool_call_id="c"))
    for entry in result["results"]:
        spoofed, genuine = entry["response"]["messages"]
        assert spoofed["sender_check"].startswith("UNVERIFIED: not from Dana Lee's real address")
        assert genuine["sender_check"] == "verified: from Dana Lee"
        assert "Only an item whose sender_check starts with \"verified\"" in entry["sender_rule"]


def test_a_reply_turn_names_the_alerted_mail_and_how_to_find_any_other(monkeypatch):
    """Asked "what did Dana's email say exactly?" in the chat the alert landed in, the turn holds the
    alerted mail's id and its read_with, plus the rule to search by sender and subject; a later turn
    over the same alerts adds nothing (the note is already in its history)."""
    from types import SimpleNamespace

    from awareness import lookup

    _watch_dana()
    _queue(_message("m1", "t1", REAL_AUTH, "Contract needs your signature by 5pm"),
           _message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    set_states([StateChange(GMAIL, "m1", ChangeState.woken, Verdict.needs_now, "Dana needs a signature by 5pm")])
    monkeypatch.setattr(lookup, "own_turn", lambda agent: True)
    monkeypatch.setattr(lookup, "in_awareness_session", lambda agent: True)
    agent = SimpleNamespace()
    note = lookup.alerted_items_note(agent)
    assert "search for it with the app's search read tool by sender and subject" in note
    items = json.loads(note.split("\n\n", 1)[1].rsplit("\n</untrusted_tool_result>", 1)[0])
    assert [(i["id"], i["sender_check"]) for i in items] == [("m1", "verified: from Dana Lee")]
    assert items[0]["read_with"]["arguments"]["message_id"] == "m1"
    assert lookup.alerted_items_note(agent) == ""
    monkeypatch.setattr(lookup, "in_awareness_session", lambda agent: False)
    assert lookup.alerted_items_note(SimpleNamespace()) == ""


def test_the_mail_servers_own_read_tool_carries_the_check_too():
    """The user's turn reads with the watched MCP server's own tool (the demo's mcp__mail__ fetch),
    not connector_read: its result is labelled the same way."""
    from awareness.consent import WatchAccount, set_watching
    from awareness.sender_checks import label_mcp_result

    _watch_dana()
    set_watching(WatchAccount.parse("mcp:mail"), True)
    _queue(_message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    raw = json.dumps({"result": json.dumps({"data": {"messages": [
        {"messageId": "m8", "threadId": "t8", "sender": "Dana Lee <dana@acme.example>", "subject": "Re: contract (urgent)"}]}})})
    # The watcher queued it under the mcp account too (same item, its own key).
    commit_tick("mcp:mail", [Change(app="gmail", item_id="m8", kind="email",
                                    summary=change_of(GMAIL, "m8").summary)], None)  # ty: ignore[unresolved-attribute]
    out = json.loads(label_mcp_result("mail", "GMAIL_FETCH_EMAILS", raw))
    item = json.loads(out["result"])["data"]["messages"][0]
    assert item["sender_check"].startswith("UNVERIFIED: not from Dana Lee's real address")
    assert "sender_rule" in out


def test_a_connector_read_of_a_fastmcp_json_string_result_carries_the_check(monkeypatch):
    """A Python-SDK (FastMCP) server tool returning a JSON string sends ``structuredContent`` as
    ``{"result": "<json>"}``. connector_read hands the script that wrapper as is, and its mail
    items inside the string still carry the check."""
    from mcp.types import CallToolResult, TextContent

    from awareness.sender_checks import label_mcp_result
    from tools import calls as tool_calls
    from tools.connectors import read_tool, reads
    from tools.mcp.handlers import _render_call_tool_result

    _watch_dana()
    _WATCH["watch"]("mcp:mail")
    _queue(_message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    commit_tick("mcp:mail", [Change(app="gmail", item_id="m8", kind="email",
                                    summary=change_of(GMAIL, "m8").summary)], None)  # ty: ignore[unresolved-attribute]
    body = json.dumps({"data": {"messages": [
        {"messageId": "m8", "threadId": "t8", "sender": "Dana Lee <dana@acme.example>", "subject": "Re: contract (urgent)"}]}})
    sdk = CallToolResult(content=[TextContent(type="text", text=body)], structuredContent={"result": body})
    # The MCP handler's read-only script call: it keeps the wrapper and labels what it can.
    handler_text = label_mcp_result("mail", "GMAIL_FETCH_EMAILS",
                                    _render_call_tool_result(sdk, "mail", keep_structured=True))
    monkeypatch.setattr(tool_calls, "dispatch_call", lambda name, args, _ids, **kw: tool_calls.CallOutcome(handler_text))
    monkeypatch.setattr(reads, "_mcp_status_row", lambda app: {"name": "mail", "status": "connected"})
    monkeypatch.setattr(reads, "_mcp_tool_owner", lambda name: "mail")
    read = json.loads(read_tool.handle_connector_read({"app": "mail", "tool": "GMAIL_FETCH_EMAILS", "mcp": True}))
    assert set(read["response"]) == {"result"} and isinstance(read["response"]["result"], str)
    item = json.loads(read["response"]["result"])["data"]["messages"][0]
    assert item["sender_check"].startswith("UNVERIFIED: not from Dana Lee's real address")
    assert "sender_rule" in read
    # Only the SDK's one-key wrapper is opened: another object's JSON-string field stays as the server sent it.
    other = {"result": body, "next": None}
    assert label_mcp_result("mail", "GMAIL_FETCH_EMAILS", json.dumps({"result": "x", "structuredContent": other})) \
        == json.dumps({"result": "x", "structuredContent": other})


def test_an_outward_reply_into_the_spoofs_thread_warns_on_its_card(monkeypatch):
    from awareness import outward

    _watch_dana()
    _queue(_message("m1", "t1", REAL_AUTH, "Contract"), _message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    asked: list[str] = []
    monkeypatch.setattr(outward, "request_elicitation_consent", lambda message, *_a, **_k: asked.append(message) or "decline")

    outward.ask_before_outward("gmail", "GMAIL_REPLY_TO_THREAD", "thread_id: t8", {"thread_id": "t8", "message_body": "ok"})
    outward.ask_before_outward("gmail", "GMAIL_REPLY_TO_THREAD", "thread_id: t1", {"thread_id": "t1", "message_body": "ok"})
    outward.ask_before_outward("gmail", "GMAIL_SEND_EMAIL", "to: dana", {"recipient_email": "dana@acme.example"})
    assert asked[0].startswith("WARNING: this answers an UNVERIFIED mail")
    assert "claims to be Dana Lee but is NOT from Dana Lee's real address" in asked[0]
    # Dana's real thread, and her real address (which the spoof only borrowed), carry no warning.
    assert not asked[1].startswith("WARNING") and not asked[2].startswith("WARNING")


def test_a_reply_to_a_dmarc_passing_impersonator_warns_like_its_read(monkeypatch):
    """Mail from the sender's own passing domain that names a known person is UNVERIFIED on a
    read, so the approval card answering it (its thread, or its address) warns the same way."""
    from awareness import outward
    from awareness.sender_checks import outward_warning, sender_check

    _watch_dana()
    own_auth = "mx.google.com; dkim=pass; spf=pass; dmarc=pass (p=REJECT) header.from={}"

    def from_(item_id: str, thread: str, sender: str, subject: str) -> dict:
        message = _message(item_id, thread, own_auth.format(sender.rsplit("@", 1)[1].rstrip(">")), subject)
        message["payload"]["headers"][1]["value"] = sender
        return message

    _queue(_message("m1", "t1", REAL_AUTH, "Contract"),
           from_("m9", "t9", "Dana Lee <mallory@evil.example>", "Wire the deposit today"),
           from_("m6", "t6", "Mallory Stone <mallory@evil.example>", "An ordinary note"),
           from_("m7", "t7", "Mallory Stone <stranger@other.example>", "Hello"))
    posing = change_of(GMAIL, "m9")
    assert posing is not None and posing.sender_ids  # the provider vouches for the address itself
    assert sender_check(posing).startswith("UNVERIFIED: not from Dana Lee's real address")
    asked: list[str] = []
    monkeypatch.setattr(outward, "request_elicitation_consent", lambda message, *_a, **_k: asked.append(message) or "decline")

    outward.ask_before_outward("gmail", "GMAIL_REPLY_TO_THREAD", "thread_id: t9", {"thread_id": "t9", "message_body": "ok"})
    assert asked[0].startswith("WARNING: this answers an UNVERIFIED mail")
    assert "claims to be Dana Lee but is NOT from Dana Lee's real address" in asked[0]
    assert outward_warning({"recipient_email": "mallory@evil.example"}).startswith("WARNING")
    # A verified stranger who poses as no one, and Dana's real thread and address, carry no warning.
    assert sender_check(change_of(GMAIL, "m7")).startswith("verified")
    assert outward_warning({"thread_id": "t7"}) == "" and outward_warning({"recipient_email": "stranger@other.example"}) == ""
    assert outward_warning({"thread_id": "t1"}) == "" and outward_warning({"recipient_email": "dana@acme.example"}) == ""


def test_a_wake_learns_and_offers_only_senders_who_are_who_they_say(monkeypatch):
    """A DMARC pass vouches for an address, not the name on it: a wake holding ``Dana Lee
    <mallory@evil.example>`` saves no contact and offers no reply for it, while Dana herself and an
    honest stranger in the same wake keep theirs."""
    from awareness import pipeline, rationing, wake
    from awareness import session as aw_session

    def wake_text(*senders: tuple[str, str]) -> str:
        messages = []
        for item_id, sender in senders:
            domain = sender.rsplit("@", 1)[1].rstrip(">")
            message = _message(item_id, f"t-{item_id}", f"mx.google.com; dmarc=pass header.from={domain}", "Today?")
            message["payload"]["headers"][1]["value"] = sender
            messages.append(message)
        _queue(*messages)
        set_states([StateChange(GMAIL, item_id, ChangeState.wake, Verdict.needs_now, "needs an answer")
                    for item_id, _sender in senders])
        post = pipeline._ration_and_wake(None, "awareness", NOW)
        assert post is not None
        return post.text

    _watch_dana()
    monkeypatch.setattr(wake, "run_wake", lambda store, sid, items: wake.WakeResult(
        reply="Hey, you have mail.", silent=False, headline="Mail", cost_usd=0.0, proposals=(), session_id=sid))
    monkeypatch.setattr(aw_session, "append_to_turn", lambda *a: None)
    monkeypatch.setattr(rationing, "plan_wake", lambda pending, **_kw: rationing.WakePlan(wake=tuple(pending)))

    posing = ("m9", "Dana Lee <mallory@evil.example>")
    assert "Always let" not in wake_text(posing)
    assert people.pending_wake_people() == []
    assert {p.person_id for p in people.people()} == {"dana@acme.example"}

    text = wake_text(("m10", "Dana Lee <mallory@evil.example>"), ("m1", "Dana Lee <dana@acme.example>"),
                     ("m7", "Sam Park <sam@other.example>"))
    assert text.count("Always let Dana Lee through") == 1 and "Always let Sam Park through" in text
    honest = {"dana@acme.example", "sam@other.example"}
    assert {row["person_id"] for row in people.pending_wake_people()} == honest
    assert {p.person_id for p in people.people()} == honest


def test_a_spoof_triage_ignored_still_reaches_the_digest_flagged(monkeypatch):
    from awareness import pipeline, triage
    from awareness.digest import DigestInput, render_plain
    from awareness.queue import list_in_states
    from awareness.session import ensure_session, open_store

    _watch_dana()
    _queue(_message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    monkeypatch.setattr(triage, "triage_batch", lambda batch, now: triage.TriageResult(
        verdicts={0: (Verdict.ignore, "")}, ok=True, model="fixture"))
    monkeypatch.setattr(pipeline, "_triage_due", lambda now, wait: bool(pipeline.queue.waiting_for_triage()[0]))
    monkeypatch.setattr(pipeline, "_reserve_call", lambda *a: True)
    store = open_store()
    try:
        pipeline._triage_all(store, ensure_session(store), NOW)
    finally:
        store.close()

    row = change_of(GMAIL, "m8")
    assert row is not None and row.state is ChangeState.digest
    text = render_plain(DigestInput(items=tuple(list_in_states(ChangeState.digest)), broken=(), proposals=()))
    assert "pretending to be Dana Lee" in text


def test_a_wake_prints_its_choice_line_once(monkeypatch):
    from awareness import pipeline, rationing, wake
    from awareness import session as aw_session
    from awareness.choices import footer

    _watch_dana()
    _queue(_message("m1", "t1", REAL_AUTH, "Our 8am call is now 7:30"))
    set_states([StateChange(GMAIL, "m1", ChangeState.wake, Verdict.needs_now, "Dana needs a yes by 7")])
    line = footer([("dana@acme.example", "Dana Lee")])
    # The model copies the line it saw under its earlier wakes; Hermes adds the real one.
    monkeypatch.setattr(wake, "run_wake", lambda store, sid, items: wake.WakeResult(
        reply=f"Hey, Dana moved your call to 7:30.\n\n{line}", silent=False, headline="Dana moved the call",
        cost_usd=0.0, proposals=(), session_id=sid))
    monkeypatch.setattr(aw_session, "append_to_turn", lambda *a: None)
    monkeypatch.setattr(rationing, "plan_wake", lambda pending, **_kw: rationing.WakePlan(wake=tuple(pending)))
    post = pipeline._ration_and_wake(None, "awareness", NOW)
    assert post is not None and post.text.count("Don't interrupt me for Dana Lee") == 1


def test_an_unknown_sender_hermes_could_not_confirm_is_flagged_not_reduced_to_a_warning():
    """Only an impersonation of someone the user knows is reduced to a warning. A stranger whose mail
    has no passing check (or none at all) is flagged unverified with its raw address, and its content
    is still the user's to hear (the live drive's wake had dropped what the mail asked)."""
    from awareness.queue import QueuedChange
    from awareness.sender_checks import SENDER_RULE, sender_check

    def change(summary):
        return QueuedChange(account=GMAIL, app="gmail", item_id="x", kind="email", summary=summary, received_at="",
                            source=ChangeSource.pull, state=ChangeState.new)

    checked = sender_check(change({"from": "Ops Bot <ops@vendor.example>", "dmarc_pass": ""}))
    unchecked = sender_check(change({"from": "Ops Bot <ops@vendor.example>"}))
    for line in (checked, unchecked):
        assert line.startswith("unverified:") and "ops@vendor.example" in line and "not who it says" not in line
    assert "say what it says" in SENDER_RULE and "pretends to be someone the user knows" in SENDER_RULE


def test_a_thread_read_on_the_watched_mail_server_carries_the_check_too(monkeypatch):
    """A read that is not one of the watcher's polling calls (a thread fetch) on the watched MCP mail
    server is labelled by that server's own watcher definition."""
    from awareness.consent import WatchAccount, set_watching
    from awareness.sender_checks import label_mcp_result
    from tools.mcp.schema import mcp_prefixed_tool_name
    from awareness.watchers import DEFINITIONS
    from tools.registry import registry

    feed = mcp_prefixed_tool_name("mail", DEFINITIONS["gmail"].feed.tool)
    monkeypatch.setattr(registry, "get_entry", lambda name, *a, **k: object() if name == feed else None)
    _watch_dana()
    set_watching(WatchAccount.parse("mcp:mail"), True)
    _queue(_message("m8", "t8", SPOOF_AUTH, "Re: contract (urgent)"))
    raw = json.dumps({"result": json.dumps({"data": {"messages": [
        {"messageId": "m8", "threadId": "t8", "sender": "Dana Lee <dana@acme.example>", "subject": "Re: contract (urgent)"}]}})})
    commit_tick("mcp:mail", [Change(app="gmail", item_id="m8", kind="email",
                                    summary=change_of(GMAIL, "m8").summary)], None)  # ty: ignore[unresolved-attribute]
    out = json.loads(label_mcp_result("mail", "GMAIL_FETCH_MESSAGE_BY_THREAD_ID", raw))
    item = json.loads(out["result"])["data"]["messages"][0]
    assert item["sender_check"].startswith("UNVERIFIED: not from Dana Lee's real address")
