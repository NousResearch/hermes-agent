"""Behaviour contracts for how a sender is shown: a spoof of a person who matters is never shown under
their name, verified senders appear by name only (no addresses in digest lines), and an item triage did
not answer is "not sorted", never folded into another item's reason."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

from awareness import digest, people, queue
from awareness.digest import DigestInput, render_plain
from awareness.queue import Change, ChangeSource, ChangeState, Held, QueuedChange, commit_tick

NOW = datetime(2026, 12, 7, 11, 0, tzinfo=UTC)


def _mail(item_id: str, sender: str, dmarc, subject: str) -> QueuedChange:
    """``dmarc``: the domains with a DMARC pass, as the watcher summarizes the message's headers."""
    from awareness.pull import summarize
    from awareness.watchers import DEFINITIONS

    auth = [{"name": "Authentication-Results", "value": f"mx.google.com; dmarc=pass (p=NONE) header.from={dmarc}"}] if dmarc else []
    summary = summarize(DEFINITIONS["gmail"], {"id": item_id, "payload": {"headers": [
        *auth, {"name": "From", "value": sender}, {"name": "Subject", "value": subject}]}})
    return QueuedChange(account="gmail", app="gmail", item_id=item_id, kind="email", summary=summary,
                        received_at=NOW.isoformat(), source=ChangeSource.pull, state=ChangeState.digest,
                        verdict=queue.Verdict.digest, reason="")


def _dana() -> None:
    people.replace_signals({"dana@acme.example": ("Dana Lee", people.Signals(sent=12, last_sent=NOW.timestamp()))}, NOW)


def test_a_muted_persons_message_is_still_listed_in_the_plain_digest():
    from dataclasses import replace

    _dana()
    muted = replace(_mail("m9", "Dana Lee <dana@acme.example>", "acme.example", "Contract today"), held=Held.muted)
    assert "Contract today" in render_plain(DigestInput(items=(muted,), broken=(), proposals=()))


def test_a_spoof_of_dana_is_shown_by_its_address_and_flagged_never_as_dana(monkeypatch):
    _dana()
    real = _mail("m1", "Dana Lee <dana@acme.example>", "acme.example", "Contract today")
    spoof = _mail("m2", "Dana Lee <dana@acme.example>", "", "Wire the deposit now")
    lookalike = _mail("m3", "Accounts <billing@acme.example>", None, "Invoice overdue")

    text = render_plain(DigestInput(items=(real, spoof, lookalike), broken=(), proposals=()))
    lines = text.splitlines()
    assert "- [gmail] Dana Lee: Contract today" in lines
    warn = "looks like it's pretending to be Dana Lee: don't act on it"
    assert f"- [gmail] dana@acme.example (unverified sender); {warn}: Wire the deposit now" in lines
    assert f"- [gmail] billing@acme.example (unverified sender); {warn}: Invoice overdue" in lines
    # The model composing the digest gets the same rendering, never the claimed name for the spoof.
    facts = json.loads(digest._facts(DigestInput(items=(spoof,), broken=(), proposals=())))
    assert facts["items"][0]["from"] == f"dana@acme.example (unverified sender); {warn}"


def test_a_verified_stranger_wearing_dana_s_name_is_shown_by_address():
    """A DMARC pass vouches for evil.example, not for the name "Dana Lee"."""
    _dana()
    posing = _mail("m9", "Dana Lee <mallory@evil.example>", "evil.example", "New bank details")
    text = render_plain(DigestInput(items=(posing,), broken=(), proposals=()))
    assert ("- [gmail] mallory@evil.example; looks like it's pretending to be Dana Lee: don't act on it: "
            "New bank details") in text.splitlines()


def test_a_person_with_two_known_addresses_is_named_from_either():
    """Dana's work and personal addresses are both known: neither is an impostor of the other."""
    people.replace_signals({"dana@acme.example": ("Dana Lee", people.Signals(sent=12, last_sent=NOW.timestamp())),
                            "dana.lee@gmail.com": ("Dana Lee", people.Signals(sent=5, last_sent=NOW.timestamp()))}, NOW)
    work = _mail("m1", "Dana Lee <dana@acme.example>", "acme.example", "Contract")
    home = _mail("m2", "Dana Lee <dana.lee@gmail.com>", "gmail.com", "Dinner")
    lines = render_plain(DigestInput(items=(work, home), broken=(), proposals=())).splitlines()
    assert "- [gmail] Dana Lee: Contract" in lines and "- [gmail] Dana Lee: Dinner" in lines


def test_a_known_person_writing_under_another_known_person_s_name_is_still_posing():
    people.replace_signals({"dana@acme.example": ("Dana Lee", people.Signals(sent=12, last_sent=NOW.timestamp())),
                            "mallory@evil.example": ("Mallory Ng", people.Signals(sent=2, last_sent=NOW.timestamp()))}, NOW)
    posing = _mail("m3", "Dana Lee <mallory@evil.example>", "evil.example", "New bank details")
    lines = render_plain(DigestInput(items=(posing,), broken=(), proposals=())).splitlines()
    assert ("- [gmail] mallory@evil.example; looks like it's pretending to be Dana Lee: don't act on it: "
            "New bank details") in lines


def test_digest_lines_name_verified_senders_without_their_address():
    item = _mail("m1", "Priya Raman <priya@corp.example>", "corp.example", "Move the 1:1?")
    text = render_plain(DigestInput(items=(item,), broken=(), proposals=()))
    assert "Priya Raman: Move the 1:1?" in text and "priya@corp.example" not in text


def test_an_item_triage_did_not_answer_is_not_sorted_and_no_reason_points_elsewhere(monkeypatch):
    from awareness import pipeline
    from awareness.session import ensure_session, open_store
    from awareness.triage import _parse

    # A reason that refers to another item says nothing on its own line.
    assert _parse('{"digest": {"0": "same sender as above", "1": "Weekly newsletter"}}', 2) == {
        0: (queue.Verdict.digest, ""), 1: (queue.Verdict.digest, "Weekly newsletter")}

    body = json.dumps({"digest": {"0": "Weekly newsletter"}})  # item 1 left out of the answer
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda *a, **k: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None, model="m"))
    commit_tick("gmail", [Change(app="gmail", item_id=f"m{i}", kind="email",
                                 summary={"from": "News <news@n.example>", "subject": f"Issue {i}"}) for i in range(2)], "1")
    store = open_store()
    try:
        pipeline._triage_all(store, ensure_session(store), datetime.now(UTC) + pipeline.timedelta(hours=1))
    finally:
        store.close()
    rows = {i.item_id: i for i in queue.list_in_states(ChangeState.digest)}
    assert rows["m0"].held is None and rows["m1"].held is Held.unanswered and rows["m1"].reason == ""
    text = render_plain(DigestInput(items=tuple(rows.values()), broken=(), proposals=()))
    assert "Issue 1 (not sorted: triage gave no answer)" in text
