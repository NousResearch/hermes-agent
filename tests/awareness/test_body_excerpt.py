"""Behaviour contract for the body excerpt (Teknium's ruling): triage and the wake see a mail's own
words, not its 200-char snippet. The watcher reads the full message in its no-model tick, and the
summary keeps a cleaned excerpt: quoted history and signature cut, at most BODY_EXCERPT_CHARS."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from awareness.pull import body_excerpt, summarize
from awareness.watchers import BODY_EXCERPT_CHARS, DEFINITIONS

NOW = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)
BODY = ("Hi Alex,\n\nThe board moved the pilot review to Thursday 10:00, room 4B. Please bring the signed\n"
        "contract.\n\nThanks,\n-- \nDana Lee | Acme\n\nOn Mon, Dec 7, 2026 at 9:00 AM Alex <alex@northwind.example> wrote:\n"
        "> Any news on the review date?\n")


def test_the_excerpt_keeps_the_new_words_and_cuts_history_signature_and_length():
    text = body_excerpt(BODY)
    assert "Thursday 10:00, room 4B" in text
    assert "Dana Lee | Acme" not in text and "Any news" not in text and "wrote:" not in text
    long = body_excerpt("word " * 2000)
    assert len(long) <= BODY_EXCERPT_CHARS + 2 and long.endswith("…")


def test_the_watcher_reads_the_full_message_and_triage_gets_its_words():
    from awareness.queue import ChangeSource, ChangeState, QueuedChange
    from awareness.triage import _payload

    gmail = DEFINITIONS["gmail"]
    # A listing item that already has its subject is still read in full: it has no text yet.
    assert gmail.detail is not None and gmail.detail.args["format"] == "full"
    assert gmail.detail_unless not in {"subject": "Pilot review moved", "id": "m1"}
    summary = summarize(gmail, {"id": "m1", "snippet": "Hi Alex, the board moved the pilot review. The new date",
                                "messageText": BODY, "payload": {"headers": [
                                    {"name": "From", "value": "Dana Lee <dana@acme.example>"},
                                    {"name": "Subject", "value": "Pilot review moved"}]}})
    item = QueuedChange(account="gmail", app="gmail", item_id="m1", kind="email", summary=summary,
                        received_at=NOW.isoformat(), source=ChangeSource.pull, state=ChangeState.drained)
    row = json.loads(_payload([item], NOW, lambda _item: False))[0]
    assert "Thursday 10:00, room 4B" in row["body_excerpt"]
