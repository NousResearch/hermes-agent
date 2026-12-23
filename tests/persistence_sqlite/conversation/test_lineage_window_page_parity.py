"""A display page read from the rows around it is the page the whole-lineage read cuts (#164919 follow-up).

In-place compaction keeps one segment growing, so a long chat with one rotation behind it read its whole
newest segment (520 MB of a 29,000-row one) for every 120-row page. ``lineage_window`` loads an id range and
the rows linked to it instead. Generated histories hold every shape the display dedupe has a rule for; every
page of every walk is compared with the whole-lineage read's.
"""

import json
import random
from collections import Counter

import pytest

from persistence.conversation.messages import TranscriptCursor, TranscriptView
from persistence.core.identity import MessageId
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import lineage_window, transcript_paging
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from session_rules.turns import (
    INFLIGHT_TASK_RESTATEMENT, MODEL_ONLY_DISPLAY_METADATA_KEY, _INFLIGHT_TASK_REPLAY_HEADER, record_absorbed_message,
)

START = 1_780_000_000.0
# 165 and 198: a row that absorbed a prompt is reached only past rows other chats wrote in between.
SEEDS = (*range(10), 165, 198)


class _History:
    """Random operations of the transcript writers, as the rows they leave behind."""

    def __init__(self, db: StoreHolder, seed: int) -> None:
        self.db, self.rng, self.seen = db, random.Random(seed), Counter()
        self.clock, self.minted = START, 0
        self.sid, self.live = "seg-0", []  # live: the active messages, each with its row id
        create_session(db, self.sid, source="desktop")
        create_session(db, "other", source="desktop")

    def _sql(self, sql: str, *params) -> None:
        self.db._execute_write(lambda conn: conn.execute(sql, params))

    def _insert(self, msg: dict) -> dict:
        for _ in range(self.rng.choice((0, 0, 2, 3))):  # another chat writes to the same store in between
            append_messages_batch(self.db, "other", [{"role": "user", "content": "elsewhere", "timestamp": self.clock}])
            self.seen["interleaved write"] += 1
        row = {k: v for k, v in msg.items() if k != "id"}
        append_messages_batch(self.db, self.sid, [row])
        return {**msg, "id": row["_row_id"], "message_uid": row["message_uid"]}

    def _flag(self, msg: dict, *, compacted: int) -> None:
        self._sql("UPDATE messages SET active = 0, compacted = ? WHERE id = ?", compacted, msg["id"])

    def append(self) -> None:
        self.minted += 1
        self.clock += self.rng.choice((0.0, 1.0, 1.0, 1.0))
        role = self.rng.choice(("user", "user", "assistant", "tool"))
        msg = {"role": role, "content": self.rng.choice(("same words", f" words {self.minted}\n", f"words {self.minted}")),
               "timestamp": self.clock}
        if role == "tool":
            msg.update(tool_call_id=f"c{self.minted}", tool_name="terminal")
        kind = self.rng.random()
        if kind < 0.06:
            msg["display_metadata"] = {MODEL_ONLY_DISPLAY_METADATA_KEY: True}
            self.seen["model-only"] += 1
        elif kind < 0.1 and role == "user":
            msg.update(display_kind="steer", api_content="steer words")
        self.live.append(self._insert(msg))

    def _copy(self, msg: dict) -> dict:
        """A carried copy: the uid stays; the clock, the outer whitespace or a tool body may not."""
        copy = {k: v for k, v in msg.items() if k != "id"}
        change = self.rng.random()
        if change < 0.15:
            self.clock += 1.0
            copy["timestamp"] = self.clock
            self.seen["restamped copy"] += 1
        elif change < 0.5:
            copy["content"] = "stub" if copy["role"] == "tool" else copy["content"].strip()
        return copy

    def compact(self, rotate: bool) -> None:
        carried = [msg for msg in self.live[-6:] if self.rng.random() < 0.7]
        summary = {"role": "user", "content": "summary", "timestamp": self.clock, "_compressed_summary": True}
        if self.live and self.rng.random() < 0.5:  # the summary wrapped around a message keeps its uid
            held = self.rng.choice(self.live)
            summary["message_uid"] = held["message_uid"]
            self.seen["carrier"] += 1
            if self.rng.random() < 0.5:
                summary.update(content=f"summary\n{_INFLIGHT_TASK_REPLAY_HEADER}\nx", _absorbed_message_uids=[held["message_uid"]])
        copies = [summary, *map(self._copy, carried)]
        if self.live and self.rng.random() < 0.3:
            asked = self.rng.choice(self.live)
            copies.append({"role": "user", "content": f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{asked['content']}",
                           "display_metadata": {INFLIGHT_TASK_RESTATEMENT: True}, "timestamp": self.clock,
                           "message_uid": asked["message_uid"]})
            self.seen["restated"] += 1
        if rotate:
            child = f"{self.sid[:4]}{int(self.sid[4:]) + 1}"
            publish_compression_child(self.db, parent_session_id=self.sid, child_session_id=child, source="desktop",
                                      messages=[copies.pop(0)], require_compression_lease=False)
            self.sid = child
            self.seen["rotation"] += 1
        else:
            for msg in self.live:
                self._flag(msg, compacted=int(msg not in carried or self.rng.random() < 0.3))
            self.seen["in-place compaction"] += 1
        published = [dict(row) for row in self.db._read_all(
            "SELECT id, role, content, timestamp, message_uid FROM messages WHERE session_id = ?", (self.sid,))] if rotate else []
        self.live = [*published, *(self._insert(msg) for msg in copies)]

    def rewind(self) -> None:
        cut = self.rng.randrange(len(self.live) + 1)
        for msg in self.live[cut:]:
            self._flag(msg, compacted=0)
        self.seen["rewind"] += len(self.live) - cut
        del self.live[cut:]

    def fold(self) -> None:
        """Two neighbouring prompts merged: the fold keeps the first one's uid and clock, and names the other."""
        pairs = [i for i in range(len(self.live) - 1) if self.live[i]["role"] == self.live[i + 1]["role"] == "user"]
        if not pairs:
            return
        at = self.rng.choice(pairs)
        first, second = self.live[at:at + 2]
        for msg in (first, second):
            self._flag(msg, compacted=self.rng.randrange(2))
        merged = {k: v for k, v in first.items() if k != "id"}
        record_absorbed_message(merged, second)
        self.live[at:at + 2] = [self._insert({**merged, "content": f"{first['content']}\n\n{second['content']}"})]
        self.seen["absorbed uid"] += 1

    def lineage_ids(self) -> list[int]:
        return [row[0] for row in self.db._read_all("SELECT id FROM messages WHERE session_id != 'other' ORDER BY id", ())]

    def scar(self) -> None:
        """Legacy rows: no uid, no display index, a forward link of a verified copy."""
        ids = self.lineage_ids()
        for row_id in self.rng.sample(ids, len(ids) // 12):
            self._sql("UPDATE messages SET message_uid = NULL WHERE id = ?", row_id)
            self.seen["no uid"] += 1
        for row_id in self.rng.sample(ids, len(ids) // 12):
            self._sql("UPDATE messages SET display_order = NULL, display_identity = NULL WHERE id = ?", row_id)
            self.seen["no display index"] += 1
        links = self.db._read_all(
            "SELECT a.id, MIN(b.id) FROM messages a JOIN messages b ON b.session_id = a.session_id AND b.id > a.id "
            "AND b.active = 1 WHERE a.active = 0 AND a.compacted = 1 GROUP BY a.id", ())
        for source, target in self.rng.sample(links, min(2, len(links))):
            self._sql("UPDATE messages SET display_order = ? WHERE id IN (?, ?)", target, source, target)
            self.seen["forward link"] += 1


def _grow(db: StoreHolder, seed: int, steps: int, segments: int) -> _History:
    history = _History(db, seed)
    for step in range(steps):
        if step and step % (steps // segments) == 0:
            history.compact(rotate=True)
        draw = history.rng.random()
        if draw < 0.74:
            history.append()
        elif draw < 0.81:
            history.compact(rotate=False)
        elif draw < 0.90:
            history.fold()
        else:
            history.rewind()
    if seed % 2:
        history.scar()
    return history


def _pages(db: StoreHolder, tip: str, cursors: list, size: int) -> list:
    """Every page of the latest, cursor, offset and oldest-first walks, and the page before each of *cursors*."""
    def page(**request):
        rows, more, cursor = get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True, limit=size, **request)
        return rows, more, cursor and cursor.encode(), cursor

    pages = []
    for walk in ("cursor", "latest", "oldest", "given"):
        request: dict = {"latest": walk != "oldest"}
        for turn in range(len(cursors) if walk == "given" else 400):
            if walk == "given":
                request["before_cursor"] = cursors[turn]
            elif walk != "cursor":
                request["offset"] = turn * size
            *seen, cursor = page(**request)
            pages.append((walk, turn, seen))
            if walk != "given" and not seen[1]:
                break
            if walk == "cursor":
                request["before_cursor"] = cursor
    return pages


def _whole_lineage_read(patch) -> None:
    for module_read in ("read_lineage_window_page", "read_lineage_tail_page"):
        patch.setattr(transcript_paging, module_read, lambda *_args, **_kwargs: None)


def test_every_page_is_the_whole_lineage_reads_page(tmp_path, monkeypatch):
    monkeypatch.setattr(lineage_window, "_MARGIN", 2)  # small histories: the range must not reach their ends at once
    answered, seen = Counter(), Counter()
    read_window = transcript_paging.read_lineage_window_page

    def counted(*args, **kwargs):
        found = read_window(*args, **kwargs)
        answered["window" if found is not None else "fallback"] += 1
        return found

    monkeypatch.setattr(transcript_paging, "read_lineage_window_page", counted)
    for seed in SEEDS:
        db = StoreHolder(tmp_path / f"{seed}.db")
        db._conn.execute("PRAGMA synchronous = OFF")  # hundreds of one-row writes
        try:
            history = _grow(db, seed, steps=110, segments=1 + seed % 4)
            seen += history.seen
            ids = history.lineage_ids()
            cursors = [TranscriptCursor.for_lineage(position=history.rng.choice(ids), durable_id=MessageId(row_id),
                                                    view=TranscriptView.DISPLAY, lineage_root="seg-0")
                       for row_id in history.rng.sample(ids, 25)]
            size = 1 + seed % 5
            pages = _pages(db, history.sid, cursors, size)
            with monkeypatch.context() as patch:
                _whole_lineage_read(patch)
                expected = _pages(db, history.sid, cursors, size)
            for got, want in zip(pages, expected):
                assert got == want, (seed, want[:2])
            assert len(pages) == len(expected)
        finally:
            db.close()
    assert answered["window"] > 20 * answered["fallback"], answered
    missing = {"model-only", "restamped copy", "carrier", "restated", "rotation", "in-place compaction", "rewind",
               "absorbed uid", "no uid", "no display index", "forward link", "interleaved write"} - set(seen)
    assert not missing, missing
