"""A compaction's uid-less exact replay reads on v2 as on legacy (main c643c534b46, 4ff2f59bca6, c428737fbc8,
98451e19046, c187e96d5ca): the replay keeps its own minted uid, a display read reports it, a segment page keeps a
carried message in its original's slot and reads a carried tail's replay under its original's durable id, and a
pre-fix split of a spilled prompt paints once. Each case runs on both backends and compares their answers. No legacy
test or contract case reaches these inputs: each is a divergence the port's cold reviews reproduced (the package's
REVIEW-R1.md, attempt 4 F2, F4, F5 and attempt 5 F1, F2), pinned against legacy's own answer."""

from __future__ import annotations

from typing import Any

import pytest

from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView, Watermark
from persistence.conversation.sessions import NewSession
from tests.persistence_sqlite_v2.test_carried_original_display import legacy, v2  # noqa: F401

DISPLAY, ALL = TranscriptRead(view=TranscriptView.DISPLAY), TranscriptRead(view=TranscriptView.ALL)
UID = "a" * 32
SUMMARY = "[CONTEXT COMPACTION] earlier"


def _turns(store: Any) -> list[int]:
    store.sessions.create(NewSession("s", "cli"))
    return [store.messages.append("s", NewMessage(("user", "assistant")[i % 2], text, timestamp=1000.0 + i))
            for i, text in enumerate(("q1", "a1", "q2", "a2"))]


def _segments(store: Any, ids: list[int], *, tail: int) -> dict:
    m = store.messages
    first = m.transcript_segment_page("s", latest=False, after=None, count=3)
    m.compact("s", [NewMessage("user", SUMMARY, timestamp=2000.0), NewMessage("user", "q2", timestamp=1002.0),
                    NewMessage("assistant", "a2", timestamp=1003.0)],
              watermark=Watermark(last_active=ids[-1]), carried_tail_count=tail)
    # A durable id as the original row it names (an index into ``ids``), else the row's own (ids differ by backend).
    shape = lambda page: [(p.message.content, ids.index(p.durable_id) if p.durable_id in ids else  # noqa: E731
                           "own" if p.durable_id == p.message.row_id else p.durable_id) for p in page.messages]
    return {"whole": shape(m.transcript_segment_page("s", latest=False, after=None, count=20)),
            "after": shape(m.transcript_segment_page("s", latest=False, after=first.edge, count=5)),
            "latest": shape(m.transcript_segment_page("s", latest=True, after=None, count=2))}


def test_a_segment_page_keeps_a_carried_message_in_its_slot(legacy, v2):
    assert _segments(v2, _turns(v2), tail=0) == _segments(legacy, _turns(legacy), tail=0)


def test_a_segment_page_reads_a_tail_replay_under_its_originals_durable_id(legacy, v2):
    assert _segments(v2, _turns(v2), tail=2) == _segments(legacy, _turns(legacy), tail=2)


def _replay(store: Any, *, tail: int) -> tuple:
    store.sessions.create(NewSession("s", "cli"))
    m = store.messages
    m.append("s", NewMessage("user", "ask", timestamp=1, message_uid=UID))
    if not tail:
        m.append("s", NewMessage("assistant", "working", timestamp=2))
    m.compact("s", [NewMessage("user", "ask", timestamp=1)], watermark=m.active_watermark("s"),
              carried_tail_count=tail)
    return ([r.message_uid == UID for r in m.read_transcript("s", ALL)],
            [(r.content, r.message_uid == UID) for r in m.read_transcript("s", DISPLAY)], m.display_count("s"))


def test_a_display_read_reports_the_replays_own_uid(legacy, v2):
    assert _replay(v2, tail=0) == _replay(legacy, tail=0)


def test_a_tail_replay_takes_a_fresh_uid(legacy, v2):
    assert _replay(v2, tail=1) == _replay(legacy, tail=1) == ([True, False], [("ask", False)], 1)


def _spilled_split(store: Any) -> tuple:
    text = "x" * 65537
    store.sessions.create(NewSession("s", "cli"))
    m = store.messages
    m.append("s", NewMessage("user", text + "\n", timestamp=1, message_uid=UID))
    m.append("s", NewMessage("assistant", "working", timestamp=2))
    m.compact("s", [], watermark=m.active_watermark("s"))
    m.append("s", NewMessage("user", text, timestamp=1, message_uid=UID))   # a pre-fix build's stripped copy
    return ([len(r.content) for r in m.read_transcript("s", DISPLAY)], m.display_count("s"),
            [e.timestamp for e in m.read_session_timeline("s").entries])


def test_a_spilled_prompts_stripped_copy_paints_once(legacy, v2):
    assert _spilled_split(v2) == _spilled_split(legacy) == ([65538, 7], 2, [1.0])


def _carried_twice(store: Any) -> tuple:
    store.sessions.create(NewSession("s", "cli"))
    m = store.messages
    ids = [m.append("s", NewMessage(("user", "assistant")[i % 2], text, timestamp=1000.0 + i))
           for i, text in enumerate(("q1", "a1", "q2"))]
    first = m.transcript_segment_page("s", latest=False, after=None, count=3)
    copies = []
    for i, tail in enumerate((1, 0)):                           # a tail replay, then an ordinary replay of it
        out = m.compact("s", [NewMessage("user", f"{SUMMARY} {i}", timestamp=1000.0),
                              NewMessage("user", "q2", timestamp=1002.0)], watermark=m.active_watermark("s"),
                        carried_tail_count=tail)
        copies.append(int(out.rows[1].id))
    names = {ids[2]: "original", copies[0]: "first replay", copies[1]: "second replay"}
    return tuple([(p.message.content, names.get(int(p.durable_id), "own")) for p in m.transcript_segment_page(
        "s", latest=False, after=after, count=10).messages] for after in (None, first.edge))


def test_a_replay_carried_on_keeps_its_own_durable_id_and_releases_the_cursor(legacy, v2):
    assert _carried_twice(v2) == _carried_twice(legacy)


def _split_segments(store: Any, size: int) -> tuple:
    text = "x" * size
    store.sessions.create(NewSession("s", "cli"))
    m = store.messages
    names = {m.append("s", NewMessage("user", text + "\n", timestamp=1, message_uid=UID)): "original",
             m.append("s", NewMessage("assistant", "working", timestamp=2)): "working"}
    m.compact("s", [], watermark=m.active_watermark("s"))
    m.append("s", NewMessage("user", text, timestamp=1, message_uid=UID))   # a pre-fix build's stripped copy
    shape = lambda page: [(len(p.message.content), names.get(int(p.durable_id))) for p in page.messages]  # noqa: E731
    first = m.transcript_segment_page("s", latest=False, after=None, count=1)
    return (shape(m.transcript_segment_page("s", latest=False, after=None, count=10)),
            shape(m.transcript_segment_page("s", latest=True, after=None, count=10)),
            shape(first) + shape(m.transcript_segment_page("s", latest=False, after=first.edge, count=5)))


@pytest.mark.parametrize("size", [5, 65537])                    # inline, and spilled past the 64 KiB threshold
def test_a_split_prompt_keeps_its_slot_on_a_segment_page(legacy, v2, size):
    assert _split_segments(v2, size) == _split_segments(legacy, size)
