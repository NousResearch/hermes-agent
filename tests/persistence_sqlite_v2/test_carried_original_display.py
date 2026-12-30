"""036 pp-b3, C2's read side (B1): a carried original's display edit applies on display reads only.

A message a compaction carries forward is stored as its original (archived) plus a live copy hidden from display, and
a ``display`` edit over the original holding the live-carry marker (part ordinal 14, ``display``, naming the copy's
entry) and, for a migrated pair, the copy's differing display cells. Display reads show the original's slot with
that edit applied, as before. The ALL and ACTIVE reads now keep the original's own cells, as legacy stores them:
``absorbed_message_uids`` None (ordinal 14 is that cell's slot) and the original's display kind and metadata.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView, Watermark
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.conversation._messages_log import append_edit
from persistence.sqlite_v2.conversation._parts import Part, slot_part, unset_part_at
from session_rules.turns import SUMMARY_PREFIX

ALL = TranscriptRead(view=TranscriptView.ALL)
DISPLAY = TranscriptRead(view=TranscriptView.DISPLAY)
META = {"origin": "desktop"}


@pytest.fixture
def v2(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "v2"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()


@pytest.fixture
def legacy(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "legacy"
    home.mkdir()
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as handle:
        yield handle


def _carried(store: Any, sid: str, *, copy_kind: Any = None, copy_meta: Any = META, q2_meta: Any = META) -> list:
    """Two turns (``q2`` with ``q2_meta``), a compaction carrying ``q2`` forward (the copy with ``copy_kind`` and
    ``copy_meta``), four later replies. Returns the ids of the four original rows."""
    store.sessions.create(NewSession(SessionId(sid), "cli"))
    outcomes = store.messages.append_batch(SessionId(sid), [
        NewMessage("user", "q1", timestamp=1000.0, display_metadata=META),
        NewMessage("assistant", "a1", timestamp=1001.0),
        NewMessage("user", "q2", timestamp=1002.0, display_metadata=q2_meta),
        NewMessage("assistant", "a2", timestamp=1003.0)]).outcomes
    ids = [o.id for o in outcomes]
    # A copy whose display cells differ names its original's uid: since main c643c534b46, 4ff2f59bca6 a uid-less
    # replay keeps its own uid and links to the original only when its display cells are the original's.
    named = outcomes[2].message_uid if (copy_kind, copy_meta) != (None, q2_meta) else None
    store.messages.compact(SessionId(sid), [
        NewMessage("user", f"{SUMMARY_PREFIX}\nearlier", timestamp=1010.0),
        NewMessage("user", "q2", timestamp=1002.0, display_kind=copy_kind, display_metadata=copy_meta,
                   message_uid=named)],
        watermark=Watermark(last_active=ids[-1]), carried_tail_count=1)
    store.messages.append_batch(SessionId(sid), [NewMessage("assistant", f"later {i}", timestamp=1020.0 + i)
                                                 for i in range(4)])
    return ids


def _migrated(store: Any, sid: str, original: int) -> None:
    """Rewrite the native carry edit over ``original`` to the one pp-migrate writes for a carried pair
    (``_fwd_entries._carry_parts`` at ``a4527d38526``): the marker naming the copy, then each display cell of the copy
    that differs from the original's (its display kind; ``UNSET`` for the display metadata it lacks)."""
    def write(conn: Any) -> None:
        seq = conn.execute("SELECT seq FROM messages WHERE id = ?", (original,)).fetchone()[0]
        edits = conn.execute("SELECT id FROM messages WHERE session_id = ? AND kind = 'edit' AND to_seq = ? "
                             "AND edit_op = 'display'", (sid, seq)).fetchall()
        assert len(edits) == 1, "the native compaction wrote one carry edit"
        # The copy is the one the native marker names: since main c643c534b46 a uid-less replay has its own uid.
        copy = int(conn.execute("SELECT body FROM parts WHERE message_id = ? AND ordinal = 14",
                                (edits[0][0],)).fetchone()[0])
        conn.execute("DELETE FROM parts WHERE message_id = ?", (edits[0][0],))
        conn.execute("DELETE FROM messages WHERE id = ?", (edits[0][0],))
        append_edit(conn, sid, seq, "display", [
            Part(14, "annotation", "plain", audience="display", body=str(copy)),
            slot_part("display_kind", "note"), unset_part_at(7)], now=time.time())
    store.holder().write(write)


def _again(store: Any, sid: str, *, copy_kind: Any = None, copy_meta: Any = META) -> None:
    """A second compaction carrying ``q2`` forward again (its write-time display dedupe reads the carried original)."""
    store.messages.compact(SessionId(sid), [
        NewMessage("user", f"{SUMMARY_PREFIX}\nagain", timestamp=1030.0),
        NewMessage("user", "q2", timestamp=1002.0, display_kind=copy_kind, display_metadata=copy_meta)],
        watermark=Watermark(last_active=store.messages.read_transcript(SessionId(sid))[-1].id), carried_tail_count=1)


SCENARIOS = ("native", "migrated", "native-again", "migrated-again")


def scenario(store: Any, name: str, sid: str = "c2") -> int:
    """Build ``name`` in ``store``: a carried ``q2`` by the provider's compaction (``native``, the copy's cells equal
    to the original's) or as pp-migrate lays out a pair whose copy's display cells differ (``migrated``), optionally
    compacted ``-again``. Returns the original's id."""
    migrated = name.startswith("migrated")
    kind, meta = ("note", None) if migrated else (None, META)
    original = int(_carried(store, sid, copy_kind=kind, copy_meta=meta)[2])
    if migrated:
        _migrated(store, sid, original)
    if name.endswith("-again"):
        _again(store, sid, copy_kind=kind, copy_meta=meta)
    return original


def _short(content: Any) -> Any:
    return content[:12] if isinstance(content, str) else content


def _cells(row: Any) -> tuple:
    return (row.role, _short(row.content), row.visibility.value, row.display_kind, json.dumps(row.display_metadata),
            row.absorbed_message_uids)


def _all_reads(store: Any, sid: str) -> dict:
    s = SessionId(sid)
    return {
        "transcript": [_cells(r) for r in store.messages.read_transcript(s, ALL)],
        "page": [_cells(r) for r in store.messages.read_transcript_page(s, TranscriptRead(view=TranscriptView.ALL,
                                                                                         limit=50)).rows],
        "conversation": [(m.role, _short(m.content), m.display_kind, json.dumps(m.display_metadata),
                          m.as_openai_message().get("_absorbed_message_uids"))
                         for m in store.messages.read_conversation(s, ConversationRequest(view=TranscriptView.ALL))],
        "active": [_cells(r) for r in store.messages.read_transcript(s)],
    }


def _display_reads(store: Any, sid: str, original: int) -> dict:
    """Every display reader of the session, ids replaced by their place in the session's ALL read."""
    s = SessionId(sid)
    place = {int(r.id): i for i, r in enumerate(store.messages.read_transcript(s, ALL))}

    def shown(row: Any) -> tuple:
        return (place.get(int(row.id), "?"), _cells(row))

    page = store.messages.read_transcript(s, DISPLAY)
    prompt = store.messages.read_prompt_page(s, original, limit=50)
    single = store.messages.read_display_message(s, original)
    timeline = store.messages.read_session_timeline(s)
    segment = store.messages.transcript_segment_page(s, latest=True, after=None, count=50)
    return {
        "transcript": [shown(r) for r in page],
        "page": [shown(r) for r in store.messages.read_transcript_page(s, TranscriptRead(view=TranscriptView.DISPLAY,
                                                                                         limit=3, latest=True)).rows],
        "conversation": [(place.get(m.row_id), m.role, _short(m.content), m.display_kind,
                          json.dumps(m.display_metadata))
                         for m in store.messages.read_conversation(s, ConversationRequest(
                             view=TranscriptView.DISPLAY, include_row_ids=True))],
        "resume": [(place.get(m.row_id), m.role, _short(m.content), m.display_kind)
                   for m in store.messages.read_resume_conversations(s).display],
        "generations": [(place.get(int(p.durable_id)), p.message.role, _short(p.message.content),
                         p.message.display_kind) for p in store.messages.display_generations(s, [s])],
        "segment": [(place.get(int(p.durable_id)), p.message.role, _short(p.message.content), p.message.display_kind)
                    for p in segment.messages],
        "count": store.messages.display_count(s),
        "prompt": None if prompt is None else ([shown(r) for r in prompt.messages], prompt.offset, prompt.total),
        "single": None if single is None else shown(single),
        "timeline": [(place.get(int(e.row_id)), e.preview) for e in timeline.entries],
    }


@pytest.mark.parametrize("name", SCENARIOS)
def test_a_carried_original_reads_its_own_cells_on_all_and_active(v2: Any, legacy: Any, name: str):
    """Red at 2bd1fd8a9a3: the original's ALL read carried the marker as absorbed_message_uids (and, migrated, the
    copy's display kind and metadata). Legacy, given the same compactions, stores the original's own cells."""
    original = scenario(v2, name)
    kind, meta = ("note", None) if name.startswith("migrated") else (None, META)
    _carried(legacy, "c2", copy_kind=kind, copy_meta=meta)
    if name.endswith("-again"):
        _again(legacy, "c2", copy_kind=kind, copy_meta=meta)
    row = next(r for r in v2.messages.read_transcript(SessionId("c2"), ALL) if int(r.id) == original)
    assert (row.absorbed_message_uids, row.display_kind, row.display_metadata) == (None, None, META)
    got, want = _all_reads(v2, "c2"), _all_reads(legacy, "c2")
    for read in ("transcript", "page", "conversation", "active"):
        assert got[read] == want[read], read


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_display_read_of_a_carried_original_is_as_before(v2: Any, name: str):
    """Every display reader (the DISPLAY transcript and its pages, the display conversation and the resume display,
    the display generations and segment page, display_count, the prompt page, read_display_message, the timeline)
    gives what it gave at 2bd1fd8a9a3 (``BEFORE``, from ``scratch/runs/r0d4c90/pp-b3/probe_display.py`` there), but
    for the segment page, which shows the carried original ``q2`` in its slot as legacy does (main c428737fbc8,
    98451e19046: the carried message keeps its original's display slot; its hidden copy no longer hides it), and the
    carried original's ``absorbed_message_uids``, which read the live-carry marker's digits and is the copy's own
    (None) as legacy shows it (main c428737fbc8; 036 port-n2)."""
    original = scenario(v2, name)
    assert json.loads(json.dumps(_display_reads(v2, "c2", original))) == BEFORE[name]


@pytest.mark.parametrize("name", ["native", "migrated"])
def test_a_repair_naming_a_carried_original_resolves_as_legacy(v2: Any, legacy: Any, name: str):
    """A batch row whose repair_target names a carried original resolves where legacy's does (an archived row's one
    active exact clone, else the row). Red at 2bd1fd8a9a3 on ``native``: the marker in slot 14 kept the original from
    matching its equal live copy, so the repair landed on the archived original."""
    kind, meta = ("note", None) if name == "migrated" else (None, META)
    original = scenario(v2, name)
    legacy_original = int(_carried(legacy, "c2", copy_kind=kind, copy_meta=meta)[2])

    def repaired(store: Any, row_id: int) -> tuple:
        s = SessionId("c2")
        place = {int(r.id): i for i, r in enumerate(store.messages.read_transcript(s, ALL))}
        out = store.messages.append_batch(s, [NewMessage("user", "q2 edited", timestamp=1002.0,
                                                         repair_target=row_id)]).outcomes[0]
        return place.get(int(out.id)), out.disposition, _all_reads(store, "c2")
    assert repaired(v2, original) == repaired(legacy, legacy_original)


# ------------------------------------------------------------------ review R1: writers of a carried original

def test_taking_a_mirrored_reaction_keeps_what_displays_show(v2: Any):
    """The take marked the mirrored reaction seen by writing the original's own
    metadata as a display edit, which then replaced the copy's metadata on every display read. The take reads the row
    as displays show it, as it did at 2bd1fd8a9a3."""
    sid = SessionId("c2")
    reacted = {"origin": "desktop", "reactions": [{"author": "user", "emoji": "thumb", "at": 1010.0}]}
    original = int(_carried(v2, "c2", copy_kind="note", copy_meta=None, q2_meta=reacted)[2])
    _migrated(v2, "c2", original)

    def shown() -> tuple:
        return (v2.messages.read_display_message(sid, original).display_metadata,
                next(r.display_metadata for r in v2.messages.read_transcript(sid, DISPLAY) if int(r.id) == original))
    before = shown()
    assert before[0] == before[1] == {"reactions": [{"emoji": "thumb", "author": "user", "at": 1010.0}]}
    assert [int(u.row_id) for u in v2.messages.take_unseen_reactions(sid)] == [original]
    assert shown() == before


def test_a_reaction_on_a_carried_original_reads_no_payload(v2: Any, monkeypatch: pytest.MonkeyPatch):
    """Set_reaction filled the original's own spilled metadata (a payload read while
    the writer is held) where 2bd1fd8a9a3 filled only the cells displays show (here none spilled)."""
    from persistence.sqlite_v2.conversation import _payloads
    sid = SessionId("c2")
    big = {"origin": "desktop", "long": "x" * 100_000}
    original = int(_carried(v2, "c2", copy_kind="note", copy_meta=None, q2_meta=big)[2])
    _migrated(v2, "c2", original)
    real, read = _payloads.fetch_bodies, []

    def counting(conn: Any, shas: Any) -> Any:
        out = real(conn, shas)
        read.extend(out)
        return out
    monkeypatch.setattr(_payloads, "fetch_bodies", counting)
    assert [r.emoji for r in v2.messages.set_reaction(sid, original, "thumb", author="user")] == ["thumb"]
    assert read == []


# The display reads at 2bd1fd8a9a3, places in the session's ALL read (2 the original, 5 the live copy).
BEFORE = {'native': {'transcript': [[0, ['user', 'q1', 'compaction_archived', None, '{"origin": "desktop"}', None]],
                           [1, ['assistant', 'a1', 'compaction_archived', None, 'null', None]],
                           [2, ['user', 'q2', 'active', None, '{"origin": "desktop"}', None]],
                           [4, ['user', '[CONTEXT COM', 'active', None, 'null', None]],
                           [6, ['assistant', 'later 0', 'active', None, 'null', None]],
                           [7, ['assistant', 'later 1', 'active', None, 'null', None]],
                           [8, ['assistant', 'later 2', 'active', None, 'null', None]],
                           [9, ['assistant', 'later 3', 'active', None, 'null', None]]],
            'page': [[7, ['assistant', 'later 1', 'active', None, 'null', None]],
                     [8, ['assistant', 'later 2', 'active', None, 'null', None]],
                     [9, ['assistant', 'later 3', 'active', None, 'null', None]]],
            'conversation': [[0, 'user', 'q1', None, '{"origin": "desktop"}'],
                             [1, 'assistant', 'a1', None, 'null'],
                             [5, 'user', 'q2', None, '{"origin": "desktop"}'],
                             [4, 'user', '[CONTEXT COM', None, 'null'],
                             [6, 'assistant', 'later 0', None, 'null'],
                             [7, 'assistant', 'later 1', None, 'null'],
                             [8, 'assistant', 'later 2', None, 'null'],
                             [9, 'assistant', 'later 3', None, 'null']],
            'resume': [[0, 'user', 'q1', None],
                       [1, 'assistant', 'a1', None],
                       [5, 'user', 'q2', None],
                       [4, 'user', '[CONTEXT COM', None],
                       [6, 'assistant', 'later 0', None],
                       [7, 'assistant', 'later 1', None],
                       [8, 'assistant', 'later 2', None],
                       [9, 'assistant', 'later 3', None]],
            'generations': [[0, 'user', 'q1', None],
                            [1, 'assistant', 'a1', None],
                            [2, 'user', 'q2', None],
                            [4, 'user', '[CONTEXT COM', None],
                            [6, 'assistant', 'later 0', None],
                            [7, 'assistant', 'later 1', None],
                            [8, 'assistant', 'later 2', None],
                            [9, 'assistant', 'later 3', None]],
            'segment': [[0, 'user', 'q1', None],
                        [1, 'assistant', 'a1', None],
                        [2, 'user', 'q2', None],
                        [4, 'user', '[CONTEXT COM', None],
                        [6, 'assistant', 'later 0', None],
                        [7, 'assistant', 'later 1', None],
                        [8, 'assistant', 'later 2', None],
                        [9, 'assistant', 'later 3', None]],
            'count': 8,
            'prompt': [[[2, ['user', 'q2', 'active', None, '{"origin": "desktop"}', None]],
                        [4, ['user', '[CONTEXT COM', 'active', None, 'null', None]],
                        [6, ['assistant', 'later 0', 'active', None, 'null', None]],
                        [7, ['assistant', 'later 1', 'active', None, 'null', None]],
                        [8, ['assistant', 'later 2', 'active', None, 'null', None]],
                        [9, ['assistant', 'later 3', 'active', None, 'null', None]]],
                       2,
                       8],
            'single': [2, ['user', 'q2', 'compaction_archived', None, '{"origin": "desktop"}', None]],
            'timeline': [[0, 'q1'], [2, 'q2']]},
 'migrated': {'transcript': [[0, ['user', 'q1', 'compaction_archived', None, '{"origin": "desktop"}', None]],
                             [1, ['assistant', 'a1', 'compaction_archived', None, 'null', None]],
                             [2, ['user', 'q2', 'active', 'note', 'null', None]],
                             [4, ['user', '[CONTEXT COM', 'active', None, 'null', None]],
                             [6, ['assistant', 'later 0', 'active', None, 'null', None]],
                             [7, ['assistant', 'later 1', 'active', None, 'null', None]],
                             [8, ['assistant', 'later 2', 'active', None, 'null', None]],
                             [9, ['assistant', 'later 3', 'active', None, 'null', None]]],
              'page': [[7, ['assistant', 'later 1', 'active', None, 'null', None]],
                       [8, ['assistant', 'later 2', 'active', None, 'null', None]],
                       [9, ['assistant', 'later 3', 'active', None, 'null', None]]],
              'conversation': [[0, 'user', 'q1', None, '{"origin": "desktop"}'],
                               [1, 'assistant', 'a1', None, 'null'],
                               [5, 'user', 'q2', 'note', 'null'],
                               [4, 'user', '[CONTEXT COM', None, 'null'],
                               [6, 'assistant', 'later 0', None, 'null'],
                               [7, 'assistant', 'later 1', None, 'null'],
                               [8, 'assistant', 'later 2', None, 'null'],
                               [9, 'assistant', 'later 3', None, 'null']],
              'resume': [[0, 'user', 'q1', None],
                         [1, 'assistant', 'a1', None],
                         [5, 'user', 'q2', 'note'],
                         [4, 'user', '[CONTEXT COM', None],
                         [6, 'assistant', 'later 0', None],
                         [7, 'assistant', 'later 1', None],
                         [8, 'assistant', 'later 2', None],
                         [9, 'assistant', 'later 3', None]],
              'generations': [[0, 'user', 'q1', None],
                              [1, 'assistant', 'a1', None],
                              [2, 'user', 'q2', 'note'],
                              [4, 'user', '[CONTEXT COM', None],
                              [6, 'assistant', 'later 0', None],
                              [7, 'assistant', 'later 1', None],
                              [8, 'assistant', 'later 2', None],
                              [9, 'assistant', 'later 3', None]],
              'segment': [[0, 'user', 'q1', None],
                          [1, 'assistant', 'a1', None],
                          [2, 'user', 'q2', 'note'],
                          [4, 'user', '[CONTEXT COM', None],
                          [6, 'assistant', 'later 0', None],
                          [7, 'assistant', 'later 1', None],
                          [8, 'assistant', 'later 2', None],
                          [9, 'assistant', 'later 3', None]],
              'count': 8,
              'prompt': None,
              'single': [2, ['user', 'q2', 'compaction_archived', 'note', 'null', None]],
              'timeline': [[0, 'q1']]},
 'native-again': {'transcript': [[0, ['user', 'q1', 'compaction_archived', None, '{"origin": "desktop"}', None]],
                                 [1, ['assistant', 'a1', 'compaction_archived', None, 'null', None]],
                                 [2, ['user', 'q2', 'active', None, '{"origin": "desktop"}', None]],
                                 [4, ['user', '[CONTEXT COM', 'compaction_archived', None, 'null', None]],
                                 [6, ['assistant', 'later 0', 'compaction_archived', None, 'null', None]],
                                 [7, ['assistant', 'later 1', 'compaction_archived', None, 'null', None]],
                                 [8, ['assistant', 'later 2', 'compaction_archived', None, 'null', None]],
                                 [10, ['user', '[CONTEXT COM', 'active', None, 'null', None]]],
                  'page': [[7, ['assistant', 'later 1', 'compaction_archived', None, 'null', None]],
                           [8, ['assistant', 'later 2', 'compaction_archived', None, 'null', None]],
                           [10, ['user', '[CONTEXT COM', 'active', None, 'null', None]]],
                  'conversation': [[0, 'user', 'q1', None, '{"origin": "desktop"}'],
                                   [1, 'assistant', 'a1', None, 'null'],
                                   [11, 'user', 'q2', None, '{"origin": "desktop"}'],
                                   [4, 'user', '[CONTEXT COM', None, 'null'],
                                   [6, 'assistant', 'later 0', None, 'null'],
                                   [7, 'assistant', 'later 1', None, 'null'],
                                   [8, 'assistant', 'later 2', None, 'null'],
                                   [10, 'user', '[CONTEXT COM', None, 'null']],
                  'resume': [[0, 'user', 'q1', None],
                             [1, 'assistant', 'a1', None],
                             [11, 'user', 'q2', None],
                             [4, 'user', '[CONTEXT COM', None],
                             [6, 'assistant', 'later 0', None],
                             [7, 'assistant', 'later 1', None],
                             [8, 'assistant', 'later 2', None],
                             [10, 'user', '[CONTEXT COM', None]],
                  'generations': [[0, 'user', 'q1', None],
                                  [1, 'assistant', 'a1', None],
                                  [2, 'user', 'q2', None],
                                  [4, 'user', '[CONTEXT COM', None],
                                  [6, 'assistant', 'later 0', None],
                                  [7, 'assistant', 'later 1', None],
                                  [8, 'assistant', 'later 2', None],
                                  [10, 'user', '[CONTEXT COM', None]],
                  'segment': [[0, 'user', 'q1', None],
                              [1, 'assistant', 'a1', None],
                              [2, 'user', 'q2', None],
                              [4, 'user', '[CONTEXT COM', None],
                              [6, 'assistant', 'later 0', None],
                              [7, 'assistant', 'later 1', None],
                              [8, 'assistant', 'later 2', None],
                              [10, 'user', '[CONTEXT COM', None]],
                  'count': 8,
                  'prompt': [[[2, ['user', 'q2', 'active', None, '{"origin": "desktop"}', None]],
                              [4, ['user', '[CONTEXT COM', 'compaction_archived', None, 'null', None]],
                              [6, ['assistant', 'later 0', 'compaction_archived', None, 'null', None]],
                              [7, ['assistant', 'later 1', 'compaction_archived', None, 'null', None]],
                              [8, ['assistant', 'later 2', 'compaction_archived', None, 'null', None]],
                              [10, ['user', '[CONTEXT COM', 'active', None, 'null', None]]],
                             2,
                             8],
                  'single': [2, ['user', 'q2', 'compaction_archived', None, '{"origin": "desktop"}', None]],
                  'timeline': [[0, 'q1'], [2, 'q2']]},
 'migrated-again': {'transcript': [[0, ['user', 'q1', 'compaction_archived', None, '{"origin": "desktop"}', None]],
                                   [1, ['assistant', 'a1', 'compaction_archived', None, 'null', None]],
                                   [2, ['user', 'q2', 'active', 'note', 'null', None]],
                                   [4, ['user', '[CONTEXT COM', 'compaction_archived', None, 'null', None]],
                                   [6, ['assistant', 'later 0', 'compaction_archived', None, 'null', None]],
                                   [7, ['assistant', 'later 1', 'compaction_archived', None, 'null', None]],
                                   [8, ['assistant', 'later 2', 'compaction_archived', None, 'null', None]],
                                   [10, ['user', '[CONTEXT COM', 'active', None, 'null', None]]],
                    'page': [[7, ['assistant', 'later 1', 'compaction_archived', None, 'null', None]],
                             [8, ['assistant', 'later 2', 'compaction_archived', None, 'null', None]],
                             [10, ['user', '[CONTEXT COM', 'active', None, 'null', None]]],
                    'conversation': [[0, 'user', 'q1', None, '{"origin": "desktop"}'],
                                     [1, 'assistant', 'a1', None, 'null'],
                                     [11, 'user', 'q2', 'note', 'null'],
                                     [4, 'user', '[CONTEXT COM', None, 'null'],
                                     [6, 'assistant', 'later 0', None, 'null'],
                                     [7, 'assistant', 'later 1', None, 'null'],
                                     [8, 'assistant', 'later 2', None, 'null'],
                                     [10, 'user', '[CONTEXT COM', None, 'null']],
                    'resume': [[0, 'user', 'q1', None],
                               [1, 'assistant', 'a1', None],
                               [11, 'user', 'q2', 'note'],
                               [4, 'user', '[CONTEXT COM', None],
                               [6, 'assistant', 'later 0', None],
                               [7, 'assistant', 'later 1', None],
                               [8, 'assistant', 'later 2', None],
                               [10, 'user', '[CONTEXT COM', None]],
                    'generations': [[0, 'user', 'q1', None],
                                    [1, 'assistant', 'a1', None],
                                    [2, 'user', 'q2', 'note'],
                                    [4, 'user', '[CONTEXT COM', None],
                                    [6, 'assistant', 'later 0', None],
                                    [7, 'assistant', 'later 1', None],
                                    [8, 'assistant', 'later 2', None],
                                    [10, 'user', '[CONTEXT COM', None]],
                    'segment': [[0, 'user', 'q1', None],
                                [1, 'assistant', 'a1', None],
                                [2, 'user', 'q2', 'note'],
                                [4, 'user', '[CONTEXT COM', None],
                                [6, 'assistant', 'later 0', None],
                                [7, 'assistant', 'later 1', None],
                                [8, 'assistant', 'later 2', None],
                                [10, 'user', '[CONTEXT COM', None]],
                    'count': 8,
                    'prompt': None,
                    'single': [2, ['user', 'q2', 'compaction_archived', 'note', 'null', None]],
                    'timeline': [[0, 'q1']]}}
