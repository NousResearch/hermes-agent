"""036 pp-a3, C2's last reader: a continuation's copy of a carried pair.

A message a compaction carries forward is stored as its original (archived) and a live copy whose content part is
``model``-only, the original shown under a ``display`` edit holding the live-carry marker that names the copy (the
provider's own compaction, and pp-migrate2's migrated pairs). ``copy_tail`` copies a parent's tail rows into a
continuation; the original is never a tail row, so the child's copy must show on its own, as legacy's clone shows the
live row. ``test_migrate_carried_copy_slot.py::test_a_continuation_copies_a_carried_pair_as_legacy`` covers the migrated pairs;
these cover the native carry, a copy holding ``api_content``, and every other copied row staying as it was.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from persistence import MessageId, SessionId
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView, Watermark
from persistence.conversation.sessions import NewSession
from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY, SUMMARY_PREFIX

from .test_carried_original_display import legacy, v2  # noqa: F401  (fixtures)

META = {"origin": "desktop"}
VIEWS = (TranscriptView.DISPLAY, TranscriptView.ACTIVE, TranscriptView.ALL)


def _parent(store: Any, sid: str, *, api_content: Any = None) -> None:
    """Two turns, a compaction carrying ``q2`` forward (the copy, with ``api_content`` when given), then a reply, a
    model-only row and a tool call with its result: rows a continuation copies that no carry hid."""
    store.sessions.create(NewSession(SessionId(sid), "cli"))
    ids = [o.id for o in store.messages.append_batch(SessionId(sid), [
        NewMessage("user", "q1", timestamp=1000.0, display_metadata=META),
        NewMessage("assistant", "a1", timestamp=1001.0),
        NewMessage("user", "q2", timestamp=1002.0, display_metadata=META),
        NewMessage("assistant", "a2", timestamp=1003.0)]).outcomes]
    store.messages.compact(SessionId(sid), [
        NewMessage("user", f"{SUMMARY_PREFIX}\nearlier", timestamp=1010.0),
        NewMessage("user", "q2", timestamp=1002.0, display_metadata=META, api_content=api_content)],
        watermark=Watermark(last_active=ids[-1]), carried_tail_count=1)
    call = {"id": "call-1", "type": "function", "function": {"name": "probe", "arguments": "{}"}}
    store.messages.append_batch(SessionId(sid), [
        NewMessage("assistant", "later", timestamp=1020.0),
        NewMessage("user", "model only", timestamp=1021.0, display_metadata={MODEL_ONLY_DISPLAY_METADATA_KEY: True}),
        NewMessage("assistant", None, timestamp=1022.0, tool_calls=[call]),
        NewMessage("tool", "probe result", timestamp=1023.0, tool_call_id="call-1", tool_name="probe")])


def _continue(store: Any, sid: str) -> SessionId:
    child = SessionId(f"{sid}-child")
    store.lineage.publish_compression_child(
        SessionId(sid), CompressionChild(session_id=child, source="cli"), [NewMessage(role="user", content="handoff")],
        require_compression_lease=False, watermark=MessageId(0))
    return child


def _q2(store: Any, child: SessionId, view: TranscriptView) -> list[tuple]:
    return [(r.message_uid is not None, r.role, r.content, r.display_kind, r.display_metadata)
            for r in store.messages.read_transcript(child, TranscriptRead(view=view)) if r.content == "q2"]


def _both(v2: Any, legacy: Any, sid: str, **kw: Any) -> dict[TranscriptView, Any]:
    out = {}
    children = []
    for store in (legacy, v2):
        _parent(store, sid, **kw)
        children.append(_continue(store, sid))
    for view in VIEWS:
        out[view] = tuple(_q2(store, child, view) for store, child in zip((legacy, v2), children))
    return out


def test_a_continuation_shows_a_natively_carried_copy_as_legacy(v2: Any, legacy: Any) -> None:
    """Red at 58223a09ac4: the copy lands in the child ``model``-only, so the child's display read drops it."""
    reads = _both(v2, legacy, "native")
    assert len(reads[TranscriptView.DISPLAY][0]) == 1
    for view, (on_legacy, on_v2) in reads.items():
        assert on_v2 == on_legacy, view


def test_a_carried_copy_holding_api_content_is_copied_as_legacy(v2: Any, legacy: Any) -> None:
    """A copy whose ``api_content`` differs: its content part turns ``display`` (the model reads the api_content
    part), as on a fresh row; every view of the child equals legacy's."""
    reads = _both(v2, legacy, "api", api_content="q2 for the model")
    assert [r[2] for r in reads[TranscriptView.DISPLAY][0]] == ["q2"]
    for view, (on_legacy, on_v2) in reads.items():
        assert on_v2 == on_legacy, view


_PARTS = ("SELECT m.legacy_uid, m.role, p.ordinal, p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect,"
          " p.body FROM messages m JOIN parts p ON p.message_id = m.id WHERE m.session_id = ? AND m.kind = 'message'"
          " AND m.id IN ({ids}) ORDER BY m.id, p.ordinal")


def test_every_other_copied_row_keeps_its_parts(v2: Any, tmp_path: Path) -> None:
    """Each child row copied from the tail holds its parent row's parts byte for byte, but for the carried copy's
    content part, whose audience turns from ``model`` to ``all``: the reply, the model-only row, the tool call and its
    result are copied as before."""
    _parent(v2, "same")
    child = _continue(v2, "same")
    with closing(sqlite3.connect(f"{(tmp_path / 'v2' / 'state.db').as_uri()}?mode=ro", uri=True)) as conn:
        kids = [r[0] for r in conn.execute("SELECT id FROM messages WHERE session_id = ? AND kind = 'message'"
                                           " ORDER BY seq", (str(child),))][1:]          # after the handoff row
        uids = [r[0] for r in conn.execute(
            "SELECT legacy_uid FROM messages WHERE id IN (%s) ORDER BY seq" % ",".join(map(str, kids)))]
        live = [conn.execute("SELECT MAX(id) FROM messages WHERE session_id = 'same' AND kind = 'message'"
                             " AND legacy_uid = ?", (uid,)).fetchone()[0] for uid in uids]
        copy_uid = conn.execute("SELECT legacy_uid FROM messages m JOIN parts p ON p.message_id = m.id"
                                " WHERE m.session_id = 'same' AND p.ordinal = 4 AND p.audience = 'model'"
                                " AND p.body = 'q2'").fetchone()[0]
        parent = conn.execute(_PARTS.format(ids=",".join(map(str, live))), ("same",)).fetchall()
        copied = conn.execute(_PARTS.format(ids=",".join(map(str, kids))), (str(child),)).fetchall()
    assert len(kids) == 5 and len(parent) == len(copied)
    expected = [(*r[:5], "all", *r[6:]) if (r[0], r[2], r[5]) == (copy_uid, 4, "model") else r for r in parent]
    assert copied == expected
    assert copied != parent
