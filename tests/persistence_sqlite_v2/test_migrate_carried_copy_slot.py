"""036 pp-migrate, C2: a user message a legacy compaction carried forward shows on sqlite-v2 where legacy shows it.

An older legacy build kept such a message as two rows: the original, archived by the compaction, and a live copy
whose ``display_order`` names the original's slot, so legacy's display read shows the copy in that slot. The
migration showed, per slot, the earliest row holding the shown row's display cells; where the copy's display cells
differ from the original's, that is the copy, shown at its own (later) place. It now writes such a pair the way the
provider's own compaction does: the original shown in its slot under a ``display`` edit carrying the live-carry marker
and the copy's differing display cells, the copy hidden. Each store here is a legacy file migrated by the real stages.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

import persistence_assembly
import pytest

from persistence import SessionId
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2.conversation._parts import UNSET
from persistence.sqlite_v2.migrate import _checks, _fwd_plan
from persistence.sqlite_v2.migrate._check_sides import Api

from .migrate import conftest

T0 = 1_760_000_000.0
DIFFER, EQUAL = "c2-differ", "c2-equal"


def _plant(conn: sqlite3.Connection, sid: str, differ: bool) -> None:
    """One compacted session: two turns archived, a summary, the two user questions carried forward as live copies
    slotted into their originals (``display_order``), then four live replies. With ``differ`` the first copy's
    display kind and the second copy's display metadata differ from their originals'."""
    meta = json.dumps({"origin": "desktop"})
    # (key, uid, role, content, ts, active, compacted, summary, slot key, display_kind, display_metadata)
    rows = [
        ("q1", "u-q1", "user", "first question", T0, 0, 1, 0, "q1", None, meta),
        ("a1", "u-a1", "assistant", "first answer", T0 + 1, 0, 1, 0, "a1", None, None),
        ("q2", "u-q2", "user", "second question", T0 + 2, 0, 1, 0, "q2", None, meta),
        ("a2", "u-a2", "assistant", "second answer", T0 + 3, 0, 1, 0, "a2", None, None),
        ("sm", "u-sm", "user", "summary of earlier turns", T0 + 4, 1, 0, 1, "sm", None, None),
        ("c1", "u-q1", "user", "first question", T0, 1, 0, 0, "q1", "note" if differ else None, meta),
        ("c2", "u-q2", "user", "second question", T0 + 2, 1, 0, 0, "q2", None, None if differ else meta),
        *((f"l{i}", f"u-l{i}", "assistant", f"later {i}", T0 + 10 + i, 1, 0, 0, f"l{i}", None, None)
          for i in range(4)),
    ]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, compacted, summary, _slot, kind, dmeta in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, display_kind, display_metadata)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (sid, role, content, ts, active, compacted, summary, uid, f"I-{sid}-{key}".encode(), kind, dmeta)).lastrowid
    for key, *_rest, slot, _kind, _meta in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[slot], ids[key]))


def _legacy_home(base: Path, sessions: dict[str, bool]) -> Path:
    home = base / "home"
    home.mkdir(parents=True)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        for sid in sessions:
            h.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        conn.execute("BEGIN")
        for sid, differ in sessions.items():
            _plant(conn, sid, differ)
        conn.execute("COMMIT")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    return home


@pytest.fixture(scope="module")
def carried(tmp_path_factory):
    return conftest.stage(_legacy_home(tmp_path_factory.mktemp("c2"), {DIFFER: True, EQUAL: False}))


def _shown(row: Any) -> tuple:
    return row.message_uid, row.role, row.content, row.display_kind, json.dumps(row.display_metadata, sort_keys=True)


def _pages(side: Any, sid: str, limit: int) -> list[list[tuple]]:
    """Every DISPLAY page from the newest end back (the desktop's transcript window and its next page back)."""
    pages, cursor = [], None
    while True:
        page = side.messages.read_transcript_page(SessionId(sid), TranscriptRead(
            view=TranscriptView.DISPLAY, limit=limit, latest=True, before_cursor=cursor))
        pages.append([_shown(r) for r in page.rows])
        if not page.has_more or page.next_cursor is None:
            return pages
        cursor = page.next_cursor


@pytest.mark.parametrize("sid", [DIFFER, EQUAL])
def test_a_carried_copy_shows_in_its_originals_slot(carried, sid):
    """Red at the base for DIFFER (both copies at their own place, after the summary); EQUAL was already in order."""
    backup, layout = carried
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        whole = [api.legacy, api.v2]
        legacy, v2 = ([_shown(r) for r in side.messages.read_transcript(
            SessionId(sid), TranscriptRead(view=TranscriptView.DISPLAY))] for side in whole)
        assert [row[0] for row in legacy] == ["u-q1", "u-a1", "u-q2", "u-a2", "u-sm", "u-l0", "u-l1", "u-l2", "u-l3"]
        assert v2 == legacy
        for limit in (3, 4, 50):
            assert _pages(api.v2, sid, limit) == _pages(api.legacy, sid, limit), limit
        model = [[(r.message_uid, r.role, r.content) for r in side.messages.read_transcript(
            SessionId(sid), TranscriptRead(view=TranscriptView.ACTIVE))] for side in whole]
        assert model[1] == model[0]
        every = [[(*_shown(r), r.absorbed_message_uids) for r in side.messages.read_transcript(
            SessionId(sid), TranscriptRead(view=TranscriptView.ALL))] for side in whole]
        assert every[1] == every[0]


def test_the_migration_proof_passes_on_carried_pairs(carried):
    """The migration proof (M4 included) passes on the carried pairs: the display edit applies on display reads only
    (pp-b3), so the owner's ALL-view cells are its own."""
    backup, layout = carried
    report = _checks.run_checks(backup, layout.staged_dir)
    assert report["all_pass"], json.dumps([c for c in report["checks"] if not c["pass"]], indent=1, default=str)


def _open(backend_type: Any, path: Path, stack: ExitStack) -> Any:
    scope = persistence_assembly.profile_scope(home=path.parent)
    backend = backend_type({scope.hermes_home_key: path})
    stack.callback(backend.close)
    return backend.open(scope)


@pytest.mark.parametrize("sid", [DIFFER, EQUAL])
def test_a_continuation_copies_a_carried_pair_as_legacy(carried, sid, tmp_path):
    """A continuation published with watermark 0 copies every active parent row: the carried copies show in the
    child's display read on legacy. Found by pp-migrate2's reader check; the fix is in conversation/_session_handoff.py
    (another group's fence), so both cases are pinned red here."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.sqlite import SQLiteBackend
    from persistence.sqlite_v2 import SQLiteV2Backend
    from persistence import MessageId

    backup, layout = carried
    legacy_db, v2_dir = tmp_path / "lg" / "state.db", tmp_path / "v2"
    legacy_db.parent.mkdir()
    legacy_db.write_bytes(backup.read_bytes())
    shutil.copytree(layout.staged_dir, v2_dir)
    shown = {}
    with ExitStack() as stack:
        for name, store in (("legacy", _open(SQLiteBackend, legacy_db, stack)),
                            ("v2", _open(SQLiteV2Backend, v2_dir / "state.db", stack))):
            child = SessionId(f"{sid}-child")
            store.lineage.publish_compression_child(
                SessionId(sid), CompressionChild(session_id=child, source="cli"),
                [NewMessage(role="user", content="handoff")], require_compression_lease=False,
                watermark=MessageId(0))
            shown[name] = [_shown(r) for r in store.messages.read_transcript(
                child, TranscriptRead(view=TranscriptView.DISPLAY)) if r.message_uid in ("u-q1", "u-q2")]
    assert [r[0] for r in shown["legacy"]] == ["u-q1", "u-q2"]
    assert shown["v2"] == shown["legacy"]


# ------------------------------------------------------------------ what the change touches, and only that

def _without_carries(monkeypatch) -> None:
    """The base's migration: no slot is read as a carried pair."""
    monkeypatch.setattr(_fwd_plan, "_carries", lambda *_a, **_k: [])


def _digests(layout: Any) -> dict[str, str]:
    return {name: hashlib.sha256(layout.staged(name).read_bytes()).hexdigest()
            for name in ("state.db", "projections.db", "payloads.db")}


def _table(path: Path, sql: str) -> set[tuple]:
    with closing(sqlite3.connect(path)) as conn:
        return {tuple(r) for r in conn.execute(sql)}


def test_a_store_without_carried_pairs_migrates_to_the_same_bytes(tmp_path, monkeypatch):
    """The shared fixture store (every shape the migration carries, no carried pair) migrates to byte-identical files
    with the carried-pair rule and without it."""
    home = conftest.legacy_home(tmp_path / "a")
    template = home / "state.db"
    _backup, with_rule = conftest.stage(home)
    other = tmp_path / "b" / "home"
    other.mkdir(parents=True)
    other.joinpath("state.db").write_bytes(template.read_bytes())
    with monkeypatch.context() as m:
        _without_carries(m)
        _backup, without = conftest.stage(other)
    assert _digests(with_rule) == _digests(without)


def test_a_store_with_carried_pairs_changes_only_those_pairs(tmp_path, monkeypatch):
    """The same legacy file migrated with and without the rule: the pairs' own rows change (owner shown, copy hidden),
    one display edit per pair is added after every other entry, and nothing else differs."""
    home = _legacy_home(tmp_path / "a", {DIFFER: True, EQUAL: False, "plain": False})
    with closing(sqlite3.connect(home / "state.db")) as conn:  # a third session with no pair: its copies are not live
        conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 'plain' AND _compressed_summary"
                     " = 0 AND id > (SELECT id FROM messages WHERE session_id = 'plain' AND _compressed_summary = 1)"
                     " AND content NOT LIKE 'later%'")
        conn.commit()
    other = tmp_path / "b" / "home"
    other.mkdir(parents=True)
    other.joinpath("state.db").write_bytes((home / "state.db").read_bytes())
    _b, new = conftest.stage(home)
    with monkeypatch.context() as m:
        _without_carries(m)
        _b, old = conftest.stage(other)
    msgs = "SELECT * FROM messages"
    parts = ("SELECT p.message_id, p.ordinal, p.kind, p.format, p.audience, p.call_id, p.call_seq, p.tool_name,"
             " p.effect, p.body, p.blob_sha256, m.session_id, m.legacy_uid, m.kind, m.edit_op"
             " FROM parts p JOIN messages m ON m.id = p.message_id")
    before, after = _table(old.staged("state.db"), msgs), _table(new.staged("state.db"), msgs)
    assert before <= after
    added = sorted(after - before)
    assert [(r[1], r[3]) for r in added] == [(DIFFER, "edit"), (DIFFER, "edit"), (EQUAL, "edit"), (EQUAL, "edit")]
    pb, pa = _table(old.staged("state.db"), parts), _table(new.staged("state.db"), parts)
    gone, new_parts = pb - pa, pa - pb
    # Where the cells differ the owner's content part turns shown and the copy's hidden (both share the uid); where
    # they are equal the base already showed the owner. Nothing else of an existing row changes.
    swapped = sorted((DIFFER, u, 4, a) for u in ("u-q1", "u-q2") for a in ("model", "all"))
    assert sorted((r[-4], r[-3], r[1], r[4]) for r in gone) == swapped
    moved = [r for r in new_parts if r[-2] != "edit"]
    assert sorted((r[-4], r[-3], r[1], r[4]) for r in moved) == swapped
    assert {r[0] for r in gone} == {r[0] for r in moved}
    by_session: dict[str, list[tuple]] = {}
    for r in new_parts:
        if r[-2] == "edit":
            by_session.setdefault(r[-4], []).append((r[1], r[2], r[3], r[4]))
    marker = (14, "annotation", "plain", "display")
    assert by_session[EQUAL] == [marker, marker]
    assert sorted(by_session[DIFFER]) == sorted([marker, marker, (7, "annotation", UNSET, "display"),
                                                 (8, "annotation", "hermes.display_kind", "display")])
    assert _digests(new)["payloads.db"] == _digests(old)["payloads.db"]
