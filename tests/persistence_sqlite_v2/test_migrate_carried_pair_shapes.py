"""036 pp-migrate3, C2 narrowed: the migration carries a pair only where it is exact; withdrawn by the N2 ruling.

pp-migrate2's carry rule writes a legacy carried pair (an archived owner and a live copy slotted into it) as the
provider's own compaction does: the owner shown under a ``display`` edit carrying the copy's display cells. Its review
reproduced two shapes the rule made wrong where the base migration was right: F1, a copy whose identity
(``message_uid``, ``platform_message_id``) differs from the owner's showed the owner's identity; F2, a slot of three
generations moved the intermediate copy's content audience. By the supervisor's ruling of 2026-12-18 the rule applied
only to a slot of exactly two generations whose copy's identity equals the owner's. The supervisor's N2 ruling of
2026-12-23 withdrew that narrowing under Jonny's parity rule: main shows the live copy in its owner's slot whatever its
cells, so every such pair is carried and the ``display`` edit carries the copy's own identity and cells (036
port-n2). Each store here is written through legacy's public writes and migrated by the real stages.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

import persistence_assembly
import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView, Watermark
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2.migrate import _checks
from session_rules.turns import SUMMARY_PREFIX

from .test_migrate_carried_copy_slot import Api, _table, _without_carries, conftest

DISPLAY = TranscriptRead(view=TranscriptView.DISPLAY)

# (copy message_uid, copy platform_message_id, generations[, the copy's other cells]) per shape; the owner is
# ('orig', 'old').
EXACT = ("orig", "old", 2)
F1_REVIEW = ("copy", "new", 2)  # the review's probe: both identity cells differ
F1_REAL = ("orig", None, 2)  # the real store's form: the copy's platform id NULL, the owner's set
UID_ONLY = ("copy", "old", 2)  # message_uid differs alone (767 real slots the base already showed as the owner)
F2_REVIEW = ("copy", "new", 3)
F2_REAL = ("orig", None, 3)
F2_EXACT = ("orig", "old", 3)  # three generations, identity equal: still not the ruled shape
# Review R1 F1: identity equal, but cells no display edit carries differ (the owner shown would show its own).
CELLS = ("orig", "old", 2, {"reasoning_content": "new-reason", "finish_reason": "length", "api_content": "new-api"})


def _fill(h: Any, sid: str, uid: str, pid: str | None, generations: int, cells: dict | None = None) -> None:
    """The review's probe through legacy's public writes: a turn pair twice, then a compaction that carries the
    second question forward as a copy (``display_kind`` set, so its display cells differ and the base shows the copy);
    with ``generations`` 3 one more reply and a second compaction carrying it again (the first copy archived).
    ``cells`` are the copy's own values of other columns."""
    s = SessionId(sid)
    h.sessions.create(NewSession(s, "cli"))
    data = [NewMessage("user", "q1", timestamp=1000), NewMessage("assistant", "a1", timestamp=1001),
            NewMessage("user", "q2", timestamp=1002, message_uid=f"{sid}-orig", platform_message_id="old",
                       display_metadata={"origin": "desktop"}),
            NewMessage("assistant", "a2", timestamp=1003)]
    last = [o.id for o in h.messages.append_batch(s, data).outcomes][-1]

    def carry(summary: str, ts: float, watermark: Any) -> None:
        h.messages.compact(s, [NewMessage("user", f"{SUMMARY_PREFIX} {summary}", timestamp=ts),
                               NewMessage("user", "q2", **{"timestamp": 1002, "message_uid": f"{sid}-{uid}",
                                                              "platform_message_id": pid, "display_kind": "note",
                                                              "display_metadata": {"origin": "desktop"},
                                                              **(cells or {})})],
                           watermark=Watermark(last_active=watermark), carried_tail_count=1)

    carry("earlier", 1010, last)
    for _ in range(generations - 2):
        last = h.messages.append_batch(s, [NewMessage("assistant", "a3", timestamp=1011)]).outcomes[0].id
        carry("later", 1020, last)


def _home(base: Path, shapes: dict[str, tuple]) -> Path:
    home = base / "home"
    home.mkdir(parents=True)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        for sid, shape in shapes.items():
            _fill(h, sid, *shape)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home


def _slot(home: Path, sid: str) -> list[tuple]:
    """Legacy's rows of the carried question: (generation, active, compacted, the generation whose row is its
    display slot, uid, platform id)."""
    with closing(sqlite3.connect(home / "state.db")) as conn:
        rows = conn.execute("SELECT id, display_order, active, compacted, message_uid, platform_message_id"
                            " FROM messages WHERE session_id = ? AND content = 'q2' ORDER BY id", (sid,)).fetchall()
    generation = {row[0]: n for n, row in enumerate(rows)}
    return [(n, a, c, generation.get(d), u.removeprefix(f"{sid}-") if u else u, p)
            for n, (_i, d, a, c, u, p) in enumerate(rows)]


def _both(tmp_path: Path, monkeypatch: Any, shapes: dict[str, tuple]) -> tuple[Path, Any, Any]:
    """The same legacy file migrated with the head's rule and with the base's (no carried pair)."""
    home = _home(tmp_path / "a", shapes)
    other = tmp_path / "b" / "home"
    other.mkdir(parents=True)
    shutil.copyfile(home / "state.db", other / "state.db")
    backup, new = conftest.stage(home)
    with monkeypatch.context() as m:
        _without_carries(m)
        _b, old = conftest.stage(other)
    return backup, new, old


def _proof(backup: Path, layout: Any) -> None:
    report = _checks.run_checks(backup, layout.staged_dir)
    failed = [c for c in report["checks"] if not c["pass"]]
    assert report["all_pass"], json.dumps(failed, indent=1, default=str)
    assert {"M4", "M7"} <= {c["name"] for c in report["checks"]}


NARROWED = {"f1-review": F1_REVIEW, "f1-real": F1_REAL, "uid-only": UID_ONLY, "f2-review": F2_REVIEW,
            "f2-real": F2_REAL, "f2-exact": F2_EXACT, "cells": CELLS}


def test_the_legacy_stores_hold_the_shapes(tmp_path):
    """The probes build what they say: owner archived, the last copy live, every copy under the owner's uid slotted
    into the owner. A copy under another uid is an occurrence of its own: legacy's writer gives the first one its own
    slot and slots a later copy of that uid into it (main 89fb4849ebd; at the base,
    ``persistence/sqlite/conversation/_store/messages.py:703``, ``_new_occurrence_slot``)."""
    home = _home(tmp_path, {"exact": EXACT, **NARROWED})
    for sid, (uid, pid, generations, *_cells) in {"exact": EXACT, **NARROWED}.items():
        slot = _slot(home, sid)
        at = 0 if uid == "orig" else 1
        assert len(slot) == generations, sid
        assert slot[0][1:] == (0, 1, 0, "orig", "old"), sid
        assert slot[-1][1:] == (1, 0, at, uid, pid), sid
        assert all(r[1:4] == (0, 1, at) for r in slot[1:-1]), sid


def test_every_other_shape_is_carried(tmp_path, monkeypatch):
    """Each shape the 2026-12-18 narrowing left as the base laid it out is carried now (036 N2 ruling): one
    ``display`` edit per session where the base wrote none, and sqlite-v2's display of the carried question equals
    legacy's (``test_every_other_shape_shows_legacys_identity``). A copy under another uid is no pair: legacy's writer
    gives it a slot of its own (main 89fb4849ebd; ``f1-review``, ``uid-only``), and the review's F2 store holds an
    exact pair of that uid."""
    _backup, new, old = _both(tmp_path, monkeypatch, NARROWED)
    edits = "SELECT session_id, edit_op, COUNT(*) FROM messages WHERE edit_op = 'display' GROUP BY 1, 2"
    paired = {sid for sid in NARROWED if sid not in ("f1-review", "uid-only")}
    assert _table(new.staged("state.db"), edits) == {(sid, "display", 1) for sid in paired}
    assert _table(old.staged("state.db"), edits) == set()


@pytest.mark.parametrize("sid", sorted(NARROWED))
def test_every_other_shape_shows_legacys_identity(narrowed, sid):
    """The DISPLAY rows of the carried question show legacy's identity, the copy's other cells and display kind
    (F1's expected). Legacy shows one row, or two where the copy's uid differs from the owner's: a copy under another
    uid is its own occurrence, shown in its own slot (main 89fb4849ebd). The finish reason is an entry's column, which
    no display edit carries: sqlite-v2 shows the owner's (036 port-n2 REPORT, a named residual)."""
    backup, layout = narrowed
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        shown = [[(r.message_uid, r.platform_message_id, r.reasoning_content, r.api_content, r.timestamp,
                   r.display_kind)
                  for r in side.messages.read_transcript(SessionId(sid), DISPLAY) if r.content == "q2"]
                 for side in (api.legacy, api.v2)]
    assert len(shown[0]) == (1 if NARROWED[sid][0] == "orig" else 2)
    assert shown[1] == shown[0]


@pytest.fixture(scope="module")
def narrowed(tmp_path_factory):
    return conftest.stage(_home(tmp_path_factory.mktemp("narrowed"), NARROWED))


def test_the_migration_proof_passes_on_every_other_shape(narrowed):
    """M4 and M7 among them: F1's store failed M7 (mismatched 1) at pp-a3."""
    _proof(*narrowed)


def test_the_exact_pair_keeps_legacys_display_order_beside_an_f1_pair(tmp_path, monkeypatch):
    """d9k5's mix in one store: the exact pair shows where legacy shows it (the rule applies; the base showed the
    copy at its own place after the summary), the F1 pair beside it is carried too (036 N2 ruling) and shows as
    legacy does, and the proof passes."""
    shapes = {"exact": EXACT, "f1-real": F1_REAL}
    backup, new, old = _both(tmp_path, monkeypatch, shapes)
    with ExitStack() as stack:
        api = Api(backup, new.staged("state.db"), stack)
        base = Api(backup, old.staged("state.db"), stack)
        rows = {name: [(r.message_uid, r.platform_message_id, r.role, r.content, r.display_kind)
                       for r in side.messages.read_transcript(SessionId("exact"), DISPLAY)]
                for name, side in (("legacy", api.legacy), ("head", api.v2), ("base", base.v2))}
    order = {name: ["summary" if r[3].startswith(SUMMARY_PREFIX) else r[3] for r in shown]
             for name, shown in rows.items()}
    assert order["legacy"] == ["q1", "a1", "q2", "summary"]
    assert order["base"] == ["q1", "a1", "summary", "q2"]
    assert rows["head"] == rows["legacy"]
    with ExitStack() as stack:
        api = Api(backup, new.staged("state.db"), stack)
        f1 = [[(r.message_uid, r.platform_message_id, r.role, r.content, r.display_kind)
               for r in side.messages.read_transcript(SessionId("f1-real"), DISPLAY)] for side in (api.legacy, api.v2)]
    assert f1[1] == f1[0]
    with closing(sqlite3.connect(new.staged("state.db"))) as conn:
        assert conn.execute("SELECT session_id, COUNT(*) FROM messages WHERE edit_op = 'display'"
                            " GROUP BY session_id ORDER BY 1").fetchall() == [("exact", 1), ("f1-real", 1)]
    _proof(backup, new)
