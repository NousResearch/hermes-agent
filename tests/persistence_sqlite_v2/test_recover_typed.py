"""Admin salvage recomputes the typed columns of ``turns`` and ``receipts`` from the bodies it copies (review F4, the
supervisor's ruling: recompute, not refuse): a source whose typed cells are out of step with its bodies yields an output
in step, and no row is refused for its typed cells."""

from __future__ import annotations

import json
from pathlib import Path

from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, TURN_TYPED, receipt_typed_text, turn_typed
from tests.persistence_sqlite_v2 import test_admin_v2 as admin_v2
from tests.persistence_sqlite_v2.test_admin_v2 import _admin, _raw, _seed

# The fixture of ``test_admin_v2``, bound here so this module's tests resolve it.
db = admin_v2.db

_TYPED_RECEIPT = ", ".join(RECEIPT_TYPED)


def test_salvage_recomputes_typed_cells_out_of_step_with_their_bodies(tmp_path: Path, db: Path):
    _seed(db, "s1", messages=2)
    _seed(db, "s2", messages=1, parent="s1")
    _raw(db, "INSERT INTO epochs (epoch, instance_id, started_at) VALUES (3, 'i', 0)")
    payload = json.dumps({"native_text_v1": {"source": {"platform": "webhook"}, "media": []}})
    _raw(db, f"INSERT INTO turns (id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
             f"payload_digest, owner_epoch, admitted_at, {', '.join(TURN_TYPED)}) VALUES ('t1', 's1', 1, 'p', 'r1', "
             f"'queue', 'queued', ?, 'd', 3, 0, 'telegram', 0, 'array', 'array', 'array', 'array')", (payload,))
    bodies = {"create:s1": '{"session_id": "s1", "lineage": ["s1", "s2"], "entry": {"session_id": "s2"}}',
              # the review's repro: a duplicated lineage with NULL cells; the output carries the decoded (last) one
              "create:s2": '{"session_id": "s2", "lineage": [], "lineage": ["s1", "s2"]}',
              "mutation:s1:1": '{"operation": "branch", "revision": 4, "branched_session_id": "s2"}'}
    for key, body in bodies.items():
        kind = key.split(":")[0]
        _raw(db, f"INSERT INTO receipts (key, kind, session_id, result_json, created_at, {_TYPED_RECEIPT}) VALUES "
                 f"(?, ?, 's1', ?, 0, 'x', NULL, NULL, 'stale', NULL, NULL, 99, NULL)", (key, kind, body))
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    report = _admin(db).recover_transcripts(db, out)
    assert report["complete"] is True and report["partial"] is False
    [(stored, *cells)] = _raw(out, f"SELECT payload_json, {', '.join(TURN_TYPED)} FROM turns")
    assert stored == payload and tuple(cells) == turn_typed(json.loads(payload)) == ("webhook", 1, None, None, None,
                                                                                      "array")
    rows = _raw(out, f"SELECT key, result_json, {_TYPED_RECEIPT} FROM receipts ORDER BY key")
    assert [row[0] for row in rows] == sorted(bodies)
    for key, body, *cells in rows:
        assert body == bodies[key] and tuple(cells) == receipt_typed_text(body), key
    assert json.loads(dict((r[0], r[3]) for r in rows)["create:s2"]) == ["s1", "s2"]
