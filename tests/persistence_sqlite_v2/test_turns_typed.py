"""The typed columns of ``turns`` (P2 A2): filled by the provider's Python from the payload it writes, equal to the
decoded payload after every write verb, and read by the rewritten statements with the rows the path reads returned.

The decoded-key reference is ``json_each`` keeping the last of duplicated members (the fill p1-full measured), run
here only as the test's oracle; no write statement carries a JSON function.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.authority import _admissions_reads, _admissions_writes  # declares the statements
from persistence.sqlite_v2.ddl.state import TURN_TYPED, turn_typed
from tests.persistence_sqlite_v2 import test_admissions_v2 as av2
from tests.persistence_sqlite_v2.test_admissions_v2 import admit, epoch, raw, session

adm = av2.adm
backend = av2.backend
home = av2.home
store = av2.store
_clean_registry = av2._clean_registry


# The decoded-key reading of each column, verbatim from p1-full FULL-ARMS.json (arm variant-full-rowid, ``fill``)
# with ``payload_json`` bound as ``?1``.
ORACLE = {
    "p_platform": (
        "(SELECT CASE WHEN j1.type = 'object' THEN (SELECT CASE WHEN j2.type = 'object' THEN (SELECT j3.value"
        " FROM json_each(j2.value) j3 WHERE j3.key = 'platform' ORDER BY j3.id DESC LIMIT 1) END FROM json_ea"
        "ch(j1.value) j2 WHERE j2.key = 'source' ORDER BY j2.id DESC LIMIT 1) END FROM json_each(?1) j1 WHERE"
        " j1.key = 'native_text_v1' ORDER BY j1.id DESC LIMIT 1)"
    ),
    "p_no_automation": (
        "COALESCE((SELECT CASE WHEN j1.type = 'object' THEN (SELECT j2.type = 'null' FROM json_each(j1.value)"
        " j2 WHERE j2.key = 'automation' ORDER BY j2.id DESC LIMIT 1) END FROM json_each(?1) j1 WHERE j1.key "
        "= 'native_text_v1' ORDER BY j1.id DESC LIMIT 1), 1)"
    ),
    "p_api_media_type": (
        "(SELECT CASE WHEN j1.type = 'object' THEN (SELECT j2.type FROM json_each(j1.value) j2 WHERE j2.key ="
        " 'media' ORDER BY j2.id DESC LIMIT 1) END FROM json_each(?1) j1 WHERE j1.key = 'api_turn_v1' ORDER B"
        "Y j1.id DESC LIMIT 1)"
    ),
    "p_api_history_type": (
        "(SELECT CASE WHEN j1.type = 'object' THEN (SELECT j2.type FROM json_each(j1.value) j2 WHERE j2.key ="
        " 'history' ORDER BY j2.id DESC LIMIT 1) END FROM json_each(?1) j1 WHERE j1.key = 'api_turn_v1' ORDER"
        " BY j1.id DESC LIMIT 1)"
    ),
    "p_att_media_type": (
        "(SELECT CASE WHEN j1.type = 'object' THEN (SELECT j2.type FROM json_each(j1.value) j2 WHERE j2.key ="
        " 'media' ORDER BY j2.id DESC LIMIT 1) END FROM json_each(?1) j1 WHERE j1.key = 'attachments_v1' ORDE"
        "R BY j1.id DESC LIMIT 1)"
    ),
    "p_native_media_type": (
        "(SELECT CASE WHEN j1.type = 'object' THEN (SELECT j2.type FROM json_each(j1.value) j2 WHERE j2.key ="
        " 'media' ORDER BY j2.id DESC LIMIT 1) END FROM json_each(?1) j1 WHERE j1.key = 'native_text_v1' ORDE"
        "R BY j1.id DESC LIMIT 1)"
    ),
}
# The path reads the rewritten statements replaced (the statement text at the P3 stack base), per column.
PATH_READ = {
    "p_platform": "json_extract(?1, '$.native_text_v1.source.platform') = 'webhook'",
    "p_no_automation": "json_extract(?1, '$.native_text_v1.automation') IS NULL",
    "p_api_media_type": "json_type(?1, '$.api_turn_v1.media') IS NOT NULL",
    "p_api_history_type": "json_type(?1, '$.api_turn_v1.history') = 'array'",
    "p_att_media_type": "json_type(?1, '$.attachments_v1.media') IS NOT NULL",
    "p_native_media_type": "json_type(?1, '$.native_text_v1.media') IS NOT NULL",
}
TYPED_READ = {
    "p_platform": "?1 = 'webhook'", "p_no_automation": "?1 = 1", "p_api_media_type": "?1 IS NOT NULL",
    "p_api_history_type": "?1 = 'array'", "p_att_media_type": "?1 IS NOT NULL", "p_native_media_type": "?1 IS NOT NULL",
}

BODIES = [
    "{}", "[]", "1", '"text"', "null",
    '{"text": "plain"}',
    '{"native_text_v1": {"source": {"platform": "webhook", "chat_id": "c1"}}}',
    '{"native_text_v1": {"source": {"platform": "webhook"}, "automation": null}}',
    '{"native_text_v1": {"source": {"platform": "webhook"}, "automation": {"job": 1}}}',
    '{"native_text_v1": {"source": {"platform": "webhook"}, "automation": false}}',
    '{"native_text_v1": {"source": {"platform": 7}}}',
    '{"native_text_v1": {"source": {"platform": ["webhook"]}}}',
    '{"native_text_v1": {"source": {"platform": {"name": "webhook"}}}}',
    '{"native_text_v1": {"source": {"platform": true}}}',
    '{"native_text_v1": {"source": {"platform": 2.5}}}',
    '{"native_text_v1": {"source": {"platform": null}}}',
    '{"native_text_v1": {"source": "webhook"}}',
    '{"native_text_v1": "webhook"}',
    '{"native_text_v1": [{"source": {"platform": "webhook"}}]}',
    '{"native_text_v1": {"media": []}}',
    '{"native_text_v1": {"media": null}}',
    '{"native_text_v1": {"media": [{"path": "/m/a.png"}]}}',
    '{"attachments_v1": {"media": [{"path": "/m/a.png"}]}}',
    '{"attachments_v1": {"media": "x"}}',
    '{"attachments_v1": []}',
    '{"api_turn_v1": {"media": [{"path": "/m/x.png"}], "history": [{"role": "user"}]}}',
    '{"api_turn_v1": {"media": 0, "history": {"role": "user"}}}',
    '{"api_turn_v1": {"history": "array"}}',
    '{"api_turn_v1": {"media": true, "history": 1.5}}',
    # duplicated members: the last wins in the decode, as in json_each
    '{"native_text_v1": {"source": {"platform": "webhook", "platform": "telegram"}}}',
    '{"native_text_v1": {"source": {"platform": "telegram", "platform": "webhook"}}}',
    '{"api_turn_v1": {"media": [1]}, "api_turn_v1": {"history": []}}',
    '{"native_text_v1": {"automation": 1, "automation": null}}',
]
UNDUPLICATED = [b for b in BODIES if b.count('"platform"') < 2 and b.count('"api_turn_v1"') < 2
                and b.count('"automation"') < 2]


@pytest.fixture()
def mem() -> Any:
    with closing(sqlite3.connect(":memory:")) as conn:
        yield conn


@pytest.mark.parametrize("body", BODIES)
def test_each_column_is_the_decoded_key_reading(mem: sqlite3.Connection, body: str):
    filled = dict(zip(TURN_TYPED, turn_typed(json.loads(body))))
    oracle = {c: mem.execute(f"SELECT {ORACLE[c]}", (body,)).fetchone()[0] for c in TURN_TYPED}
    assert filled == oracle


@pytest.mark.parametrize("body", UNDUPLICATED)
def test_each_typed_read_answers_as_the_path_read_it_replaces(mem: sqlite3.Connection, body: str):
    for column, value in zip(TURN_TYPED, turn_typed(json.loads(body))):
        old = mem.execute(f"SELECT {PATH_READ[column]}", (body,)).fetchone()[0]
        new = mem.execute(f"SELECT {TYPED_READ[column]}", (value,)).fetchone()[0]
        assert bool(old) == bool(new), column


def test_a_lone_surrogate_platform_is_bindable():
    platform = turn_typed({"native_text_v1": {"source": {"platform": "a\ud800b"}}})[0]
    assert platform == "a\ufffdb"
    platform.encode("utf-8")


# ── the provider's writes ─────────────────────────────────────────────────────


def _parity(store: Any) -> int:
    rows = raw(store, f"SELECT payload_json, {', '.join(TURN_TYPED)} FROM turns")
    for payload, *columns in rows:
        assert tuple(columns) == turn_typed(json.loads(payload)), payload
    return len(rows)


def test_admit_fills_the_columns(store, adm):
    ep = epoch(store)
    session(store, "s1")
    for n, body in enumerate(b for b in BODIES if b.startswith("{")):
        admit(adm, ep, f"r{n}", payload=json.loads(body))
    assert _parity(store) == len([b for b in BODIES if b.startswith("{")])


def test_api_compaction_refills_the_columns(store, adm):
    av2.test_api_payload_compaction_rewrites_candidates_only(store, adm)
    assert _parity(store) == 1


def test_the_fold_refills_the_columns(store, adm):
    av2.test_replacement_supersede_and_fold_cancel_inside_the_admission(store, adm)
    assert _parity(store) >= 1


def test_a_gate_that_mutates_the_payload_leaves_body_and_columns_in_step(store, adm):
    """The typed cells come from the snapshot the stored text is encoded from, before the gate runs: a permitted gate
    that changes the caller's mapping changes neither the stored body nor its columns (review F8)."""
    ep = epoch(store)
    session(store, "s1")
    payload = {"native_text_v1": {"source": {"platform": "webhook"}, "media": []}}

    def gate() -> None:
        payload["native_text_v1"]["source"]["platform"] = "telegram"
        payload["native_text_v1"]["automation"] = {"id": "a"}
        payload["api_turn_v1"] = {"media": []}

    admit(adm, ep, "r1", payload=payload, gate=gate)
    assert payload["native_text_v1"]["source"]["platform"] == "telegram"     # the gate ran
    [(stored, platform, no_automation, api_media)] = raw(
        store, "SELECT payload_json, p_platform, p_no_automation, p_api_media_type FROM turns")
    assert json.loads(stored)["native_text_v1"]["source"]["platform"] == "webhook"
    assert (platform, no_automation, api_media) == ("webhook", 1, None)
    assert _parity(store) == 1


def test_retarget_refills_the_columns(store, adm):
    ep = epoch(store)
    session(store, "s1")
    session(store, "s2")
    row = admit(adm, ep, "auto", payload={"local_automation_v1": {"target": "s1"},
                                          "native_text_v1": {"source": {"platform": "webhook"}, "media": []}})
    before = raw(store, f"SELECT {', '.join(TURN_TYPED)} FROM turns WHERE id = ?", (row.admission_id,))
    assert adm.retarget_local_automation(epoch=ep, session_id="s1", principal_id=av2.P, old_targets=["s1"],
                                         new_target="s2") == [row.admission_id]
    assert raw(store, "SELECT json_extract(payload_json, '$.local_automation_v1.target') FROM turns") == [("s2",)]
    assert raw(store, f"SELECT {', '.join(TURN_TYPED)} FROM turns WHERE id = ?", (row.admission_id,)) == before
    assert _parity(store) == 1


# ── the rewritten reads against the statements they replace ───────────────────

# The statement texts at the P3 stack base (24046ee85f5a), as the rewrites replaced them.
_BASE_API = """((json_type(payload_json, '$.api_turn_v1.media') IS NOT NULL AND payload_json LIKE +?1)
       OR (json_type(payload_json, '$.api_turn_v1.history') = 'array' AND request_id NOT LIKE 'responses:%'))"""
BASE = {
    "admissions.webhook.ingress": """SELECT payload_json FROM turns
WHERE json_extract(payload_json, '$.native_text_v1.source.chat_id') = ?1
  AND json_extract(payload_json, '$.native_text_v1.source.platform') = 'webhook'
  AND json_extract(payload_json, '$.native_text_v1.automation') IS NULL""",
    "admissions.webhook.unfinalized": """SELECT t.id FROM session_origins o CROSS JOIN sessions s ON s.id = o.session_id
  CROSS JOIN turns t ON t.session_id = o.session_id
WHERE o.source = 'webhook' AND s.ended_at IS NULL AND t.status = 'terminal' AND t.generation IS NOT NULL
  AND json_extract(t.payload_json, '$.native_text_v1.source.platform') = 'webhook'
  AND json_extract(t.payload_json, '$.native_text_v1.automation') IS NULL""",
    "admissions.api.candidates": "SELECT id FROM turns INDEXED BY sqlite_autoindex_turns_2 WHERE principal_id = 'api' "
                                 f"AND status = 'terminal' AND {_BASE_API}",
    "admissions.api.candidate": "SELECT payload_json, request_id FROM turns WHERE id = ?2 AND principal_id = 'api' "
                                f"AND status = 'terminal' AND {_BASE_API}",
    "admissions.media.held": """SELECT status, request_id, json_extract(payload_json,
        '$.attachments_v1.media', '$.native_text_v1.media', '$.api_turn_v1.media'),
    CASE WHEN status != 'terminal' AND request_id LIKE 'hosted:%'
         THEN CAST(json_extract(payload_json, '$.text') AS BLOB) END
FROM turns WHERE status != 'terminal' OR json_type(payload_json, '$.api_turn_v1.media') IS NOT NULL""",
    "admissions.media.settled": """SELECT json_extract(payload_json, '$.attachments_v1.media', '$.native_text_v1.media') FROM turns
WHERE status = 'terminal' AND (json_type(payload_json, '$.attachments_v1.media') IS NOT NULL
                               OR json_type(payload_json, '$.native_text_v1.media') IS NOT NULL)
ORDER BY id""",
}
BINDS = {
    "admissions.webhook.ingress": [("c1",), ("c2",), (None,)],
    "admissions.webhook.unfinalized": [()],
    "admissions.api.candidates": [("%data:image/%",), ("%",)],
    "admissions.api.candidate": [],   # every turn id, with each pattern (below)
    "admissions.media.held": [()],
    "admissions.media.settled": [()],
}


@pytest.fixture()
def seeded(tmp_path: Path) -> Any:
    """Turns over every body above, in each status, through the provider's fill; owners in and out of the API
    principal; a webhook origin on a live session."""
    StoreHolder(tmp_path / "state.db").close()
    with closing(sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)) as c:
        c.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        c.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES ('s1', 'uid:1', 'cli', 1)")
        c.execute("INSERT INTO session_origins(session_id, source, updated_at) VALUES ('s1', 'webhook', 1)")
        extra = ['{"native_text_v1": {"source": {"platform": "webhook", "chat_id": "c1"}, "media": [1]},'
                 ' "text": "x", "api_turn_v1": {"media": [{"data": "data:image/png;base64,AA"}]}}']
        n = 0
        for body in UNDUPLICATED + extra:   # a duplicated member is refused by the migration (R5 b)
            if not body.startswith("{"):
                continue
            for status, principal, request in (("terminal", "api", "chat:1"), ("terminal", "api", "responses:1"),
                                               ("queued", "uid:1", "hosted:1"), ("terminal", "uid:1", "r")):
                n += 1
                c.execute(
                    "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome,"
                    " payload_digest, generation, admitted_at, settled_at, payload_json,"
                    f" {', '.join(TURN_TYPED)}) VALUES (?, 's1', ?, ?, ?, 'queue', ?, ?, '', 1, ?, ?, ?,"
                    " ?, ?, ?, ?, ?, ?)",
                    (f"t{(n * 37) % 1009:04d}", n, principal, f"{request}:{n}", status,
                     "completed" if status == "terminal" else None, float(n),
                     float(n) if status == "terminal" else None, body, *turn_typed(json.loads(body))))
        yield c


@pytest.mark.parametrize("name", sorted(BASE))
def test_the_rewrite_returns_the_rows_of_the_statement_it_replaces(seeded: sqlite3.Connection, name: str):
    new = sql_registry.get(name).sql
    assert new != BASE[name]
    returned = 0
    binds_of = BINDS[name] or [(p, i) for (i,) in seeded.execute("SELECT id FROM turns") for p in ("%", "%data:image/%")]
    for binds in binds_of:
        old_rows = seeded.execute(BASE[name], binds).fetchall()
        new_rows = seeded.execute(new, binds).fetchall()
        if name in ("admissions.webhook.unfinalized", "admissions.media.held"):
            # same plan, same order in practice; the callers do not depend on it (a list of ids to finalize, a held
            # set), so the rows are compared as sets
            old_rows, new_rows = sorted(old_rows, key=repr), sorted(new_rows, key=repr)
        assert new_rows == old_rows
        returned += len(new_rows)
    assert returned > 0
