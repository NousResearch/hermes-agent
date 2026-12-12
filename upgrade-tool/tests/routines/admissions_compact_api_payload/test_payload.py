import hashlib
import json
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.api_compaction_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.admissions_compact_api_payload import VARIANTS
from hermes_upgrade.routines.admissions_compact_api_payload import payload as compaction

DIGEST = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"


def _state(db, target: str, eligible: bool = True):
    return PassState(target, Mock(spec=HomeView), "state.db", Memory(eligible), Mock(spec=StepContext),
                     Machine.current(), invocation=compaction.scan(db))


def _create(db):
    db.execute("""CREATE TABLE session_admissions (
        admission_id TEXT, status TEXT, principal_id TEXT, request_id TEXT,
        payload_json TEXT, payload_digest TEXT
    )""")


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.since)
def test_updates_only_terminal_api_candidates_and_exact_json_bytes(db, variant):
    _create(db)
    media = f'{{"sha256":"{DIGEST}","path":"unread"}}'
    image = '{"type":"image_url","image_url":{"url":"DATA:IMAGE/PNG;BASE64,eA==","detail":"low"}}'
    remote = '{"type":"image_url","image_url":{"url":"https://invalid/"}}'
    invalid = '{"type":"image_url","image_url":{"url":"data:image/png;base64,?"}}'
    payload = (f'{{"é":1,"text":[{remote},{invalid},{image}],'
               f'"api_turn_v1":{{"history":[],"media":[{media}]}}}}')
    history = '{"api_turn_v1":{"history":[]}}'
    stalled = f'{{"text":[{image}],"api_turn_v1":{{"media":[{{"sha256":"not-the-digest"}}]}}}}'
    rows = [
        ("a", "terminal", "api", "request", payload, "digest"),
        ("b", "terminal", "api", "responses:keep", payload, "digest"),
        ("c", "queued", "api", "request", payload, "digest"),
        ("d", "terminal", "native", "request", payload, "digest"),
        ("e", "terminal", "api", "Responses:sql-case", history, "digest"),
        ("f", "terminal", "api", "Responses:python-case", payload, "digest"),
        ("g", "terminal", "api", "history-only", history, "digest"),
        ("h", "terminal", "api", "unmatched", stalled, "digest"),
        ("i", "started", "api", "request", payload, "digest"),
        ("j", "unknown", "api", "request", payload, "digest"),
    ]
    db.executemany("INSERT INTO session_admissions VALUES (?,?,?,?,?,?)", rows)
    assert callable(variant.pending) and variant.run is not None
    assert not variant.pending(db, _state(db, variant.since, False))
    state = _state(db, variant.since)
    assert variant.pending(db, state)
    with transaction(db):
        variant.run(db, state)
    retained = f'{{"image_url":{{"detail":"low","url":"hermes-retained:{DIGEST}"}},"type":"image_url"}}'
    prefix = '{"api_turn_v1":{"history":'
    suffix = f',"media":[{{"path":"unread","sha256":"{DIGEST}"}}]}},"text":['
    text = (remote.replace('{"type":"image_url",', '{').removesuffix('}') + ',"type":"image_url"},'
            + invalid.replace('{"type":"image_url",', '{').removesuffix('}') + ',"type":"image_url"},'
            + retained + '],"é":1}')
    expected = {"a": prefix + "null" + suffix + text, "b": prefix + "[]" + suffix + text,
                "f": prefix + "null" + suffix + text, "g": '{"api_turn_v1":{"history":null},"text":null}'}
    assert db.execute("SELECT * FROM session_admissions ORDER BY admission_id").fetchall() == [
        (*r[:4], expected.get(r[0], r[4]), r[5]) for r in rows
    ]
    assert not variant.pending(db, state)


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.since)
def test_surrogate_encoding_change_is_atomic(db, variant):
    _create(db)
    rows = [("a", '{"api_turn_v1":{"history":[]}}'),
            ("b", r'{"api_turn_v1":{"history":[]},"é":"\ud800"}')]
    db.executemany("INSERT INTO session_admissions VALUES (?, 'terminal', 'api', ?, ?, 'digest')",
                   ((sid, sid, payload) for sid, payload in rows))
    state = _state(db, variant.since)
    assert callable(variant.pending) and variant.run is not None
    assert variant.pending(db, state)
    if variant.since == "0.23.6":
        with transaction(db):
            variant.run(db, state)
        rows = [("a", '{"api_turn_v1":{"history":null},"text":null}'),
                ("b", r'{"api_turn_v1":{"history":null},"text":null,"\u00e9":"\ud800"}')]
        assert not state.held
    else:
        with pytest.raises(StopMember), transaction(db):
            variant.run(db, state)
        assert state.held
    assert db.execute(
        "SELECT admission_id,payload_json FROM session_admissions ORDER BY admission_id",
    ).fetchall() == rows


@pytest.mark.parametrize("payload", ['invalid', '{"api_turn_v1":{"history":[],"media":true},"text":[]}'])
def test_malformed_candidate_stops_without_certifying(db, payload):
    _create(db)
    db.execute(
        "INSERT INTO session_admissions VALUES ('a', 'terminal', 'api', 'req', ?, 'digest')", (payload,),
    )
    variant = VARIANTS[-1]
    assert callable(variant.pending) and variant.run is not None
    state = _state(db, variant.since)
    assert variant.pending(db, state)
    with pytest.raises(StopMember), transaction(db):
        variant.run(db, state)
    assert state.held
    assert db.execute("SELECT payload_json FROM session_admissions").fetchone() == (payload,)


@pytest.mark.parametrize("count", [2, 7])
def test_ambiguous_inline_images_never_reuse_one_reference(db, count):
    _create(db)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    payload = {"text": [image] * count, "api_turn_v1": {"history": [], "media": [{"sha256": DIGEST}]}}
    db.execute("INSERT INTO session_admissions VALUES ('a','terminal','api','request',?,'proof')",
               (json.dumps(payload),))
    variant = VARIANTS[-1]
    state = _state(db, variant.since)
    assert variant.run is not None and callable(variant.pending)
    assert variant.pending(db, state)
    with transaction(db):
        variant.run(db, state)
    payload["api_turn_v1"]["history"] = None
    assert json.loads(db.execute("SELECT payload_json FROM session_admissions").fetchone()[0]) == payload
    assert not variant.pending(db, state)
    state.ctx.owe.assert_called_once()
    assert state.ctx.owe.call_args.args[1].startswith("S21:")


@pytest.mark.parametrize(("case", "expected_changed", "damage"), [
    ("two-in-order", True, False),
    ("misordered", False, False),
    ("second-mismatch", False, True),
    ("mixed-retained", False, True),
    ("responses-partial", False, True),
])
def test_tagged_image_iterator_and_s21_without_history_work(db, case, expected_changed, damage):
    _create(db)
    other = hashlib.sha256(b"y").hexdigest()
    urls = ["data:image/png;base64,eA==", "data:image/png;base64,eQ=="]
    digests = [DIGEST, other]
    if case == "misordered":
        digests.reverse()
    elif case == "second-mismatch":
        digests[-1] = "unknown"
    elif case == "mixed-retained":
        urls[0] = f"hermes-retained:{DIGEST}"
        urls[1] = "data:image/png;base64,eA=="
    elif case == "responses-partial":
        digests.pop()
    text = [{"image_url": {"url": url}, "type": "image_url"} for url in urls]
    payload = {"text": text, "api_turn_v1": {"history": [], "media": [{"sha256": d} for d in digests]}}
    raw = json.dumps(payload)
    db.execute("INSERT INTO session_admissions VALUES ('a','terminal','api','responses:r',?,'proof')", (raw,))
    variant = VARIANTS[-1]
    state = _state(db, variant.since)
    assert variant.run is not None and callable(variant.pending)
    assert variant.pending(db, state)
    with transaction(db):
        variant.run(db, state)
    out = db.execute("SELECT payload_json FROM session_admissions").fetchone()[0]
    if expected_changed:
        assert [p["image_url"]["url"] for p in json.loads(out)["text"]] == [
            f"hermes-retained:{d}" for d in digests
        ]
        assert json.loads(out)["api_turn_v1"]["history"] == []
    else:
        assert out == raw
    assert state.ctx.owe.call_count == int(damage)
    assert not variant.pending(db, state)
