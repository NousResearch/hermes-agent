"""A chunked sweep decodes only the local-policy receipts naming the ids it is deleting, looks none up when it
has no ids, and still sees a receipt written after its candidate scan."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from persistence.sqlite.conversation._store import retirement
from persistence.sqlite.housekeeping import maintenance as maint_mod

_PREFIX = "gateway.local_policy.v1:"


def _ended(sid: str, at: float) -> dict:
    return {"id": sid, "source": "cron", "started_at": at, "ended_at": at + 1, "end_reason": "completed",
            "model": "m", "messages": []}


def _put_receipt(conn, owner: str, target: str, lineage: list[str] | None) -> None:
    receipt = {"session_id": owner, "request_id": f"cron:{owner}", "entry": {"session_id": target}}
    if lineage is not None:
        receipt["lineage"] = lineage
    conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)", (_PREFIX + owner, json.dumps(receipt)))


def test_chunked_prune_parses_each_receipt_a_bounded_number_of_times(backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    ids = [f"old-{i:02d}" for i in range(40)]
    assert store.maintenance.import_sessions([_ended(sid, time.time() - 120 * 86400) for sid in ids]).imported == 40
    store.holder()._execute_write(lambda conn: [_put_receipt(conn, sid, sid, [sid]) for sid in ids])
    monkeypatch.setattr(maint_mod, "_PRUNE_TX_BATCH", 5)

    parsed = []

    def loads(raw):
        value = json.loads(raw)
        if isinstance(value, dict) and "entry" in value:
            parsed.append(value["session_id"])
        return value

    monkeypatch.setattr(retirement, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
    assert store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path)).count == 40
    # Once by the candidate scan, once inside its own batch's write; not once per batch.
    assert sorted(parsed) == sorted(ids * 2)


@pytest.mark.parametrize("owner,target,lineage", [
    ("old", "live", ["old", "live"]),            # the swept id created the conversation
    ("live", "old", ["live", "old"]),            # it is the routed target
    ("live", "tip", ["live", "old", "tip"]),     # it is an earlier segment only the lineage names
    ("live", "old", None),                       # a receipt with no lineage routed to it
    ("old", "live", None),                       # a receipt with no lineage that the swept id keys
])
def test_receipt_written_after_the_scan_keeps_its_whole_conversation(backend, scope_a, tmp_path, monkeypatch,
                                                                     owner, target, lineage):
    store = backend.open(scope_a)
    rows = [_ended("old", time.time() - 120 * 86400), _ended("bystander", time.time() - 120 * 86400),
            _ended("live", time.time()), _ended("tip", time.time())]
    assert store.maintenance.import_sessions(rows).imported == 4

    holder = store.holder()
    real_write = holder._execute_write
    pending = [True]

    def receipt_lands_first(fn, *args, **kwargs):
        if pending:
            pending.pop()
            real_write(lambda conn: _put_receipt(conn, owner, target, lineage))
        return real_write(fn, *args, **kwargs)

    monkeypatch.setattr(holder, "_execute_write", receipt_lands_first)
    result = store.maintenance.prune_sessions(older_than_days=30, media_root=str(tmp_path))
    assert list(result.deleted_ids) == ["bystander"]
    assert store.sessions.get("old") is not None


@pytest.mark.parametrize("sweep", [
    lambda maintenance, root: maintenance.prune_sessions(older_than_days=30, media_root=root).deleted_ids,
    lambda maintenance, root: maintenance.prune_empty_ghost_sessions(media_root=root),
    lambda maintenance, root: maintenance.prune_stale_open_empty_sessions(media_root=root),
], ids=["prune", "ghost", "stale_open"])
def test_sweep_with_no_candidates_skips_the_receipt_lookup(backend, scope_a, tmp_path, monkeypatch, sweep):
    store = backend.open(scope_a)
    assert store.maintenance.import_sessions([_ended("live", time.time())]).imported == 1
    monkeypatch.setattr(retirement, "_RECEIPTS_NAMING_SQL", "the lookup must not run")
    assert list(sweep(store.maintenance, str(tmp_path))) == []
