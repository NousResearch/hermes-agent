"""Unreadable admission rows block their own transitions, not unrelated maintenance work."""

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.persistence_sqlite.authority._admission_support import EPOCH, admit, claim, settle
from tests.persistence_sqlite.authority._support import dump


def _corrupt_payload(store, admission_id, value="{bad"):
    store.holder()._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET payload_json=? WHERE admission_id=?", (value, admission_id)))


@pytest.mark.parametrize("verb", ["return_claim", "settle", "resolve_unknown", "retarget"])
@pytest.mark.parametrize("malformed", [True, False], ids=["invalid-json", "wrong-shape"])
def test_corrupt_admission_refuses_the_write_without_advancing_the_queue(seeded, verb, malformed):
    def seed(db, epoch):
        db.create_session("s", source="cli")
        db.create_session("new", source="cli")
        row = admit(db, "s", "r")
        return row if verb == "retarget" else claim(db, "s")

    path, store, row = seeded(seed)
    admission_id = row["admission_id"]
    fence = dict(epoch=EPOCH, admission_id=admission_id, generation=row["generation"])
    if verb == "resolve_unknown":
        store.admissions.mark_unknown(**fence)
    if verb == "return_claim":
        store.holder()._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET lineage_json=? WHERE admission_id=?",
            ("{bad" if malformed else "{}", admission_id)))
    else:
        _corrupt_payload(store, admission_id, "{bad" if malformed else "[]")

    before = dump(path)
    with pytest.raises(AuthorityRefusal) as refused:
        if verb == "return_claim":
            store.admissions.return_claim(**fence, queued_owner_epoch=EPOCH)
        elif verb == "settle":
            store.admissions.settle(**fence, outcome="completed", result={})
        elif verb == "resolve_unknown":
            store.admissions.resolve_unknown(**fence)
        else:
            store.admissions.retarget_local_automation(epoch=EPOCH, session_id="s", principal_id="p",
                                                        old_targets=["s"], new_target="new")
    assert refused.value.reason == "storage_unavailable"
    assert dump(path) == before


def test_webhook_scans_keep_the_readable_ingress(seeded):
    ingress = {"native_text_v1": {"source": {"platform": "webhook", "chat_id": "hook"}}}

    def seed(db, epoch):
        db.create_session("s", source="webhook")
        rows = [admit(db, "s", rid, payload=ingress) for rid in ("bad", "good")]
        for _ in rows:
            settle(db, claim(db, "s"))
        return [row["admission_id"] for row in rows]

    _, store, (bad, good) = seeded(seed)
    _corrupt_payload(store, bad)
    assert store.admissions.webhook_ingress_payloads(chat_id="hook") == [ingress]
    assert store.admissions.unfinalized_webhook_admissions() == [good]


def test_api_compaction_skips_a_corrupt_neighbor_even_on_the_write_recheck(seeded):
    history = {"text": "t", "api_turn_v1": {"history": [{"role": "user", "content": "old"}]}}

    def seed(db, epoch):
        db.create_session("s", source="api")
        rows = [admit(db, "s", rid, payload=history, principal_id="api") for rid in ("bad", "good")]
        for _ in rows:
            settle(db, claim(db, "s"))
        return [row["admission_id"] for row in rows]

    _, store, (bad, good) = seeded(seed)
    _corrupt_payload(store, bad)
    assert store.admissions.api_compaction_candidates() == [good]
    assert store.admissions.compact_api_payloads(admission_ids=[good, bad]) == 1
    assert store.admissions.get(admission_id=good).payload["api_turn_v1"]["history"] is None
