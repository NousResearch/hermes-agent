"""A damaged admission must not leave a partially updated queue."""

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.persistence_sqlite.authority._admission_support import EPOCH, admit, claim
from tests.persistence_sqlite.authority._support import dump


@pytest.mark.parametrize("verb", ["return_claim", "settle", "resolve_unknown", "retarget", "rehome"])
@pytest.mark.parametrize("malformed", [True, False], ids=["invalid-json", "wrong-shape"])
def test_corrupt_admission_refuses_the_write_without_advancing_the_queue(seeded, verb, malformed):
    def seed(db, epoch):
        db.create_session("s", source="cli")
        db.create_session("new", source="cli")
        if verb == "rehome":
            # The first move must roll back when the second row cannot be decoded.
            admit(db, "s", "first")
        row = admit(db, "s", "r")
        return row if verb in ("retarget", "rehome") else claim(db, "s")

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
        store.holder()._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET payload_json=? WHERE admission_id=?",
            ("{bad" if malformed else "[]", admission_id)))

    admissions = store.admissions
    calls = {
        "return_claim": lambda: admissions.return_claim(**fence, queued_owner_epoch=EPOCH),
        "settle": lambda: admissions.settle(**fence, outcome="completed", result={}),
        "resolve_unknown": lambda: admissions.resolve_unknown(**fence),
        "rehome": lambda: admissions.rehome_queued(epoch=EPOCH, old_session_id="s", new_session_id="new",
                                                 principal_prefix="p"),
        "retarget": lambda: admissions.retarget_local_automation(epoch=EPOCH, session_id="s", principal_id="p",
                                                               old_targets=["s"], new_target="new"),
    }
    before = dump(path)
    with pytest.raises(AuthorityRefusal) as refused:
        calls[verb]()
    assert refused.value.reason == "storage_unavailable"
    assert dump(path) == before
