"""The lightweight terminal-reply read used by hosted-room info/history polls."""
from __future__ import annotations

from tests.persistence_sqlite.authority._admission_support import EPOCH, admit, claim, register

RESULT = {"result": {"final_response": "done", "messages": [
    {"role": "user", "content": "r1"}, {"role": "assistant", "content": "done"}]}, "usage": {}}


def _claimed(db, epoch):
    db.create_session("s1", source="cli")
    first = admit(db, "s1", "r1")
    claimed = claim(db, "s1")
    register(db, "s1", claimed["generation"])
    return first["admission_id"], claimed


def test_settled_result_text_follows_settlement(seeded):
    _path, store, (admission_id, claimed) = seeded(_claimed)
    assert store.admissions.settled_result_text(admission_id=admission_id) is None
    store.admissions.settle(epoch=EPOCH, admission_id=admission_id,
                            generation=claimed["generation"], outcome="completed", result=RESULT)
    assert store.admissions.settled_result_text(admission_id=admission_id) == "done"


def test_settled_result_text_never_decodes_the_full_result(seeded, monkeypatch):
    import persistence.sqlite.authority._admission_owner as owner

    _path, store, (admission_id, claimed) = seeded(_claimed)
    store.admissions.settle(epoch=EPOCH, admission_id=admission_id,
                            generation=claimed["generation"], outcome="completed", result=RESULT)

    def forbidden(*args, **kwargs):
        raise AssertionError("settled_result_text must not decode the stored result")

    monkeypatch.setattr(owner, "load_result", forbidden)
    assert store.admissions.settled_result_text(admission_id=admission_id) == "done"
