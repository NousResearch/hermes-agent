"""Start a broadcast only when all distinct seats were durably admitted. Recovery never duplicates a seat."""
import pytest

from persistence.gateway.hosted_rooms import HostedTaskIdentity, InvalidTaskTransitionError
from tests.contracts.gateway.test_hosted_room_driver_contract import ROOM, _room, _lease


def test_takeover_starts_an_unsent_sibling_but_fences_other_assignments(backend, scope_a):
    store = backend.open(scope_a)
    _room(store)
    repo = store.hosted_room_driver
    members = ["one", "two"]
    def admit(member, *, source=1, group=members):
        identity = HostedTaskIdentity(ROOM, f"{member}-{source}", "thread", f"turn-{member}-{source}")
        payload = {"target_profile": "interactive", "target_member_id": member, "source_event_seq": source, "prompt": "Check"}
        if group:
            payload["parallel_members"] = group
            payload["input_context"] = {"watermark": 0, "event_seqs": [source]}
        repo.admit_task(identity, placement="profile", payload=payload, now=100.)
        return identity
    one = admit("one")
    old = _lease(store)
    def start(identity, lease, now):
        return repo.start_task(identity, lease, placement="profile", expected_cancel_generation=0, now=now)
    with pytest.raises(InvalidTaskTransitionError, match="not fully admitted"):
        start(one, old, 101.)
    two = admit("two")
    unrelated = admit("later", source=2, group=None)
    start(one, old, 102.)
    new = _lease(store, process="recovery", now=200.)
    repo.recover_room(new, placement="profile", now=201.)
    assert repo.get_task(one, placement="profile")["status"] == "indeterminate"
    assert start(two, new, 202.).execution_generation == 1
    assert repo.get_task(one, placement="profile")["execution_generation"] == 1
    with pytest.raises(InvalidTaskTransitionError):
        start(unrelated, new, 203.)
