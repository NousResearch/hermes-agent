"""A cohort commits together and a lease takeover can start an unsent sibling once."""
import pytest

from persistence.gateway.hosted_rooms import HostedTaskIdentity, InvalidTaskTransitionError, TaskConflictError
from tests.contracts.gateway.test_hosted_room_driver_contract import ROOM, _room, _lease


def _assignment():
    return [
        (HostedTaskIdentity(ROOM, member, "thread", f"turn-{member}"), {
            "target_profile": "interactive",
            "target_member_id": member,
            "source_event_seq": 1,
            "prompt": "Check",
            "parallel_members": ["one", "two"],
            "input_context": {"watermark": 0, "event_seqs": [1, 2]},
            "host_assignment": {"seq": 3, "phase": "member"},
        }) for member in ("one", "two")
    ]


def test_conflicting_second_seat_rolls_back_the_whole_assignment(backend, scope_a):
    store = backend.open(scope_a)
    _room(store)
    repo = store.hosted_room_driver
    tasks = _assignment()
    _, second_payload = tasks[1]
    second, _ = tasks[1]
    occupied = HostedTaskIdentity(ROOM, "occupied", second.thread_id, second.turn_id)
    repo.admit_task(occupied, placement="profile", now=100., payload={
        "source_event_seq": second_payload["source_event_seq"],
        "target_profile": second_payload["target_profile"], "prompt": "An existing task",
    })
    with pytest.raises(TaskConflictError):
        repo.admit_assignment(tasks, placement="profile", expected_latest_seq=0, now=100.)
    assert [t["identity"] for t in repo.list_tasks(placement="profile", room_id=ROOM)] == [occupied]


def test_takeover_starts_an_unsent_sibling_but_fences_other_assignments(backend, scope_a):
    store = backend.open(scope_a)
    _room(store)
    repo = store.hosted_room_driver
    tasks = _assignment()
    one, two = (identity for identity, _ in tasks)
    batch = repo.admit_assignment(tasks, placement="profile", expected_latest_seq=0, now=100.)
    assert tuple(t["identity"] for t in batch) == (one, two)
    assert all(t["idempotent"] for t in repo.admit_assignment(tasks, placement="profile", expected_latest_seq=0, now=100.))

    old = _lease(store)
    unrelated = HostedTaskIdentity(ROOM, "later", "thread", "turn-later")
    repo.admit_task(unrelated, placement="profile", now=100., payload={
        "target_profile": "interactive", "target_member_id": "later", "source_event_seq": 2, "prompt": "Check",
    })

    def start(identity, lease, now):
        return repo.start_task(identity, lease, placement="profile", expected_cancel_generation=0, now=now)

    start(one, old, 102.)
    new = _lease(store, process="recovery", now=200.)
    repo.recover_room(new, placement="profile", now=201.)
    assert repo.get_task(one, placement="profile")["status"] == "indeterminate"
    assert start(two, new, 202.).execution_generation == 1
    assert repo.get_task(one, placement="profile")["execution_generation"] == 1
    with pytest.raises(InvalidTaskTransitionError):
        start(unrelated, new, 203.)
