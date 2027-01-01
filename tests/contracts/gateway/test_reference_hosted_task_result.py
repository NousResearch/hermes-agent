"""The reference backend refuses a stored task result that is not JSON text, like the SQLite driver."""

import pytest

from persistence.gateway.hosted_rooms import HostedTaskIdentity, TaskConflictError
from tests.contracts._reference import open_reference_backend
from tests.contracts._reference.gateway.hosted_room_tables import write_tables
from tests.contracts._scopes import profile_scope

ROOM = "room"


@pytest.mark.parametrize("result_json", ["{bad", b"\xff", 123])
def test_reference_task_reads_refuse_a_corrupt_stored_result(result_json):
    identity = HostedTaskIdentity(ROOM, "task-1", "thread-1", "turn-1")
    with open_reference_backend() as backend:
        store = backend.open(profile_scope("profile-a"))
        store.hosted_rooms.create_room(placement="profile", room_id=ROOM, name="Room",
                                       members=[{"member_id": "m1", "profile": "p1"}],
                                       authority_gateway_id="gw", now=100.0)
        store.hosted_room_driver.admit_task(
            identity, placement="profile",
            payload={"target_profile": "p1", "prompt": "hello", "source_event_seq": 1}, now=100.0)
        with write_tables(store, "profile") as tables:
            tables["hosted_room_driver_tasks"][ROOM][identity.task_id]["result_json"] = result_json

        driver = store.hosted_room_driver
        reads = [
            lambda: driver.get_task(identity, placement="profile"),
            lambda: driver.list_tasks(placement="profile", room_id=ROOM),
            lambda: driver.room_task_summary(placement="profile", room_id=ROOM, statuses=["queued"]),
            lambda: driver.get_task_for_turn(identity, placement="profile"),
        ]
        for read in reads:
            with pytest.raises(TaskConflictError, match="result"):
                read()
