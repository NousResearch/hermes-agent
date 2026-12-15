"""A host's frozen assignments are admitted together and started in their room's queue order."""
from persistence.gateway.hosted_rooms import DriverValidationError, InvalidTaskTransitionError
from session_rules.hosted_tasks import MAX_PARALLEL_MEMBERS


def validate_assignment_batch(tasks):
    if not 1 <= len(tasks) <= MAX_PARALLEL_MEMBERS:
        raise DriverValidationError("host assignment must contain a bounded batch of room tasks")
    first, payload = tasks[0]
    members = payload.get("parallel_members")
    if (not isinstance(members, list) or [p.get("target_member_id") for _, p in tasks] != members
            or any((identity.room_id, identity.thread_id) != (first.room_id, first.thread_id)
                   or any(p.get(field) != payload.get(field)
                          for field in ("host_assignment", "source_event_seq", "parallel_members"))
                   for identity, p in tasks)):
        raise DriverValidationError("host assignment tasks must match one room, source and complete roster")


def check_parallel_start(row, ordered):
    """Rows are the store's small (thread, source, ordered members, member, status) projections."""
    target = row[3]
    first = next((r for r in ordered if r[4] == "queued"), None)
    if first is None or first[:3] != row[:3]:
        raise InvalidTaskTransitionError("task is not next in the hosted room event order")
    for other in ordered:
        if other[4] in {"running", "indeterminate", "stopping"} and (
                other[:3] != row[:3] or other[3] == target or other[4] == "stopping"):
            raise InvalidTaskTransitionError("room recovery must resolve the prior task before starting new work")
