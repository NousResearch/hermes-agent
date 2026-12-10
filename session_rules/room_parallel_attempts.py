"""Start rules for one independent, frozen broadcast. Ordinary room turns retain their FIFO."""
from persistence.gateway.hosted_rooms import InvalidTaskTransitionError


def check_parallel_start(row, ordered, *, stopped):
    """Rows are the store's small (thread, source, ordered members, member, status) projections."""
    thread, source, members, target, _ = row
    if stopped:
        raise InvalidTaskTransitionError("parallel assignment was stopped")
    siblings = [r for r in ordered if r[:3] == (thread, source, members)]
    if len(siblings) != len(members) or {r[3] for r in siblings} != set(members):
        raise InvalidTaskTransitionError("parallel assignment is not fully admitted")
    first = next((r for r in ordered if r[4] == "queued"), None)
    if first is None or first[:3] != row[:3]:
        raise InvalidTaskTransitionError("task is not next in the hosted room event order")
    for other in ordered:
        if other[4] in {"running", "indeterminate", "stopping"} and (
                other[:3] != row[:3] or other[3] == target or other[4] == "stopping"):
            raise InvalidTaskTransitionError("room recovery must resolve the prior task before starting new work")
