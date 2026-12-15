"""Schedule reports owed by completed hosted-room turns."""
from __future__ import annotations

from gateway import hosted_room_discussion as discussion
from gateway.hosted_room_handoffs import followup_plan
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import AuthorityConflictError, EventCursorConflictError, StaleTaskError
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError


def _observe_ready(service, binding, task, ref):
    # The exact run is already admitted on the member. Polling never recovers admission or changes routing.
    try:
        transport = service._resolve_member_transport(binding, task, observe_only=True)
        return transport.room_followup_status(**ref)
    except AuthorityRefusal as exc:
        return False if exc.reason in {"permission_denied", "not_found", "stale_epoch", "stale_generation"} else None
    except PeerRunsHTTPError as exc:
        return False if exc.needs_reauthorization or exc.error_code in {"permission_denied", "run_not_found"} else None
    except (ConnectionError, TimeoutError, RuntimeError):
        return None


def _waiting_cohort(task, source, current):
    assignment = task["payload"].get("host_assignment") or {}
    return assignment.get("phase") == "member" and source["seq"] == current["seq"]


def prepare_followups(service, binding):
    repo = service.store.hosted_room_driver
    obligations = repo.pending_followups(placement=service.placement, room_id=binding.room_id)
    if not obligations:
        return
    room = service._room(binding.room_id)
    if (room["authority_gateway_id"], room["authority_epoch"]) != (binding.gateway_id, binding.authority_epoch):
        return
    for obligation in obligations:
        task = obligation["task"]

        def dismiss():
            repo.dismiss_followup(task["identity"], placement=service.placement, execution_generation=task["execution_generation"])

        if obligation["stopped"]:
            dismiss()
            continue
        source, current = obligation["source"], obligation["discussion"]
        status = obligation["discussion_status"]
        # A cohort cannot settle until its members report. A newer discussion owns the foreground
        # slot and must settle normally before an earlier thread's background reply is scheduled.
        if status != "settled" and not (status is None and _waiting_cohort(task, source, current)):
            continue
        plan = followup_plan(room, source, task, local_profiles=service.room_profiles(room))
        if plan is None:
            dismiss()
            continue
        grants = 1 + obligation["continues"]
        reached = ("max_rounds" if obligation["chain_depth"] >= service.discussion_limits.max_rounds * grants
                   else "max_messages" if obligation["messages"] >= service.discussion_limits.max_messages * grants
                   else None)
        cursor = obligation["cursor"]
        if reached:
            try:
                service._append_room_status(room, discussion.DiscussionDecision(
                    "bounded", reached, current["event_id"], current["seq"], plan.identity.thread_id,
                    continues=obligation["continues"]), expected_latest_seq=cursor)
            except (EventCursorConflictError, AuthorityConflictError):
                return  # Stop or Send changed which discussion may use the room.
            continue
        if not task["result"]["room_followup"]["ready"]:
            ready = _observe_ready(service, binding, task, plan.payload["room_followup"])
            if ready is False:
                dismiss()
            if ready is not True:
                continue
        # Peer I/O runs outside the policy lock. The write fences the read's cursor and authority.
        try:
            repo.admit_task(plan.identity, placement=service.placement, payload=plan.payload, now=service.runtime.clock(),
                            expected_latest_seq=cursor)
        except (StaleTaskError, AuthorityConflictError):
            pass  # A racing poll, Stop or Send won. The next cycle reads its committed state.
        return
