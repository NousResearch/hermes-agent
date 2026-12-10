"""Schedule a completed cohort after its original seat yielded to the room."""
from __future__ import annotations

from gateway import hosted_room_discussion as discussion
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import AuthorityConflictError, StaleTaskError
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError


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
        # A bounded discussion awaits the user's Continue. An ordinary settlement frees this
        # member even when the thread has already been removed from the active checkpoint.
        from tui_gateway.hosted_room_parallel_results import parallel_depth
        depth = parallel_depth(service,task)
        if obligation["discussion_status"] != "settled" and not (depth and obligation["discussion_status"] is None):
            continue
        source = obligation["source"]
        plan = discussion.followup_plan(room, source, task, local_profiles=service.room_profiles(room))
        if plan is None:
            dismiss()
            continue
        reached = ("max_rounds" if depth >= service.discussion_limits.max_rounds * (1 + obligation["continues"])
                   else "max_messages" if obligation["messages"] >= service.discussion_limits.max_messages * (1 + obligation["continues"])
                   else None)
        if reached:
            service._append_room_status(room, discussion.DiscussionDecision(
                "bounded", reached, plan.discussion_event_id, source["seq"],
                plan.identity.thread_id, continues=obligation["continues"]), expected_latest_seq=obligation["cursor"])
            continue
        ref = plan.payload["room_followup"]
        if not task["result"]["room_followup"]["ready"]:
            # Peer I/O runs outside the policy lock. Admission checks the log cursor in its
            # write transaction, so a Stop, roster edit or newer Send during the poll wins.
            try:
                transport = service._resolve_member_transport(binding, task)
                ready = transport.room_followup_status(**ref)
            except AuthorityRefusal as exc:
                if exc.reason in {"permission_denied", "not_found", "stale_epoch", "stale_generation"}:
                    dismiss()
                continue
            except PeerRunsHTTPError as exc:
                if exc.needs_reauthorization or exc.error_code in {"permission_denied", "run_not_found"}:
                    dismiss()
                continue
            except (ConnectionError, TimeoutError, RuntimeError):
                continue
            if ready is not True:
                if ready is False:
                    dismiss()
                continue
        try:
            repo.admit_task(plan.identity, placement=service.placement, payload=plan.payload, now=service.runtime.clock(),
                            expected_latest_seq=obligation["cursor"])
        except (StaleTaskError, AuthorityConflictError):
            pass  # A racing poll, Stop or Send won. The next cycle reads its committed state.
        return
