"""Independent assignments share the human's input boundary; replies never select further speakers."""
from __future__ import annotations

from gateway import hosted_room_discussion as policy
from gateway.hosted_room_context import scheduled_post_kind


def independent_request(source):
    command, *body = str(source.payload.get("text", "")).lstrip().split(maxsplit=1) or [""]
    return (source.kind == "message.user" and source.actor.get("kind") == "user"
            and scheduled_post_kind(source.actor) is None and command == "/parallel" and bool(body))


def _context(messages, member, source):
    # Keep the newest contiguous prefix ending at the host command, including only attachments
    # addressed to this member. Large old attachments must never push the assignment out.
    frozen = [e for e in messages if e.seq <= source.seq][-policy.MAX_DISCUSSION_DELTA_LINES:]
    for index, first in enumerate(frozen):
        delta, attachments = policy._bounded_task_delta(frozen[index:], watermark=first.seq - 1, member=member)
        if delta and delta[-1].seq == source.seq:
            return delta, attachments
    raise policy.DiscussionValidationError("independent assignment missing its source message")


def plan_assignments(room, source, events, messages, context, budget, decide):
    recipients = policy._first_round_responders(source, room)
    ids = tuple(member.member_id for member in recipients)
    finished = {e.payload.get("member_id") for e in events
                if e.kind in {"turn.settled", "turn.failed", "turn.cancelled"} and e.payload.get("discussion_event_id") == source.event_id}
    if set(ids) <= finished:
        return decide("settled", "assignments_complete")
    if len(ids) > budget:
        return decide("bounded", "max_messages")
    plans = []
    for index, member in enumerate(recipients):
        if member.member_id in finished:
            continue
        delta, attachments = _context(messages, member, source)
        watermark = delta[0].seq - 1
        prompt = policy._build_prompt(room=room, member=member, messages=delta, watermark=watermark,
                                      seen_through_seq=source.seq, context=context, reply_required=True, independent=True)
        plans.append(policy._make_task_plan(room=room, discussion_event=source, member=member, member_index=index,
                                            round_index=0, seen_through_seq=source.seq, prompt=prompt,
                                            attachments=attachments, parallel_members=ids,
                                            input_context={"watermark": watermark, "event_seqs": [e.seq for e in delta]}))
    return decide("task", "parallel_assignments", task=plans[0], tasks=tuple(plans))
