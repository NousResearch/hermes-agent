"""Plan an authenticated room host's independent assignments and its single return turn."""

from __future__ import annotations

from dataclasses import replace

from gateway import hosted_room_discussion as policy


def committed_assignment(events, source):
    """A marker left before its issuing message's terminal commit has no effect."""
    posts, markers = {}, {}
    committed = None
    for event in events:
        payload = event.payload
        if (
            payload.get("discussion_event_id") != source.event_id
            or payload.get("thread_id") != source.payload["thread_id"]
        ):
            continue
        if event.kind == "message.member":
            posts[event.event_id] = event
        elif event.kind == "room.host_assignment":
            post = posts.get(payload["message_event_id"])
            if (
                post is not None
                and post.payload["task_id"] == payload["task_id"]
                and post.payload["member_id"] == payload["host_member_id"]
            ):
                markers[payload["message_event_id"]] = (event, post)
        elif event.kind == "turn.settled" and not payload["passed"]:
            pair = markers.get(payload["message_event_id"])
            if (
                pair
                and payload["task_id"] == pair[1].payload["task_id"]
                and payload["member_id"] == pair[1].payload["member_id"]
            ):
                committed = pair
    return committed


def reopens(events, source):
    statuses = [
        e for e in events if e.kind == "room.activity" and e.payload["discussion_event_id"] == source.event_id
    ]
    if not statuses or statuses[-1].payload["status"] != "settled":
        return False
    pair = committed_assignment(events, source)
    return bool(pair and pair[0].seq > statuses[-1].seq)


def _assignment_results(events, source, control):
    """Return final worker outcomes, or None when this host already took its return turn."""
    host_id = control.payload["host_member_id"]
    expected = control.payload["member_ids"]
    # All intermediate reports that spawned children publish as passes. The barrier publishes one
    # visible final answer or an explicit terminal failure per worker before the host can return.
    final = {}
    for event in events:
        p = event.payload
        if (
            event.kind not in {"turn.settled", "turn.failed", "turn.cancelled"}
            or p["discussion_event_id"] != source.event_id
        ):
            continue
        turn = policy._TURN_ID_RE.fullmatch(p["turn_id"])
        if not turn or turn.group("assignment") != str(control.seq):
            continue
        if turn.group("phase") == "r" and p["member_id"] == host_id:
            return None
        if turn.group("phase") == "m" and p["member_id"] in expected:
            if event.kind == "turn.settled" and p["passed"]:
                continue
            final[p["member_id"]] = event
    return final


def plan_host_assignment(room, source, events, context, max_rounds, max_messages, decide):
    if context.get("routing") != "orchestrator":
        return None
    pair = committed_assignment(events, source)
    if not pair:
        return None
    control, post = pair

    def result(status, reason, **kwargs):
        return replace(decide(status, reason, **kwargs), handoff_seq=control.seq)

    by_id = {member.member_id: member for member in room.members}
    expected = control.payload["member_ids"]
    host_id = control.payload["host_member_id"]
    if host_id != context.get("lead_member_id"):
        return None
    if host_id not in by_id or any(m not in by_id for m in expected):
        return result("settled", "assignment_roster_changed")
    issuer = policy._TURN_ID_RE.fullmatch(post.payload["turn_id"])
    if not issuer or issuer.group("member") != policy._member_digest(by_id[host_id]):
        return result("settled", "assignment_roster_changed")

    final = _assignment_results(events, source, control)
    if final is None:
        return result("settled", "host_assignments_complete")
    messages = {
        e.event_id: e
        for e in events
        if e.kind == "message.member" and e.payload["discussion_event_id"] == source.event_id
    }
    if len(messages) >= max_messages:
        return result("bounded", "max_messages")
    round_index = int(post.payload["round_index"]) + 1
    # Dispatch only when the budget also covers the host collecting the results.
    if round_index + 1 >= max_rounds:
        return result("bounded", "max_rounds")
    missing = [m for m in expected if m not in final]
    if missing:
        if len(messages) + len(missing) >= max_messages:
            return result("bounded", "max_messages")
        plans = []
        for i, member_id in enumerate(expected):
            if member_id not in missing:
                continue
            member = by_id[member_id]
            frozen = [source, post]
            prompt = policy._build_prompt(
                room=room,
                member=member,
                messages=frozen,
                watermark=0,
                seen_through_seq=post.seq,
                reply_required=True,
                context=context,
                assigned_by=by_id[host_id],
                options={"independent": True},
            )
            assets = [a for e in frozen for a in policy._event_attachments(e, member)]
            plans.append(
                policy._make_task_plan(
                    room=room,
                    discussion_event=source,
                    member=member,
                    member_index=i,
                    round_index=round_index,
                    seen_through_seq=post.seq,
                    prompt=prompt,
                    attachments=assets,
                    input_context={"watermark": 0, "event_seqs": [source.seq, post.seq]},
                    options={"parallel_members": list(expected),
                             "host_assignment": {"seq": control.seq, "phase": "member"}},
                )
            )
        return result("task", "parallel_assignments", task=plans[0], tasks=tuple(plans))

    # Only the host's public assignment and committed worker results are selected. Failed seats
    # also get a line. Reserve a bounded share for every worker rather than dropping earlier reports.
    prefix = "Report the combined outcome of the independent work you assigned. The following are room messages and task outcomes.\n"
    relevant = [source.seq, post.seq]
    lines = [policy._format_message(post)]
    for member_id in expected:
        terminal = final[member_id]
        if terminal.kind == "turn.settled":
            reply = messages[terminal.payload["message_event_id"]]
            relevant.append(reply.seq)
            lines.append(policy._format_message(reply))
        else:
            detail = terminal.payload.get("error") or terminal.payload.get("reason") or terminal.kind
            lines.append(f"@{by_id[member_id].handle} ({terminal.kind.removeprefix('turn.')}): {detail}")
    budget = (policy.driver.MAX_PROMPT_BYTES - len(prefix.encode()) - len(lines) * 2) // len(lines)
    prompt = prefix + "\n".join(
        policy._truncate_utf8_text(line, max_bytes=budget, suffix=" […]") for line in lines
    )
    frozen = sorted(set(relevant))
    plan = policy._make_task_plan(
        room=room,
        discussion_event=source,
        member=by_id[host_id],
        member_index=room.members.index(by_id[host_id]),
        round_index=round_index + 1,
        seen_through_seq=frozen[-1],
        prompt=prompt,
        input_context={"watermark": 0, "event_seqs": frozen},
        options={"host_assignment": {"seq": control.seq, "phase": "return"}},
    )
    return result("task", "host_assignment_return", task=plan)
