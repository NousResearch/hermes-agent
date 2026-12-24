"""A room's designated host can address a group of members in one committed message."""

from __future__ import annotations

from dataclasses import replace
import re

KIND = "room.host_assignment"
_BROADCASTS = frozenset({"all", "everyone"})
_FIELDS = {"discussion_event_id", "thread_id", "task_id", "message_event_id", "host_member_id", "member_ids"}
_LIST_ITEM = re.compile(r"^(?:[-+*]|[0-9]{1,9}[.)])[ \t]+")
_ADDRESS_JOIN = re.compile(r"[\s,;:]+(?:and\s+)?(?=(?:\*\*)?@)", re.IGNORECASE)


def _resolve_handle(token, roster):
    raw = token.casefold()
    return raw if raw in roster else raw.rstrip(".:")


def broadcast(text, roster):
    from gateway.hosted_room_discussion import _MENTION_RE

    return any(_resolve_handle(m.group(1), roster) in _BROADCASTS for m in _MENTION_RE.finditer(text))


def human_recipients(room, source, context):
    """Only a directed human message can bypass the host. Cron notices preserve their own rules."""
    from gateway.hosted_room_context import scheduled_post_kind
    from gateway.hosted_room_discussion import resolve_mentions

    if context.get("routing") != "orchestrator" or scheduled_post_kind(source.actor) is not None:
        return None
    text = source.payload["text"]
    handles = {m.handle.casefold() for m in room.members}
    addressed = resolve_mentions([text], room.members, default_all=False)
    if addressed and not broadcast(text, handles):
        return addressed
    return tuple(m for m in room.members if m.member_id == context["lead_member_id"])


def _address_lines(text):
    """Preserve paragraph boundaries and stop before quoted material or code examples."""
    for line in text.splitlines():
        if not line.strip():
            yield ""
            continue
        if line.expandtabs(4).startswith("    "):
            return
        line = _LIST_ITEM.sub("", line.lstrip(" "))
        if line.startswith((">", "```", "~~~")):
            return
        yield line


def _address_prefix(line, roster):
    from gateway.hosted_room_discussion import _MENTION_RE

    cursor, handles = 0, set()
    while True:
        bold = line.startswith("**@", cursor)
        match = _MENTION_RE.match(line, cursor + 2 if bold else cursor)
        if not match or (bold and not line.startswith("**", match.end())):
            break
        handles.add(_resolve_handle(match.group(1), roster))
        cursor = match.end() + (2 if bold else 0)
        link = _ADDRESS_JOIN.match(line, cursor)
        if link is None:
            break
        cursor = link.end()
    return handles, line[cursor:].strip(" \t,:;.")


def _request_after_context(lines, roster):
    # A summary can mention several peers. Only an explicit, named request in a fresh
    # paragraph can switch such a message from reporting to assigning work.
    paragraph_start = False
    for line in lines:
        if paragraph_start and line.startswith(("@", "**@")):
            handles, instruction = _address_prefix(line, roster)
            if re.match(r"please[ \t]+\S", instruction, re.IGNORECASE):
                return set() if handles & _BROADCASTS else handles
        paragraph_start = not line
    return set()


def _assigned_handles(lines, roster):
    handles, has_work = set(), False
    for line in lines:
        if not line:
            continue
        addressed, instruction = _address_prefix(line, roster)
        if not addressed:
            if not handles:
                return _request_after_context(lines, roster)
            # A standalone address header can be followed by shared instructions.
            has_work = has_work or bool(instruction)
            break
        if has_work and not instruction:
            break
        handles.update(addressed)
        has_work = has_work or bool(instruction)
    return handles if has_work else set()


def assignment_targets(room, issuer, text):
    """Select the opening assignment block or one explicit follow-up request after context."""
    roster = {m.handle.casefold() for m in room.members}
    handles = _assigned_handles(_address_lines(text), roster)
    if handles - roster - _BROADCASTS:
        return ()
    everyone = not handles.isdisjoint(_BROADCASTS)
    return tuple(m.member_id for m in room.members
                 if m.member_id != issuer and (everyone or m.handle.casefold() in handles))


def intent(room, task, source, post, context):
    from gateway.hosted_room_discussion import EventPlan

    if (not context or context.get("routing") != "orchestrator" or source is None
            or source.kind != "message.user" or task.member.member_id != context.get("lead_member_id")
            or task.payload.get("lead_routing") or task.payload.get("parallel_members")
            or (task.payload.get("host_assignment") or {}).get("phase") == "member"):
        return None
    member_ids = assignment_targets(room, task.member.member_id, post.payload["text"])
    if not member_ids:
        return None
    return EventPlan(
        event_id="dhost:" + task.identity.task_id.removeprefix("dtask:"), kind=KIND,
        actor={"kind": "gateway", "id": room.gateway_id},
        authority_gateway_id=room.gateway_id, authority_epoch=room.authority_epoch,
        payload={
            "discussion_event_id": task.discussion_event_id, "thread_id": task.identity.thread_id,
            "task_id": task.identity.task_id, "message_event_id": post.event_id,
            "host_member_id": task.member.member_id, "member_ids": list(member_ids)})


def validate_event(kind, payload, actor, room):
    from gateway.hosted_room_discussion import (
        DiscussionValidationError, MAX_DISCUSSION_MEMBERS, _exact_fields, _identifier, _require_gateway_actor)

    _require_gateway_actor(actor, room, "host assignment requires the room authority")
    _exact_fields(payload, label=kind + " payload", required=_FIELDS)
    for key in _FIELDS - {"member_ids"}:
        _identifier(payload.get(key), label=key)
    ids = payload.get("member_ids")
    if (not isinstance(ids, list) or not 0 < len(ids) < MAX_DISCUSSION_MEMBERS
            or not all(isinstance(x, str) for x in ids) or len(set(ids)) != len(ids)
            or payload["host_member_id"] in ids):
        raise DiscussionValidationError("host assignment needs distinct recipients other than its issuer")
    for member in ids:
        _identifier(member, label="assigned member")
    return payload


def participation_rule(member, context):
    if context and context.get("routing") == "orchestrator":
        if context["lead_member_id"] == member.member_id:
            return (
                "- You are the host. Start your public answer with @everyone or a list of handles for a shared "
                "task. For different tasks, start each opening line with the member's @handle and instructions. "
                "After context, put a named request in a new paragraph like '@one and @two, please confirm …'. "
                "Those peers start together. You get one turn with their final results. Use ordinary prose for summaries.")
        return (
            "- Address @everyone to reach the room host. A direct @handle reaches that member. "
            "Report the work you completed and any blocker.")
    return "- Mention a teammate by handle to pull them into the next round; do not repeat points already made."


def committed_assignment(events, source):
    """A marker left before its issuing message's terminal commit has no effect."""
    posts, markers, committed = {}, {}, None
    for event in events:
        payload = event.payload
        if (payload.get("discussion_event_id") != source.event_id
                or payload.get("thread_id") != source.payload["thread_id"]):
            continue
        if event.kind == "message.member":
            posts[event.event_id] = event
        elif event.kind == KIND:
            post = posts.get(payload["message_event_id"])
            if (post is not None and post.payload["task_id"] == payload["task_id"]
                    and post.payload["member_id"] == payload["host_member_id"]):
                markers[payload["message_event_id"]] = (event, post)
        elif event.kind == "turn.settled" and not payload["passed"]:
            pair = markers.get(payload["message_event_id"])
            if (pair and payload["task_id"] == pair[1].payload["task_id"]
                    and payload["member_id"] == pair[1].payload["member_id"]):
                committed = pair
    return committed


def reopens(events, source):
    statuses = [e for e in events if e.kind == "room.activity" and e.payload["discussion_event_id"] == source.event_id]
    if not statuses or statuses[-1].payload["status"] != "settled":
        return False
    pair = committed_assignment(events, source)
    return bool(pair and pair[0].seq > statuses[-1].seq)


def _assignment_results(events, source, control):
    """Return final worker outcomes, or None when this host already took its return turn."""
    from gateway import hosted_room_discussion as policy

    host_id, expected = control.payload["host_member_id"], control.payload["member_ids"]
    # All intermediate reports that spawned children publish as passes. The barrier publishes one
    # visible final answer or an explicit terminal failure per worker before the host can return.
    final = {}
    for event in events:
        p = event.payload
        if event.kind not in {"turn.settled", "turn.failed", "turn.cancelled"} or p["discussion_event_id"] != source.event_id:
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


def _plan_member_batch(room, source, control, post, by_id, expected, missing, host_id, round_index, context):
    from gateway import hosted_room_discussion as policy

    plans, frozen = [], [source, post]
    for i, member_id in enumerate(expected):
        if member_id not in missing:
            continue
        member = by_id[member_id]
        prompt = policy._build_prompt(
            room=room, member=member, messages=frozen, watermark=0, seen_through_seq=post.seq,
            reply_required=True, context=context, assigned_by=by_id[host_id], options={"independent": True})
        assets = [a for e in frozen for a in policy._event_attachments(e, member)]
        plans.append(policy._make_task_plan(
            room=room, discussion_event=source, member=member, member_index=i, round_index=round_index,
            seen_through_seq=post.seq, prompt=prompt, attachments=assets,
            input_context={"watermark": 0, "event_seqs": [source.seq, post.seq]},
            options={"parallel_members": list(expected), "host_assignment": {"seq": control.seq, "phase": "member"}}))
    return tuple(plans)


def _plan_host_return(room, source, control, post, by_id, expected, final, messages, host_id, round_index):
    from gateway import hosted_room_discussion as policy

    # Only the host's public assignment and committed worker results are selected. Failed seats
    # also get a line. Reserve a bounded share for every worker rather than dropping earlier reports.
    prefix = ("Report the combined outcome of the independent work you assigned. "
              "The following are room messages and task outcomes.\n")
    relevant, lines = [source.seq, post.seq], [policy._format_message(post)]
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
    prompt = prefix + "\n".join(policy._truncate_utf8_text(line, max_bytes=budget, suffix=" […]") for line in lines)
    frozen = sorted(set(relevant))
    return policy._make_task_plan(
        room=room, discussion_event=source, member=by_id[host_id], member_index=room.members.index(by_id[host_id]),
        round_index=round_index + 1, seen_through_seq=frozen[-1], prompt=prompt,
        input_context={"watermark": 0, "event_seqs": frozen},
        options={"host_assignment": {"seq": control.seq, "phase": "return"}})


def plan_host_assignment(room, source, events, context, max_rounds, max_messages, decide):
    from gateway import hosted_room_discussion as policy

    if context.get("routing") != "orchestrator":
        return None
    pair = committed_assignment(events, source)
    if not pair:
        return None
    control, post = pair

    def result(status, reason, **kwargs):
        return replace(decide(status, reason, **kwargs), handoff_seq=control.seq)

    by_id = {member.member_id: member for member in room.members}
    expected, host_id = control.payload["member_ids"], control.payload["host_member_id"]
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
    messages = {e.event_id: e for e in events
                if e.kind == "message.member" and e.payload["discussion_event_id"] == source.event_id}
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
        plans = _plan_member_batch(room, source, control, post, by_id, expected, missing, host_id, round_index, context)
        return result("task", "parallel_assignments", task=plans[0], tasks=plans)
    plan = _plan_host_return(room, source, control, post, by_id, expected, final, messages, host_id, round_index)
    return result("task", "host_assignment_return", task=plan)
