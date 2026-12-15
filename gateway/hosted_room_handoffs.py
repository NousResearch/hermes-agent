"""Deliver a newly published, addressed child report after its ordinary discussion settled."""

from dataclasses import replace

EVENT_KIND = "room.peer_handoff"
READ_KIND = "room.peer_seen"


def directed(room, speaker, text, context):
    from gateway import hosted_room_discussion as p

    if not context or context.get("routing") != "orchestrator":
        return p.resolve_mentions([text], room.members, default_all=False)
    host_id = context.get("lead_member_id")
    if speaker == host_id:
        return ()  # Only an authenticated host assignment dispatches workers.

    # Replace a broadcast with the host's address while retaining explicit peer handles.
    handles = {member.handle.casefold() for member in room.members}
    host = next((member for member in room.members if member.member_id == host_id), None)

    def address(match):
        handle = match.group(1).casefold()
        if handle not in handles and handle.rstrip(".:") in {"all", "everyone"}:
            return f"@{host.handle}" if host else ""
        return match.group(0)

    return p.resolve_mentions([p._MENTION_RE.sub(address, text)], room.members, default_all=False)


def followup_plan(room_value, source, parent, *, local_profiles):
    """Report a child's findings in the originating thread from the exact admitted parent."""
    from gateway import hosted_room_discussion as p

    room = p.validate_room(room_value, local_profiles=local_profiles)
    member = next((m for m in room.members if m.member_id == parent["payload"]["target_member_id"]), None)
    identity = parent["identity"]
    match = p._TURN_ID_RE.fullmatch(identity.turn_id)
    if member is None or not match or p._member_digest(member) != match.group("member"):
        return None
    source, = p._validated_events([source], room=room)
    ref = {
        "task_id": identity.task_id,
        "thread_id": identity.thread_id,
        "turn_id": identity.turn_id,
        "execution_generation": parent["execution_generation"],
        "delegation_ids": parent["result"]["room_followup"]["delegation_ids"],
    }
    options = {"room_followup": ref}
    if assignment := parent["payload"].get("host_assignment"):
        options["host_assignment"] = assignment
    return p._make_task_plan(
        room=room, discussion_event=source, member=member, member_index=room.members.index(member),
        round_index=int(match.group("round")), seen_through_seq=source.seq,
        prompt="Review the completed background results for this request. Verify the findings and report the outcome to the room.",
        input_context={"watermark": 0, "event_seqs": [source.seq]}, options=options)


def read_effect(room, task):
    from gateway.hosted_room_discussion import EventPlan

    seqs = task.payload.get("peer_handoff_seqs")
    if not seqs:
        return None
    return EventPlan(
        event_id="dread:" + task.identity.task_id.removeprefix("dtask:"),
        kind=READ_KIND,
        actor={"kind": "gateway", "id": room.gateway_id},
        authority_gateway_id=room.gateway_id,
        authority_epoch=room.authority_epoch,
        payload={
            "thread_id": task.identity.thread_id,
            "discussion_event_id": task.discussion_event_id,
            "member_id": task.member.member_id,
            "task_id": task.identity.task_id,
            "event_seqs": list(seqs),
        },
    )


def intent(room, task, source, message, context=None, *, events=()):
    """Record a fresh handoff against the discussion that can act on the public report."""
    from gateway.hosted_room_discussion import EventPlan
    from gateway.hosted_room_context import scheduled_post_kind

    if (
        not (task.payload.get("room_followup") or task.payload.get("peer_handoff_seqs"))
        or (task.payload.get("host_assignment") or {}).get("phase") == "member"
        or source is None
    ):
        return None
    event_id = "dpeer:" + task.identity.task_id.removeprefix("dtask:")
    if any(e.kind == EVENT_KIND and e.event_id == event_id for e in events):
        return None  # Complete publication with the already committed handoff.
    newer_discussion = source.event_id != task.discussion_event_id
    if newer_discussion and (
        not task.payload.get("room_followup")
        or scheduled_post_kind(source.actor) is not None
        or any(e.event_id == message.event_id and e.seq < source.seq for e in events)
    ):
        return None  # A newer message cannot adopt a report that was already public.
    recipients = [
        m.member_id
        for m in directed(room, task.member.member_id, message.payload["text"], context)
        if m.member_id != task.member.member_id
    ]
    if not recipients:
        return None
    return EventPlan(
        event_id=event_id,
        kind=EVENT_KIND,
        actor={"kind": "gateway", "id": room.gateway_id},
        authority_gateway_id=room.gateway_id,
        authority_epoch=room.authority_epoch,
        payload={
            "thread_id": task.identity.thread_id,
            "discussion_event_id": source.event_id,
            "task_id": task.identity.task_id,
            "message_event_id": message.event_id,
            "member_ids": recipients,
        },
    )


def validate_event(kind, payload, actor, room):
    from gateway.hosted_room_discussion import (
        _exact_fields,
        _identifier,
        _require_gateway_actor,
        DiscussionValidationError,
        MAX_DISCUSSION_MEMBERS,
    )

    _require_gateway_actor(actor, room, "peer handoff needs the room authority")
    if kind == READ_KIND:
        _exact_fields(
            payload,
            label=kind + " payload",
            required={
                "thread_id",
                "discussion_event_id",
                "task_id",
                "member_id",
                "event_seqs",
            },
        )
        for field in ("thread_id", "discussion_event_id", "task_id", "member_id"):
            _identifier(payload.get(field), label=field)
        from session_rules.hosted_tasks import validate_task_input

        validate_task_input({"watermark": 0, "event_seqs": payload["event_seqs"]})
        return payload
    _exact_fields(
        payload,
        label=kind + " payload",
        required={
            "thread_id",
            "discussion_event_id",
            "task_id",
            "message_event_id",
            "member_ids",
        },
    )
    for field in ("thread_id", "discussion_event_id", "task_id", "message_event_id"):
        _identifier(payload.get(field), label=field)
    ids = payload.get("member_ids")
    if (
        not isinstance(ids, list)
        or not 0 < len(ids) <= MAX_DISCUSSION_MEMBERS
        or any(not isinstance(v, str) for v in ids)
        or len(set(ids)) != len(ids)
    ):
        raise DiscussionValidationError("peer handoff requires distinct recipient ids")
    for member in ids:
        _identifier(member, label="handoff member")
    return payload


def boundary(events, source):
    """The settled boundary opened by a *new* intent and its committed member reply."""

    controls = [
        e
        for e in events
        if e.payload.get("discussion_event_id") == source.event_id and e.kind in ("room.activity", "room.continued")
    ]
    if not controls:
        return None
    if controls[-1].kind == "room.activity" and controls[-1].payload.get("status") == "bounded":
        return None
    close = next(
        (e.seq for e in reversed(controls) if e.kind == "room.activity" and e.payload.get("status") == "settled"),
        None,
    )
    if close is None:
        return None
    return close if _committed_handoffs(events, source, close) else None


def _committed_handoffs(events, source, close):
    thread_id = source.payload["thread_id"]
    marked, messages, settled = {}, {}, {}
    for event in events:
        payload = event.payload
        if event.seq <= close or payload.get("thread_id") != thread_id:
            continue
        if event.kind == EVENT_KIND and payload["discussion_event_id"] == source.event_id:
            marked[payload["message_event_id"]] = event
        elif event.kind == "message.member":
            messages[event.event_id] = event
        elif event.kind == "turn.settled" and not payload["passed"]:
            settled[payload["message_event_id"]] = event
    # A newer discussion can own the handoff without changing the emitter's post or terminal receipt.
    return [
        (post, marker.payload["member_ids"])
        for event_id, post in messages.items()
        if (marker := marked.get(event_id)) is not None
        and (terminal := settled.get(event_id)) is not None
        and post.seq < marker.seq < terminal.seq
        and marker.payload["task_id"] == post.payload["task_id"] == terminal.payload["task_id"]
        and post.payload["discussion_event_id"] == terminal.payload["discussion_event_id"]
        and post.payload["turn_id"] == terminal.payload["turn_id"]
        and post.payload["member_id"] == terminal.payload["member_id"]
    ]


def next_turn(
    room,
    source,
    events,
    messages,
    context,
    watermarks,
    close,
    max_rounds,
    decide,
):
    from gateway import hosted_room_discussion as p

    represented = {m.member_id: m for m in room.members}
    # Completion of unrelated child reports does not acknowledge a peer message.
    # Only a committed input receipt of the addressed turn (including PASS) can consume it.
    terminal_by_id = {
        e.payload["task_id"]: e
        for e in events
        if e.kind in p._TERMINAL_EVENT_KINDS and e.payload["discussion_event_id"] == source.event_id
    }
    consumed = {}
    for read in events:
        if read.kind != READ_KIND or read.payload["discussion_event_id"] != source.event_id:
            continue
        terminal = terminal_by_id.get(read.payload["task_id"])
        if terminal and read.seq < terminal.seq and terminal.payload["member_id"] == read.payload["member_id"]:
            consumed.setdefault(read.payload["member_id"], set()).update(read.payload["event_seqs"])
    pending = {}
    for post, recipients in _committed_handoffs(events, source, close):
        for member in recipients:
            if (
                member != post.payload["member_id"]
                and member in represented
                and post.seq not in consumed.get(member, ())
            ):
                pending.setdefault(member, []).append(post)
    limited = False
    term = list(terminal_by_id.values())
    for member in room.members:
        posts = pending.get(member.member_id)
        if not posts:
            continue
        # Oldest unread request takes precedence. Combine newer requests when the same frozen
        # prompt can contain both. The next turn handles any beyond the input bound.
        unread = {e.seq for e in posts}
        wm = min(
            watermarks.get((source.payload["thread_id"], member.member_id), 0),
            posts[0].seq - 1,
        )
        eligible = [e for e in messages if wm < e.seq <= posts[-1].seq]
        pos = next(i for i, e in enumerate(eligible) if e.seq == posts[0].seq)
        eligible = eligible[max(0, pos - 3) :][: p.MAX_DISCUSSION_DELTA_LINES]
        # A read marker can name only text that was actually shown. Do not let transcript
        # byte limits or attachment prefixes silently consume an older pending handoff.
        for pos in reversed(range(len(eligible))):
            post = eligible[pos]
            if post.seq not in unread:
                continue
            frozen = eligible[: pos + 1]
            delta, attachments = p._bounded_task_delta(frozen, watermark=wm, member=member)
            if not delta or delta[-1].seq != post.seq:
                delta, attachments = p._bounded_task_delta(
                    [e for e in frozen if e.seq >= posts[0].seq], watermark=wm, member=member
                )
            if not delta or delta[-1].seq != post.seq:
                continue
            frozen_wm = max(wm, delta[0].seq - 1)
            shown = []
            prompt = p._build_prompt(
                room=room,
                member=member,
                messages=delta,
                watermark=frozen_wm,
                seen_through_seq=post.seq,
                context=context,
                options={"included_event_seqs": shown},
            )
            if posts[0].seq in shown:
                break
        else:
            raise p.DiscussionValidationError("Could not fit the oldest addressed peer message in the turn")
        report_round = int(post.payload["round_index"]) if post.payload["discussion_event_id"] == source.event_id else 0
        idx = 1 + max(
            [report_round]
            + [int(e.payload["round_index"]) for e in term if e.payload["member_id"] == member.member_id]
        )
        if idx >= max_rounds:
            limited = True
            continue
        plan = p._make_task_plan(
            room=room,
            discussion_event=source,
            member=member,
            member_index=room.members.index(member),
            round_index=idx,
            seen_through_seq=post.seq,
            prompt=prompt,
            attachments=attachments,
            input_context={
                "watermark": frozen_wm,
                "event_seqs": [e.seq for e in delta],
            },
            options={"peer_handoff_seqs": [e.seq for e in delta if e.seq in unread and e.seq in shown]},
        )
        return replace(decide("task", "peer_handoff", task=plan), handoff_seq=close)
    return replace(
        decide("bounded", "max_rounds") if limited else decide("settled", "silent_round"),
        handoff_seq=close,
    )
