"""A room's designated host can address a group of members in one committed message."""

from __future__ import annotations

import re

KIND = "room.host_assignment"
_BROADCASTS = frozenset({"all", "everyone"})
_FIELDS = {
    "discussion_event_id",
    "thread_id",
    "task_id",
    "message_event_id",
    "host_member_id",
    "member_ids",
}
_LIST_ITEM = re.compile(r"^(?:[-+*]|[0-9]{1,9}[.)])[ \t]+")
_ADDRESS_JOIN = re.compile(r"[\s,;:]+(?:and\s+)?(?=(?:\*\*)?@)", re.IGNORECASE)


def _resolve_handle(token, roster):
    raw = token.casefold()
    return raw if raw in roster else raw.rstrip(".:")


def broadcast(text, roster):
    from gateway.hosted_room_discussion import _MENTION_RE

    return any(
        _resolve_handle(m.group(1), roster) in _BROADCASTS
        for m in _MENTION_RE.finditer(text)
    )


def human_recipients(room, source, context):
    """Only a directed human message can bypass the host. Cron notices preserve their own rules."""
    from gateway.hosted_room_context import scheduled_post_kind
    from gateway.hosted_room_discussion import resolve_mentions

    if (
        context.get("routing") != "orchestrator"
        or scheduled_post_kind(source.actor) is not None
    ):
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
    handles = set()
    has_work = False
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
    return tuple(
        m.member_id for m in room.members
        if m.member_id != issuer and (everyone or m.handle.casefold() in handles)
    )


def intent(room, task, source, post, context):
    from gateway.hosted_room_discussion import EventPlan

    if (
        not context
        or context.get("routing") != "orchestrator"
        or source is None
        or source.kind != "message.user"
        or task.member.member_id != context.get("lead_member_id")
        or task.payload.get("lead_routing")
        or task.payload.get("parallel_members")
        or (task.payload.get("host_assignment") or {}).get("phase") == "member"
    ):
        return None
    member_ids = assignment_targets(room, task.member.member_id, post.payload["text"])
    if not member_ids:
        return None
    return EventPlan(
        event_id="dhost:" + task.identity.task_id.removeprefix("dtask:"),
        kind=KIND,
        actor={"kind": "gateway", "id": room.gateway_id},
        authority_gateway_id=room.gateway_id,
        authority_epoch=room.authority_epoch,
        payload={
            "discussion_event_id": task.discussion_event_id,
            "thread_id": task.identity.thread_id,
            "task_id": task.identity.task_id,
            "message_event_id": post.event_id,
            "host_member_id": task.member.member_id,
            "member_ids": list(member_ids),
        },
    )


def validate_event(kind, payload, actor, room):
    from gateway.hosted_room_discussion import (
        DiscussionValidationError,
        MAX_DISCUSSION_MEMBERS,
        _exact_fields,
        _identifier,
        _require_gateway_actor,
    )

    _require_gateway_actor(actor, room, "host assignment requires the room authority")
    _exact_fields(payload, label=kind + " payload", required=_FIELDS)
    for key in _FIELDS - {"member_ids"}:
        _identifier(payload.get(key), label=key)
    ids = payload.get("member_ids")
    if (
        not isinstance(ids, list)
        or not 0 < len(ids) < MAX_DISCUSSION_MEMBERS
        or not all(isinstance(x, str) for x in ids)
        or len(set(ids)) != len(ids)
        or payload["host_member_id"] in ids
    ):
        raise DiscussionValidationError(
            "host assignment needs distinct recipients other than its issuer"
        )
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
                "Those peers start together. You get one turn with their final results. Use ordinary prose for summaries."
            )
        return (
            "- Address @everyone to reach the room host. A direct @handle reaches that member. "
            "Report the work you completed and any blocker."
        )
    return "- Mention a teammate by handle to pull them into the next round; do not repeat points already made."
