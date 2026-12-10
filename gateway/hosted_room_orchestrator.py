"""A room's designated host can address a group of members in one committed message."""

from __future__ import annotations

import re

KIND = "room.host_assignment"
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
        _resolve_handle(m.group(1), roster) in {"all", "everyone"}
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


def assignment_targets(room, issuer, text):
    """Read the opening block of directly addressed instructions, in one line or several paragraphs."""
    from gateway.hosted_room_discussion import _MENTION_RE

    roster = {m.handle.casefold(): m.member_id for m in room.members}
    targets = set()
    has_work = False
    for line in text.splitlines():
        if not line.strip():
            continue
        # Stop at prose, a quote, a fence or indented code. Never search the rest of the
        # message for handles: shared instructions and examples can mention other members.
        if line.expandtabs(4).startswith("    "):
            break
        line = _LIST_ITEM.sub("", line.lstrip(" "))
        if not line.startswith(("@", "**@")):
            # Preserve a standalone address header followed by shared instructions.
            has_work = has_work or bool(line.strip(" \t,:;."))
            break
        cursor, addressed = 0, set()
        while True:
            bold = line.startswith("**@", cursor)
            match = _MENTION_RE.match(line, cursor + 2 if bold else cursor)
            if not match or (bold and not line.startswith("**", match.end())):
                break
            handle = _resolve_handle(match.group(1), roster)
            if handle in {"everyone", "all"}:
                addressed.update(roster.values())
            elif handle in roster:
                addressed.add(roster[handle])
            else:
                return ()
            cursor = match.end() + (2 if bold else 0)
            link = _ADDRESS_JOIN.match(line, cursor)
            if link is None:
                break
            cursor = link.end()
        if not addressed:
            break
        instruction = line[cursor:].strip(" \t,:;.")
        if has_work and not instruction:
            break
        targets.update(addressed)
        has_work = has_work or bool(instruction)
    if not has_work:
        return ()
    return tuple(m.member_id for m in room.members if m.member_id != issuer and m.member_id in targets)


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
                "Those peers start together. You get one turn with their final results. Start a summary with "
                "ordinary prose when no new work is needed."
            )
        return (
            "- Address @everyone to reach the room host. A direct @handle reaches that member. "
            "Report the work you completed and any blocker."
        )
    return "- Mention a teammate by handle to pull them into the next round; do not repeat points already made."
