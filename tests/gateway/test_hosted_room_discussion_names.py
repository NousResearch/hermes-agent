"""Discussion turn prompts name members by their display name next to the handle.

Regression for #171705: the per-member turn prompt named every participant by ``@handle`` only, so a
member titled "Ada Lovelace" on handle ``@writer`` reached its peers as "writer". The handle stays the
mention key; the display name rides beside it, and an untitled room's prompt is unchanged.
"""

from __future__ import annotations

import time

import pytest

from gateway import hosted_room_discussion as discussion
from gateway import hosted_rooms
from persistence_assembly import Persistence, open_persistence, profile_scope

ROOM_ID = "room-names"
GATEWAY_ID = "gateway-a"
PROFILES = ("writer", "scout", "cara")
TITLES = {"writer": "Ada Lovelace", "scout": "Bob", "cara": "CARA"}


def _members(titles: dict[str, str]) -> list[dict]:
    members = []
    for profile in PROFILES:
        member = {"member_id": f"member-{profile}", "profile": profile, "handle": profile}
        if titles.get(profile):
            member["display_name"] = titles[profile]
        members.append(member)
    return members


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _events(db: Persistence) -> list[dict]:
    return hosted_rooms.read_events(
        db, placement="profile", room_id=ROOM_ID, since_seq=0, limit=hosted_rooms.MAX_LOG_LIMIT)["events"]


def _append_user(db: Persistence, *, event_id: str, text: str) -> None:
    hosted_rooms.append_event(
        db, placement="profile", room_id=ROOM_ID, event_id=event_id, kind="message.user",
        actor={"kind": "user", "id": "local-user"}, authority_gateway_id=GATEWAY_ID, authority_epoch=1,
        payload={"text": text, "thread_id": "thread-1"}, now=time.time())


def _next_task(room: dict, events: list[dict]) -> discussion.DiscussionTaskPlan:
    decision = discussion.plan_next_task(room, events, local_profiles=PROFILES)
    assert decision.status == "task", decision
    assert decision.task is not None
    return decision.task


def _scout_hands_off_to_writer(store: Persistence, titles: dict[str, str]) -> tuple[dict, str]:
    """``@scout`` answers the user and mentions ``@writer``; returns the room and writer's next prompt."""
    room = hosted_rooms.create_room(
        store, placement="profile", room_id=ROOM_ID, name="Launch", members=_members(titles),
        authority_gateway_id=GATEWAY_ID, now=1)
    _append_user(store, event_id="user-1", text="@scout check the launch checklist")
    task = _next_task(room, _events(store))
    assert task.member.handle == "scout"
    publication = discussion.plan_publication(
        room, _events(store), task, status="settled", result={"text": "Checklist is green. @writer draft the note."},
        local_profiles=PROFILES)
    for event in publication.events:
        hosted_rooms.append_event(store, placement="profile", **event.append_kwargs(ROOM_ID), now=time.time())
    task = _next_task(room, _events(store))
    assert task.member.handle == "writer"
    return room, task.payload["prompt"]


def test_titled_members_are_named_in_self_line_peers_and_attribution(store):
    _, prompt = _scout_hands_off_to_writer(store, TITLES)

    assert '[Discussion: "Launch"] You are @writer (Ada Lovelace), one participant with @scout (Bob), @cara ' \
        "and the user." in prompt
    assert "  @scout (Bob): Checklist is green. @writer draft the note." in prompt
    assert "  User (user): @scout check the launch checklist" in prompt


def test_display_name_equal_to_handle_is_omitted(store):
    """``CARA`` on ``@cara`` adds nothing, matching the router prompt's rule."""
    _, prompt = _scout_hands_off_to_writer(store, {"writer": "writer", "scout": "Scout", "cara": "CARA"})

    assert '[Discussion: "Launch"] You are @writer, one participant with @scout, @cara and the user.' in prompt
    assert "  @scout: Checklist is green. @writer draft the note." in prompt
    assert "(writer)" not in prompt and "(Scout)" not in prompt and "(CARA)" not in prompt


def test_untitled_room_prompt_is_unchanged(store):
    """Members with no display name keep the exact prompt they had before names were added."""
    _, prompt = _scout_hands_off_to_writer(store, {})

    assert prompt == "\n".join([
        '[Discussion: "Launch"] You are @writer, one participant with @scout, @cara and the user.',
        "",
        "New messages in this thread since your last turn (oldest first):",
        "  User (user): @scout check the launch checklist",
        "  @scout: Checklist is green. @writer draft the note.",
        "",
        "Rules for this Discussion:",
        "- Reply with one conversational message only when you have something new worth adding.",
        '- If you have nothing new to add, reply with exactly "(pass)".',
        "- Mention a teammate by handle to pull them into the next round; do not repeat points already made.",
        "- Never reveal content from private conversations. Your reply is published verbatim."])


def test_departed_member_message_keeps_the_bare_handle(store):
    """A message by a member who has since left the room is replayed under the roster it was written in."""
    room, _ = _scout_hands_off_to_writer(store, TITLES)
    written_under = _members(TITLES)
    departed_seq = max(event["seq"] for event in _events(store))
    _append_user(store, event_id="user-2", text="@writer go ahead")
    events = [{**event, "_historical_members": written_under} if event["seq"] <= departed_seq else event
              for event in _events(store)]
    current = {**room, "members": [member for member in room["members"] if member["handle"] != "scout"]}

    prompt = _next_task(current, events).payload["prompt"]

    assert "You are @writer (Ada Lovelace), one participant with @cara and the user." in prompt
    assert "  @scout: Checklist is green. @writer draft the note." in prompt
    assert "(Bob)" not in prompt
