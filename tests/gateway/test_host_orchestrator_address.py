"""A room role authorizes fan-out; text and mentions alone cannot grant it."""

import pytest

from gateway import hosted_room_discussion as policy
from gateway.hosted_room_orchestrator import KIND
from tests.gateway.test_hosted_room_discussion import (
    LOCAL_PROFILES,
    _append_user,
    _events,
    room_db,
    store_fixture,
)


@pytest.mark.parametrize(
    ("incoming", "speaker", "answer", "targets"),
    [
        (
            "@everyone check independently",
            "research",
            "@build, @review check independently",
            ("member-build", "member-review"),
        ),
        (
            "coordinate this",
            "research",
            "The previous answer mentioned @build and @review.",
            (),
        ),
        ("@build please let everyone know", "build", "@everyone investigate this", ()),
        ("@research hello", "research", "@research alone", ()),
    ],
)
def test_only_an_addressed_task_from_the_designated_host_dispatches(
    room_db, incoming, speaker, answer, targets
):
    store, room = room_db
    _append_user(store, event_id="start", text=incoming)
    context = {"routing": "orchestrator", "lead_member_id": "member-research"}
    events = _events(store)
    turn = policy.plan_next_task(
        room, events, local_profiles=LOCAL_PROFILES, room_context=context
    ).task
    assert turn.member.handle == speaker
    effects = policy.plan_publication(
        room,
        events,
        turn,
        status="settled",
        result={"text": answer},
        local_profiles=LOCAL_PROFILES,
        room_context=context,
    ).events
    assignments = [e for e in effects if e.kind == KIND]
    if not targets:
        assert not assignments
        return
    (assignment,) = assignments
    assert tuple(assignment.payload["member_ids"]) == targets
    assert assignment.actor == {"kind": "gateway", "id": room["authority_gateway_id"]}
    assert [e.kind for e in effects] == ["message.member", KIND, "turn.settled"]
