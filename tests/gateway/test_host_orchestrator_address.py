"""A room role authorizes fan-out; text and mentions alone cannot grant it."""

import pytest

from gateway import hosted_room_discussion as policy
from gateway.hosted_room_orchestrator import KIND
from tests.gateway import test_hosted_room_discussion as rooms

room_db = rooms.room_db
store_fixture = rooms.store_fixture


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
        (
            "coordinate this",
            "research",
            "@build Check this.\n\n@review Examine the logs.",
            ("member-build", "member-review"),
        ),
        ("coordinate this", "research", "@build Check this.\n\n> @review is quoted.", ("member-build",)),
        ("coordinate this", "research", "@build Check this.\n```text\n@review is code.\n```", ("member-build",)),
        ("coordinate this", "research", "@build Check this.\n    @review is indented code.", ("member-build",)),
        (
            "coordinate this",
            "research",
            "@build Check this.\n\nResults follow.\n@review is a reference.",
            ("member-build",),
        ),
        ("coordinate this", "research", "Results follow.\n\n@build and @review completed checks.", ()),
        (
            "coordinate this",
            "research",
            "The two runs disagree.\n\nI used the same input.\n\n@build and @review, please confirm your versions.",
            ("member-build", "member-review"),
        ),
        ("coordinate this", "research", "I asked @build, please confirm the result.", ()),
        ("coordinate this", "research", "Details:\n@review, please confirm the result.", ()),
        ("coordinate this", "research", "Report.\n\nCC: @review, please confirm the result.", ()),
        ("coordinate this", "research", "Report.\n\n> @review, please confirm the result.", ()),
        ("coordinate this", "research", "Report.\n\n```text\n\n@review, please confirm the result.\n```", ()),
        ("coordinate this", "research", "Report.\n\n    @review, please confirm the result.", ()),
        ("coordinate this", "research", "Report.\n\n@everyone, please confirm the result.", ()),
        ("coordinate this", "research", "Report.\n\n@build and @unknown, please confirm the result.", ()),
        ("coordinate this", "research", "@review, @build\nRun both checks.", ("member-build", "member-review")),
        ("coordinate this", "research", "@build\n@review", ()),
        ("coordinate this", "research", "@build Check this.\n\n@review", ("member-build",)),
        ("coordinate this", "research", "@build Check what @review reported.", ("member-build",)),
        (
            "coordinate this",
            "research",
            "- @review Examine the logs.\n2. **@build** Check the build.\n- @review Check again.",
            ("member-build", "member-review"),
        ),
        ("coordinate this", "research", "**@review** Inspect the test.", ("member-review",)),
        ("coordinate this", "research", "- @build Test.\n- CC: @review\n- @review did this.", ("member-build",)),
        ("coordinate this", "research", "CC: @build\n2. @review Inspect the test.", ()),
        ("coordinate this", "research", "> - @build Test.\n- @review Inspect the test.", ()),
        ("coordinate this", "research", "```md\n- **@build** Test.\n```", ()),
        ("@build please let everyone know", "build", "@everyone investigate this", ()),
        ("@research hello", "research", "@research alone", ()),
    ],
)
def test_only_an_addressed_task_from_the_designated_host_dispatches(room_db, incoming, speaker, answer, targets):
    store, room = room_db
    rooms._append_user(store, event_id="start", text=incoming)
    context = {"routing": "orchestrator", "lead_member_id": "member-research"}
    events = rooms._events(store)
    turn = policy.plan_next_task(
        room, events, local_profiles=rooms.LOCAL_PROFILES, room_context=context
    ).task
    assert turn.member.handle == speaker
    effects = policy.plan_publication(
        room,
        events,
        turn,
        status="settled",
        result={"text": answer},
        local_profiles=rooms.LOCAL_PROFILES,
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
