"""The user's command owns the membership and the shared input cutoff."""
from gateway import hosted_room_discussion as policy
from tests.gateway.test_hosted_room_discussion import (
    LOCAL_PROFILES, _append_publication, _append_user, _events, room_db as _room_db, store_fixture,
)

room_db = _room_db


def test_independent_assignment_ignores_member_mentions_and_finishes_after_selected_reports(room_db):
    store, room = room_db
    _append_user(store, event_id="batch", text="/parallel @research @build check your own box")

    def plan():
        return policy.plan_next_task(room, _events(store), local_profiles=LOCAL_PROFILES)

    first = plan()
    assert [p.member.handle for p in first.tasks] == ["research", "build"]
    a, b = first.tasks
    assert a.payload["input_context"] == b.payload["input_context"]
    def publish(task, result, status="settled"):
        _append_publication(store, policy.plan_publication(room, _events(store), task,
            status=status, result=result, local_profiles=LOCAL_PROFILES))
    publish(b, {"text": "independent result @review can you investigate?"})
    [remaining] = plan().tasks
    assert remaining.identity == a.identity and "independent result" not in remaining.payload["prompt"]
    publish(a, {"error": "local gate failed"}, "failed")
    assert plan().status == "settled"
