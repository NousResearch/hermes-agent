"""A room only resumes from a newly committed, explicitly addressed public report."""

from dataclasses import replace

import pytest

from gateway import hosted_room_discussion as policy
from gateway import hosted_rooms
from gateway.hosted_room_handoffs import followup_plan
from gateway.hosted_room_policy_checkpoint import HostedRoomPolicyCheckpoint
from tests.gateway.test_hosted_room_discussion import (
    GATEWAY_ID,
    LOCAL_PROFILES,
    ROOM_ID,
    _append_activity,
    _append_publication,
    _append_user,
    _events,
    _next_task,
    _settle_next,
    room_db as _room_db,
    store_fixture,
)

room_db = _room_db


def _report(room, source, parent):
    return followup_plan(
        room,
        source,
        {
            "identity": parent.identity,
            "payload": parent.payload,
            "execution_generation": 1,
            "result": {"room_followup": {"delegation_ids": ["child"]}},
        },
        local_profiles=LOCAL_PROFILES,
    )


def _pub(room, db, plan, text):
    return policy.plan_publication(
        room,
        _events(db),
        plan,
        status="settled",
        result={"text": text},
        local_profiles=LOCAL_PROFILES,
    )


def _append(db, event):
    return hosted_rooms.append_event(db, placement="profile", **event.append_kwargs(ROOM_ID))


@pytest.mark.parametrize("mode", ["late", "legacy", "plain", "bounded", "stop", "superseded"])
def test_only_a_committed_unread_addressed_report_reopens_the_latest_ordinary_source(room_db, mode):
    db, room = room_db
    source = _append_user(db, event_id="original", text="@research and @build do separate checks")
    first = _settle_next(room, db, text="Child dispatched.")
    second = _settle_next(room, db, text="My child is also running.")
    assert {first.member.profile, second.member.profile} == {"research", "build"}
    _append_activity(
        db,
        event_id="original-settlement",
        discussion_event_id="original",
        thread_id="thread-1",
    )
    cache = HostedRoomPolicyCheckpoint(db, placement="profile")

    def snapshot():
        return cache.snapshot(room_id=ROOM_ID, latest_seq=_events(db)[-1]["seq"])

    assert not snapshot().events

    def decision():
        evs = _events(db)
        projected = snapshot()
        return (
            policy.plan_next_task(room, evs, local_profiles=LOCAL_PROFILES),
            policy.plan_next_task(
                room,
                projected.events,
                local_profiles=LOCAL_PROFILES,
                initial_watermarks=projected.watermarks,
            ),
        )

    def respond(report, text):
        return _pub(room, db, _report(room, source, report), text)

    text = "Done." if mode == "plain" else "@build: Please check the finished report."
    out = respond(first, text)
    if mode == "bounded":
        hosted_rooms.append_event(
            db,
            placement="profile",
            room_id=ROOM_ID,
            kind="room.activity",
            event_id="paused",
            actor={"kind": "gateway", "id": GATEWAY_ID},
            authority_gateway_id=GATEWAY_ID,
            authority_epoch=1,
            payload={
                "status": "bounded",
                "reason_code": "max_rounds",
                "thread_id": "thread-1",
                "discussion_event_id": "original",
            },
        )
    elif mode == "stop":
        hosted_rooms.append_event(
            db,
            placement="profile",
            room_id=ROOM_ID,
            kind="room.stop_requested",
            event_id="stopped",
            actor={"kind": "gateway", "id": GATEWAY_ID},
            authority_gateway_id=GATEWAY_ID,
            authority_epoch=1,
            payload={"cancel_id": "stop"},
        )
    elif mode == "superseded":
        _append_user(db, event_id="new-user", text="@review New request")
    for e in out.events[:-1]:
        if mode != "legacy" or e.kind != "room.peer_handoff":
            _append(db, e)
    assert all(d.reason != "peer_handoff" for d in decision())
    _append(db, out.events[-1])
    if mode != "late":
        assert all(d.reason != "peer_handoff" for d in decision())
        return
    # A separate result from the recipient, published later, has read only its original user
    # message. Both complete replay and the compacted checkpoint must still owe the peer turn.
    _append_publication(db, respond(second, "My earlier child finished too."))
    full, projected = decision()
    assert full.reason == projected.reason == "peer_handoff"
    assert full.task.identity == projected.task.identity and full.task.member.profile == "build"
    restored = policy.reconstruct_task_plan(
        room,
        _events(db),
        {"identity": full.task.identity, "payload": full.task.payload},
        local_profiles=LOCAL_PROFILES,
    )
    assert restored.identity == full.task.identity
    [tagged] = full.task.payload["peer_handoff_seqs"]
    assert tagged in full.task.payload["input_context"]["event_seqs"]
    assert text in full.task.payload["prompt"]
    acknowledged = _pub(room, db, full.task, "(pass)")
    for event in acknowledged.events[:-1]:
        _append(db, event)
    assert all(d.reason == "peer_handoff" for d in decision())
    _append(db, acknowledged.events[-1])
    assert all(d.status == "settled" for d in decision())


def test_exact_punctuated_handle_wins_over_sentence_punctuation(room_db):
    _, room = room_db
    parsed = policy.validate_room(room, local_profiles=LOCAL_PROFILES)
    specialized = replace(parsed.members[2], handle="build:")
    assert policy.resolve_mentions(["@build:"], (*parsed.members[:2], specialized), default_all=False) == (
        specialized,
    )
    assert policy.resolve_mentions(["@build:"], parsed.members, default_all=False) == (parsed.members[1],)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("@everyone: the new base landed", "review"),
        ("@all status", "review"),
        ("@build: use this base", "build"),
    ],
)
def test_orchestrator_handles_broadcasts_but_named_peers_still_receive_active_and_late_handoffs(
    room_db, text, expected
):
    db, room = room_db
    context = {"routing": "orchestrator", "lead_member_id": "member-review"}
    src = _append_user(db, event_id="source", text="@research Check this")
    initial = _next_task(room, db)

    def plan():
        return policy.plan_next_task(room, _events(db), local_profiles=LOCAL_PROFILES, room_context=context)

    before = _events(db)
    regular = _pub(room, db, initial, text)
    active = before + [
        dict(**e.append_kwargs(ROOM_ID), seq=before[-1]["seq"] + i) for i, e in enumerate(regular.events, 1)
    ]
    assert (
        policy.plan_next_task(room, active, local_profiles=LOCAL_PROFILES, room_context=context).task.member.profile
        == expected
    )
    _append_publication(db, _pub(room, db, initial, "Checking."))
    _append_activity(db, event_id="close", discussion_event_id="source", thread_id="thread-1")
    result = policy.plan_publication(
        room,
        _events(db),
        _report(room, src, initial),
        status="settled",
        result={"text": text},
        local_profiles=LOCAL_PROFILES,
        room_context=context,
    )
    _append_publication(db, result)
    assert plan().task.member.profile == expected


def test_member_broadcast_keeps_its_explicit_peer_address(room_db):
    db, room = room_db
    context = {"routing": "orchestrator", "lead_member_id": "member-review"}
    source = _append_user(db, event_id="source", text="@research Check this")
    initial = _settle_next(room, db, text="Checking.")
    _append_activity(db, event_id="close", discussion_event_id="source", thread_id="thread-1")
    events = _events(db)
    report = policy.plan_publication(
        room, events, _report(room, source, initial), status="settled",
        result={"text": "@everyone done. @build please double-check."},
        local_profiles=LOCAL_PROFILES, room_context=context,
    )
    _append_publication(db, report)
    observed = set()
    for _ in ("build", "review"):
        decision = policy.plan_next_task(room, _events(db), local_profiles=LOCAL_PROFILES, room_context=context)
        assert decision.reason == "peer_handoff"
        observed.add(decision.task.member.profile)
        _append_publication(db, _pub(room, db, decision.task, "(pass)"))
    assert observed == {"build", "review"}


def test_late_mentions_coalesce_with_a_bounded_round_and_continue_without_replaying_acknowledged_inputs(room_db):
    db, room = room_db
    src = _append_user(db, event_id="source", text="@research @build Check this")
    first = _settle_next(room, db, text="Checking.")
    second = _settle_next(room, db, text="Me too.")
    _append_activity(db, event_id="closed", discussion_event_id="source", thread_id="thread-1")
    for member, text in [(first, "@review: question one"), (second, "@review: question two")]:
        _append_publication(db, _pub(room, db, _report(room, src, member), text))
    limits = policy.DiscussionLimits(max_rounds=1, max_messages=10)

    def decision():
        return policy.plan_next_task(room, _events(db), local_profiles=LOCAL_PROFILES, limits=limits)

    assert decision().status == "bounded"

    def control(kind, event_id, **fields):
        hosted_rooms.append_event(
            db,
            placement="profile",
            room_id=ROOM_ID,
            kind=kind,
            event_id=event_id,
            actor={"kind": "gateway", "id": GATEWAY_ID},
            authority_gateway_id=GATEWAY_ID,
            authority_epoch=1,
            payload={"thread_id": "thread-1", "discussion_event_id": "source", **fields},
        )

    control("room.activity", "bounded", status="bounded", reason_code="max_rounds")
    assert decision().status == "idle"
    control("room.continued", "resume", grant=1)
    assigned = decision().task
    assert assigned.member.profile == "review" and len(assigned.payload["peer_handoff_seqs"]) == 2
    assert "question one" in assigned.payload["prompt"] and "question two" in assigned.payload["prompt"]
    _append_publication(db, _pub(room, db, assigned, "(pass)"))
    assert decision().status == "settled"
    control("room.activity", "reclosed", status="settled", reason_code="silent_round")
    assert decision().status == "idle"
