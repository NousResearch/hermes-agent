"""Owner-scoped configuration and durable native Discussion budget contracts."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from gateway import hosted_room_discussion as discussion
from gateway import hosted_room_driver as driver
from tui_gateway.hosted_room_service import HostedRoomService
from persistence_assembly import open_persistence, profile_scope


PROFILES = ("research", "build", "review", "ops", "qa", "docs")
ROOM_ID = "budget-room"


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    """A store handle on the test home, closed at teardown."""
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _service(store, profiles: tuple[str, ...] = PROFILES) -> HostedRoomService:
    server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
    service = HostedRoomService(server, store=store, placement="profile")
    service.local_profiles = lambda: profiles
    return service


def _create(service: HostedRoomService, member_count: int, profiles: tuple[str, ...] = PROFILES) -> None:
    service.create_room(
        room_id=ROOM_ID,
        name="Budget test",
        members=[
            {"member_id": profile, "profile": profile, "handle": profile}
            for profile in profiles[:member_count]
        ],
    )
    service.send(
        room_id=ROOM_ID,
        event_id="kickoff",
        payload={"text": "Discuss.", "thread_id": "thread-1"},
    )


def _settle(
    service: HostedRoomService, index: int, text: str = "@everyone next", profiles: tuple[str, ...] = PROFILES,
) -> None:
    binding = service.bindings()[0]
    queued = driver.list_tasks(service.store, placement=service.placement, room_id=ROOM_ID, status="queued")
    assert len(queued) == 1, f"expected reply {index + 1} to be admitted"
    task = queued[0]
    events = service._events(ROOM_ID)
    # Exercise the same persisted-task reconstruction used after a worker restart.
    assert discussion.reconstruct_task_plan(service._room(ROOM_ID), events, task, local_profiles=profiles).identity == task["identity"]
    lease = driver.acquire_lease(
        service.store, placement=service.placement,
        room_id=ROOM_ID,
        gateway_id=binding.gateway_id,
        authority_epoch=binding.authority_epoch,
        process_generation="budget-test",
        ttl_seconds=30,
        clock=time.time,
    )
    attempt = driver.start_task(
        service.store,
        task["identity"],
        lease, placement=service.placement,
        expected_cancel_generation=0,
        clock=time.time,
    )
    driver.settle_task(
        service.store,
        attempt, placement=service.placement,
        settlement_id=f"reply-{index}",
        status="settled",
        result={"text": text},
        clock=time.time,
    )
    service.prepare_room(binding)


@pytest.mark.parametrize(
    ("member_count", "rounds", "messages", "expected", "reason"),
    [(3, 6, 30, 18, "max_rounds"), (6, 6, 30, 30, "max_messages"),
     (6, 6, 40, 36, "max_rounds"),
     (2, 12, 40, 24, "max_rounds")],
)
def test_owner_config_controls_rounds_shared_messages_and_restart_replay(
    tmp_path, member_count, rounds, messages, expected, reason, store,
):
    (tmp_path / "config.yaml").write_text(
        f"hosted_rooms:\n  discussion:\n    max_rounds: {rounds}\n    max_messages: {messages}\n"
    )
    service = _service(store)
    _create(service, member_count)
    for index in range(expected):
        if index == 12:
            # A reconstructed coordinator must retain the configured budget.
            service = _service(store)
        _settle(service, index)
    events = service._events(ROOM_ID)
    replies = [event for event in events if event["kind"] == "message.member"]
    assert len(replies) == expected
    assert max(event["payload"]["round_index"] for event in replies) == (expected - 1) // member_count
    assert events[-1]["kind"] == "room.activity"
    assert events[-1]["payload"]["reason_code"] == reason
    assert driver.list_tasks(service.store, placement=service.placement, room_id=ROOM_ID, status="queued") == []
    # Repeated prepares must not re-admit or duplicate any publication after the bound.
    service.prepare_room(service.bindings()[0])
    assert service._events(ROOM_ID) == events


def test_lowered_budget_keeps_old_higher_round_history_valid(tmp_path, store):
    config = tmp_path / "config.yaml"
    config.write_text("hosted_rooms:\n  discussion:\n    max_rounds: 6\n    max_messages: 40\n")
    service = _service(store)
    _create(service, 6)
    for index in range(33):
        _settle(service, index)
    # Existing round-5 work remains reconstructable; lowering a ceiling is not log corruption.
    config.write_text("hosted_rooms:\n  discussion:\n    max_rounds: 2\n    max_messages: 5\n")
    service = _service(store)
    _settle(service, 33)
    assert service._events(ROOM_ID)[-1]["payload"]["reason_code"] == "max_messages"
    service.send(
        room_id=ROOM_ID, event_id="next-kickoff",
        payload={"text": "New request.", "thread_id": "thread-2"},
    )
    assert len(driver.list_tasks(service.store, placement=service.placement, room_id=ROOM_ID, status="queued")) == 1


def test_terminal_only_turns_do_not_exhaust_the_checkpoint_before_the_reply_budget(tmp_path, store):
    (tmp_path / "config.yaml").write_text(
        "hosted_rooms:\n  discussion:\n    max_rounds: 6\n    max_messages: 30\n"
    )
    service = _service(store)
    _create(service, 6)
    for index in range(36):
        _settle(service, index, "(pass)" if index % 6 == 0 else "@everyone next")
    events = service._events(ROOM_ID)
    assert sum(event["kind"] == "message.member" for event in events) == 30
    assert sum(event["kind"] == "turn.settled" for event in events) == 36
    assert events[-1]["payload"]["reason_code"] == "max_messages"


def test_stop_still_fences_work_after_the_previous_ten_reply_ceiling(tmp_path, store):
    (tmp_path / "config.yaml").write_text(
        "hosted_rooms:\n  discussion:\n    max_rounds: 6\n    max_messages: 30\n"
    )
    service = _service(store)
    _create(service, 3)
    for index in range(13):
        _settle(service, index)
    assert service.stop_room(ROOM_ID, cancel_id="stop-after-13") == 1
    service.prepare_room(service.bindings()[0])
    assert driver.list_tasks(service.store, placement=service.placement, room_id=ROOM_ID, status="queued") == []
    assert sum(event["kind"] == "message.member" for event in service._events(ROOM_ID)) == 13


def test_owner_settings_do_not_leak_from_a_member_scope_and_defaults_are_unchanged(tmp_path):
    from gateway.run import _profile_runtime_scope

    owner, member = tmp_path / "owner", tmp_path / "member"
    owner.mkdir()
    member.mkdir()
    (member / "config.yaml").write_text(
        "hosted_rooms:\n  discussion:\n    max_rounds: 99\n    max_messages: 999\n"
    )
    with open_persistence(profile_scope(home=owner)) as owner_store:
        with _profile_runtime_scope(member, hydrate_secrets=False):
            service = _service(owner_store)
        assert service.discussion_limits == discussion.DiscussionLimits(max_rounds=3, max_messages=10)
        _create(service, 3)
        for index in range(9):
            _settle(service, index)
        assert service._events(ROOM_ID)[-1]["payload"]["reason_code"] == "max_rounds"


@pytest.mark.parametrize("key", ["max_rounds", "max_messages"])
@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5", "'6'", "null", "[]", "{}"])
def test_an_invalid_limit_keeps_the_defaults_and_names_the_key(tmp_path, caplog, key, value, store):
    """A typo in one budget must not take every room on the store offline."""
    (tmp_path / "config.yaml").write_text(f"hosted_rooms:\n  discussion:\n    {key}: {value}\n")
    with pytest.raises(discussion.DiscussionValidationError, match=f"{key} must be a positive integer"):
        discussion.DiscussionLimits(**{key: yaml_value(value)})
    service = _service(store)
    assert service.discussion_limits == discussion.DiscussionLimits()
    assert f"hosted_rooms.discussion.{key} must be a positive integer" in caplog.text


@pytest.mark.parametrize("section", ["hosted_rooms: []", "hosted_rooms:\n  discussion: []"])
def test_an_invalid_config_section_keeps_the_defaults(tmp_path, caplog, section, store):
    (tmp_path / "config.yaml").write_text(section + "\n")
    assert _service(store).discussion_limits == discussion.DiscussionLimits()
    assert "must be a mapping" in caplog.text


def yaml_value(text):
    return {"0": 0, "-1": -1, "true": True, "1.5": 1.5, "'6'": "6", "null": None, "[]": [], "{}": {}}[text]


# ── hosted_rooms.max_members ──────────────────────────────────────────────────

BIG = tuple(f"bot{i}" for i in range(1, 11))


def _roster(profiles):
    return [{"member_id": p, "profile": p, "handle": p} for p in profiles]


def _big_service(store) -> HostedRoomService:
    service = _service(store)
    service.local_profiles = lambda: BIG
    return service


def test_member_limit_defaults_to_six(tmp_path, store):
    service = _big_service(store)
    assert service.discussion_limits.max_members == discussion.DEFAULT_MAX_MEMBERS == 6
    with pytest.raises(discussion.DiscussionValidationError, match=r"between 2 and 6 entries \(raise hosted_rooms"):
        service.create_room(room_id="big", name="Big", members=_roster(BIG[:7]))


def test_configured_member_limit_seats_more_on_create_and_edit(tmp_path, store):
    (tmp_path / "config.yaml").write_text("hosted_rooms:\n  max_members: 8\n")
    service = _big_service(store)
    created = service.create_room(room_id="big", name="Big", members=_roster(BIG[:7]))
    assert len(created["members"]) == 7
    updated = service.replace_members(room_id="big", event_id="eighth", expected_revision=created["revision"],
                                      members=_roster(BIG[:8]))
    assert [m["member_id"] for m in updated["members"]] == list(BIG[:8])
    with pytest.raises(discussion.DiscussionValidationError, match="between 2 and 8"):
        service.replace_members(room_id="big", event_id="ninth", expected_revision=updated["revision"],
                                members=_roster(BIG[:9]))
    assert service.status("big")["max_members"] == 8


def test_lowered_member_limit_keeps_a_larger_room_working(tmp_path, store):
    config = tmp_path / "config.yaml"
    config.write_text("hosted_rooms:\n  max_members: 8\n")
    _big_service(store).create_room(room_id="big", name="Big", members=_roster(BIG[:8]))
    config.write_text("hosted_rooms:\n  max_members: 3\n")
    service = _big_service(store)
    # The stored eight-member room still reconstructs and accepts new work.
    service.send(room_id="big", event_id="kickoff", payload={"text": "Hello all.", "thread_id": "t"})
    assert driver.list_tasks(service.store, placement=service.placement, room_id="big", status="queued")


@pytest.mark.parametrize("value", ["1", "25", "0", "seven", "true", "null"])
def test_invalid_member_limit_falls_back_to_the_default(tmp_path, store, value):
    (tmp_path / "config.yaml").write_text(f"hosted_rooms:\n  max_members: {value}\n")
    assert _big_service(store).discussion_limits.max_members == discussion.DEFAULT_MAX_MEMBERS


def test_seats_past_the_sixth_survive_restart_reconstruction(tmp_path, store):
    """Turn ids encode the seat; a raised cap must not strand seats 6+ when tasks are replayed."""
    profiles = PROFILES + ("seventh", "eighth")
    (tmp_path / "config.yaml").write_text("hosted_rooms:\n  max_members: 8\n")
    service = _service(store, profiles)
    _create(service, len(profiles), profiles)
    for index in range(len(profiles)):
        _settle(service, index, profiles=profiles)
    replies = [e for e in service._events(ROOM_ID) if e["kind"] == "message.member"]
    assert [e["payload"]["member_index"] for e in replies] == list(range(len(profiles)))
