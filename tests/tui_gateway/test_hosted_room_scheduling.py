"""Exercise room caps and delayed reports through the service and the durable driver."""

from types import SimpleNamespace
import threading

import pytest

from gateway import hosted_room_driver as driver
from gateway.hosted_room_context import set_room_context
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService


@pytest.fixture
def room(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    for name in ("west", "east"):
        profile = home / "profiles" / name
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("{}\n")
    with open_persistence(profile_scope(home=home)) as store:
        server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
        service = HostedRoomService(server, store=store, placement="profile")
        service.create_room(room_id="work", name="Work", members=[
            {"member_id": "lead", "handle": "lead", "profile": "default"},
            {"member_id": "west", "handle": "west", "profile": "west"},
            {"member_id": "east", "handle": "east", "profile": "east"},
        ])
        binding = service.bindings()[0]
        lease = service.runtime._ensure_lease(binding)

        def host_orchestrates():
            set_room_context(store, placement="profile", room_id="work", event_id="settings", purpose="",
                             notes="", routing="orchestrator", lead_member_id="lead")

        def prepare():
            service.prepare_room(binding)

        def send(text, event_id="request", thread="thread"):
            service.send(room_id="work", event_id=event_id, payload={"text": text, "thread_id": thread})

        def queued():
            return driver.list_tasks(store, room_id="work", placement="profile", status="queued")

        def finish(task, text, **result):
            identity = task["identity"]
            attempt = driver.start_task(store, identity, lease, placement="profile",
                                        expected_cancel_generation=task["cancel_generation"], clock=service.runtime.clock)
            driver.settle_task(store, attempt, placement="profile", settlement_id=f"finished:{identity.task_id}",
                               status="settled", result={"text": text, **result}, clock=service.runtime.clock)
            prepare()

        def messages():
            return [e["payload"]["text"] for e in service._events("work") if e["kind"] == "message.member"]

        def expect_room_pause():
            assert any(e["kind"] == "room.activity" and e["payload"]["status"] == "bounded"
                       and e["payload"]["reason_code"] == "max_rounds" for e in service._events("work"))

        yield SimpleNamespace(
            service=service, host_orchestrates=host_orchestrates, send=send, queued=queued,
            prepare=prepare, finish=finish, messages=messages, expect_room_pause=expect_room_pause,
        )


def test_host_pauses_before_dispatch_if_no_round_remains_to_collect_results(room):
    room.host_orchestrates()
    room.send("@west look at case A.")
    [west] = room.queued()
    assert west["payload"]["target_member_id"] == "west"
    room.finish(west, "Too much for one. @lead can you split the rest?")
    [host] = room.queued()
    assert host["payload"]["target_member_id"] == "lead"
    assignment = "@west Check case A.\n@east Check case B."
    room.finish(host, assignment)

    assert not room.queued()
    room.expect_room_pause()

    room.service.continue_room("work", discussion_event_id="request")
    seats = room.queued()
    assert {t["payload"]["target_member_id"] for t in seats} == {"west", "east"}
    room.finish(seats[0], "Case A looks fine.")
    room.finish(seats[1], "Case B is slow.")
    [report] = room.queued()
    assert report["payload"]["target_member_id"] == "lead"
    room.finish(report, "Both cases checked.")
    room.prepare()
    assert room.messages() == [
        "Too much for one. @lead can you split the rest?",
        assignment,
        "Case A looks fine.",
        "Case B is slow.",
        "Both cases checked.",
    ]
    assert not room.queued()


def test_ordinary_reports_that_pass_still_spend_the_followup_round_budget(room):
    room.send("@west look into the slow build.")
    [first] = room.queued()
    room.finish(first, "Checking in the background.", room_followup={"delegation_ids": ["deleg_0"], "ready": True})
    budget = room.service.discussion_limits.max_rounds
    for round_index in range(1, budget):
        [report] = room.queued()
        room.finish(report, "(pass)", room_followup={"delegation_ids": [f"deleg_{round_index}"], "ready": True})

    room.prepare()
    assert not room.queued()
    room.expect_room_pause()
    assert room.messages() == ["Checking in the background."]


def test_queued_seat_survives_another_thread_while_its_sibling_owes_a_report(room, monkeypatch):
    room.host_orchestrates()
    room.send("Compare the two cases.")
    [host] = room.queued()
    room.finish(host, "@west Check case A.\n@east Check case B.")
    seats = {t["payload"]["target_member_id"]: t for t in room.queued()}
    ready = False
    monkeypatch.setattr(room.service, "_resolve_member_transport",
                        lambda *a, **kw: SimpleNamespace(room_followup_status=lambda **ref: True if ready else None))
    room.finish(seats["west"], "Working in background.", room_followup={"delegation_ids": ["deleg_a"], "ready": False})
    [east] = room.queued()
    assert east["identity"] == seats["east"]["identity"]

    room.send("@lead unrelated question.", event_id="other", thread="other-thread")
    room.prepare()
    assert east["identity"] in {t["identity"] for t in room.queued()}
    room.finish(east, "Case B is slow.")
    assert "Case B is slow." not in room.messages()
    [other] = room.queued()
    assert other["identity"].thread_id == "other-thread"
    room.finish(other, "The unrelated answer.")

    ready = True
    room.prepare()
    [report] = room.queued()
    assert report["payload"]["target_member_id"] == "west"
    room.finish(report, "Case A looks fine.")
    [aggregate] = room.queued()
    assert aggregate["payload"]["target_member_id"] == "lead"
    assert aggregate["identity"].thread_id == "thread"
    room.finish(aggregate, "Both cases checked.")
    assert room.messages() == [
        "@west Check case A.\n@east Check case B.",
        "The unrelated answer.",
        "Case A looks fine.",
        "Case B is slow.",
        "Both cases checked.",
    ]


def test_later_human_message_does_not_drop_the_owed_result_on_the_same_thread(room, monkeypatch):
    ready = False
    monkeypatch.setattr(room.service, "_resolve_member_transport",
                        lambda *a, **kw: SimpleNamespace(room_followup_status=lambda **ref: True if ready else None))
    room.send("@west profile the slow build.")
    [first] = room.queued()
    room.finish(first, "Profiling in the background.", room_followup={"delegation_ids": ["deleg_build"], "ready": False})
    assert not room.queued()

    room.send("@west any update?", event_id="nudge")
    [nudge] = room.queued()
    assert "room_followup" not in nudge["payload"]
    room.finish(nudge, "Still running.")
    assert not room.queued()

    ready = True
    room.prepare()
    [report] = room.queued()
    assert report["identity"].thread_id == "thread"
    assert report["payload"]["target_member_id"] == "west"
    assert report["payload"]["room_followup"]["delegation_ids"] == ["deleg_build"]
    room.finish(report, "The compiler was the bottleneck.")
    room.prepare()
    assert not room.queued()
    assert room.messages() == ["Profiling in the background.", "Still running.", "The compiler was the bottleneck."]
