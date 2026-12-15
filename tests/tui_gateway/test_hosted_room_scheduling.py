"""Exercise room caps and delayed reports through the service and the durable driver."""

from types import SimpleNamespace
import threading

import pytest

from gateway import hosted_room_discussion as policy
from gateway import hosted_room_driver as driver
from gateway import hosted_rooms
from gateway.hosted_room_context import set_room_context
from persistence.gateway.hosted_rooms import EventCursorConflictError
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
        def connect():
            server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
            return HostedRoomService(server, store=store, placement="profile")

        service = connect()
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

        def start(task):
            return driver.start_task(store, task["identity"], lease, placement="profile",
                                     expected_cancel_generation=task["cancel_generation"], clock=service.runtime.clock)

        def settle(attempt, text, **result):
            driver.settle_task(store, attempt, placement="profile", settlement_id=f"finished:{attempt.identity.task_id}",
                               status="settled", result={"text": text, **result}, clock=service.runtime.clock)

        def finish(task, text, **result):
            settle(start(task), text, **result)
            prepare()

        def messages():
            return [e["payload"]["text"] for e in service._events("work") if e["kind"] == "message.member"]

        def expect_room_pause():
            assert any(e["kind"] == "room.activity" and e["payload"]["status"] == "bounded"
                       and e["payload"]["reason_code"] == "max_rounds" for e in service._events("work"))

        def restart():
            nonlocal service, binding
            service = api.service = connect()
            binding = service.bindings()[0]

        api = SimpleNamespace(
            service=service, host_orchestrates=host_orchestrates, send=send, queued=queued,
            prepare=prepare, start=start, settle=settle, finish=finish, lease=lease, restart=restart,
            messages=messages, expect_room_pause=expect_room_pause,
        )
        yield api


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


@pytest.mark.parametrize("state", ["indeterminate", "deferred"])
def test_rename_does_not_readmit_a_batch_waiting_for_recovery(room, state):
    room.host_orchestrates()
    room.send("Compare the two cases.")
    [host] = room.queued()
    room.finish(host, "@west Check case A.\n@east Check case B.")
    seats = {t["payload"]["target_member_id"]: room.start(t) for t in room.queued()}
    room.settle(seats["west"], "Case A looks fine.")
    east = seats["east"]
    store = room.service.store
    repo = store.hosted_room_driver
    driver.mark_attempt_indeterminate(store, east, room.lease, placement="profile", clock=room.service.runtime.clock)
    fence = dict(expected_execution_generation=east.execution_generation, expected_cancel_generation=east.cancel_generation)
    if state == "deferred":
        repo.defer_indeterminate_task(east.identity, room.lease, placement="profile", reason="Peer disconnected.", **fence)
    room.prepare()

    hosted_rooms.rename_room(store, placement="profile", room_id="work", event_id="rename", name="Renamed project")
    for _ in range(2):
        room.prepare()

    assignments = {task["identity"]: task for task in repo.list_tasks(placement="profile", room_id="work")
                   if task["payload"].get("parallel_members")}
    assert set(assignments) == {attempt.identity for attempt in seats.values()}
    assert assignments[east.identity]["status"] == state
    assert assignments[east.identity]["execution_generation"] == east.execution_generation
    assert "Renamed project" not in assignments[east.identity]["payload"]["prompt"]
    assert not room.queued()

    if state == "deferred":
        repo.reopen_deferred_task(east.identity, room.lease, placement="profile", **fence)
    repo.resolve_indeterminate_task(
        east.identity, room.lease, placement="profile", settlement_id="recovered", status="settled",
        result={"text": "Case B is slow."}, **fence,
    )
    room.prepare()
    [aggregate] = room.queued()
    assert aggregate["payload"]["target_member_id"] == "lead"
    assert "Case A looks fine." in aggregate["payload"]["prompt"]
    assert "Case B is slow." in aggregate["payload"]["prompt"]
    room.finish(aggregate, "Both cases checked.")
    room.prepare()
    assert not room.queued()


@pytest.mark.parametrize(("routing", "address", "recipients", "stop_during_publish"), [
    pytest.param("everyone", "Profile done:", {"east"}, False, id="named-peer"),
    pytest.param("orchestrator", "@everyone", {"lead", "east"}, False, id="host-and-named-peer"),
    pytest.param("everyone", "Profile done:", set(), True, id="stop-before-receipt"),
])
def test_report_after_nudge_preserves_peer_routing_across_restart(room, monkeypatch, routing, address, recipients, stop_during_publish):
    report_text = f"{address} the linker is the slow step. @east can you confirm on your machine?"
    if routing == "orchestrator":
        room.host_orchestrates()
    ready = None
    monkeypatch.setattr(room.service, "_resolve_member_transport",
                        lambda *a, **kw: SimpleNamespace(room_followup_status=lambda **ref: ready))
    room.send("@west profile the slow build.")
    [origin] = room.queued()
    room.finish(origin, "Profiling in the background.", room_followup={"delegation_ids": ["deleg_build"], "ready": False})
    room.send("@west any update?", event_id="nudge")
    [nudge] = room.queued()
    room.finish(nudge, "Still running.")
    assert not room.queued()

    ready = True
    room.prepare()
    [report] = room.queued()
    ref = report["payload"]["room_followup"]
    assert (ref["task_id"], ref["thread_id"], ref["turn_id"]) == (
        origin["identity"].task_id, origin["identity"].thread_id, origin["identity"].turn_id,
    )
    room.settle(room.start(report), report_text)
    append = hosted_rooms.append_event

    def pause_before_receipt(store, **kwargs):
        if kwargs["kind"] == "turn.settled" and kwargs["payload"]["task_id"] == report["identity"].task_id:
            raise EventCursorConflictError("room cursor changed after the handoff")
        return append(store, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(hosted_rooms, "append_event", pause_before_receipt)
        room.prepare()
        assert not room.queued()
        assert room.messages().count(report_text) == 1
    if stop_during_publish:
        room.service.stop_room("work", cancel_id="operator-stop")
    room.restart()
    room.prepare()

    observed = []
    for _ in recipients:
        [peer] = room.queued()
        observed.append(peer["payload"]["target_member_id"])
        assert peer["identity"].thread_id == "thread"
        assert "the linker is the slow step" in peer["payload"]["prompt"]
        assert peer["payload"]["source_event_seq"] == nudge["payload"]["source_event_seq"]

        stored_room = room.service._room("work")
        replayed = policy.plan_next_task(
            stored_room, room.service._events("work"), local_profiles=room.service.room_profiles(stored_room),
            room_context={"routing": routing, "lead_member_id": "lead"}, freeze_input_context=True,
        )
        assert replayed.task.identity == peer["identity"]
        room.finish(peer, "Confirmed from " + observed[-1])

    assert set(observed) == recipients
    room.restart()
    for _ in range(2):
        room.prepare()
    assert not room.queued()
    assert room.messages().count(report_text) == 1
    assert {message for message in room.messages() if message.startswith("Confirmed from ")} == {
        "Confirmed from " + recipient for recipient in recipients
    }


def test_nudge_cannot_adopt_a_report_posted_before_it_when_publication_resumes(room, monkeypatch):
    room.send("@west profile the slow build.")
    [origin] = room.queued()
    room.finish(origin, "Profiling in the background.", room_followup={"delegation_ids": ["deleg_build"], "ready": True})
    [report] = room.queued()
    report_text = "Profile done. @east can you confirm on your machine?"
    append = hosted_rooms.append_event

    def pause_after_post(store, **kwargs):
        if kwargs["kind"] == "room.peer_handoff":
            raise EventCursorConflictError("room cursor changed after the post")
        return append(store, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(hosted_rooms, "append_event", pause_after_post)
        room.finish(report, report_text)
    assert room.messages().count(report_text) == 1

    room.restart()
    room.send("@west please use the next build.", event_id="nudge")
    [nudge] = room.queued()
    assert nudge["payload"]["target_member_id"] == "west"
    room.finish(nudge, "Checking the next build.")
    room.prepare()
    assert not room.queued()
    assert room.messages().count(report_text) == 1
