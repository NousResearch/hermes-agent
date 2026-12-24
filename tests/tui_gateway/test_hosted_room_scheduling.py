"""Exercise room caps, host assignments, parallel publication, and delayed reports via the service and driver."""

from types import SimpleNamespace
import threading

import pytest

from gateway import hosted_room_discussion as policy
from gateway import hosted_room_driver as driver
from gateway import hosted_rooms
from gateway.hosted_room_context import set_room_context
from gateway.hosted_room_discussion import DiscussionLimits
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import EventCursorConflictError
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService


def _observe(delegation_ids, ready):
    return lambda **_kw: {"children": [], "room_followup": {"delegation_ids": delegation_ids, "ready": bool(ready())}}


@pytest.fixture
def make_room(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    stores = []

    def create(*, room_id="work", members=None, orchestrator=False, limits=None):
        members = members or [
            {"member_id": "lead", "handle": "lead", "profile": "default"},
            {"member_id": "west", "handle": "west", "profile": "west"},
            {"member_id": "east", "handle": "east", "profile": "east"},
        ]
        for member in members:
            if member["profile"] != "default":
                profile = home / "profiles" / member["profile"]
                profile.mkdir(parents=True, exist_ok=True)
                (profile / "config.yaml").write_text("{}\n")
        store = open_persistence(profile_scope(home=home))
        stores.append(store)

        def connect():
            server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
            svc = HostedRoomService(server, store=store, placement="profile")
            if limits is not None:
                svc.discussion_limits = limits
            return svc

        service = connect()
        created = service.create_room(room_id=room_id, name="Work", members=members)
        binding = service.bindings()[0]
        lease = service.runtime._ensure_lease(binding)

        def host_orchestrates(lead_id="lead"):
            set_room_context(store, placement="profile", room_id=room_id, event_id="settings", purpose="",
                             notes="", routing="orchestrator", lead_member_id=lead_id)

        if orchestrator:
            host_orchestrates()

        def prepare():
            api.service.prepare_room(api.binding)

        def send(text, event_id="request", thread="thread"):
            api.service.send(room_id=room_id, event_id=event_id, payload={"text": text, "thread_id": thread})

        def tasks(status=None):
            return driver.list_tasks(store, room_id=room_id, placement="profile", status=status)

        def queued():
            return tasks("queued")

        def start(task):
            return driver.start_task(store, task["identity"], lease, placement="profile",
                                     expected_cancel_generation=task["cancel_generation"], clock=api.service.runtime.clock)

        def settle(attempt, text=None, *, status="settled", settlement_id=None, **result):
            body = ({} if text is None else {"text": text}) | result
            driver.settle_task(store, attempt, placement="profile",
                               settlement_id=settlement_id or f"finished:{attempt.identity.task_id}",
                               status=status, result=body, clock=api.service.runtime.clock)

        def finish(task, text=None, *, status="settled", **result):
            settle(start(task), text, status=status, **result)
            prepare()

        def messages():
            return [e["payload"]["text"] for e in api.service._events(room_id) if e["kind"] == "message.member"]

        def expect_room_pause():
            assert any(e["kind"] == "room.activity" and e["payload"]["status"] == "bounded"
                       and e["payload"]["reason_code"] == "max_rounds" for e in api.service._events(room_id))

        def restart():
            api.service = connect()
            api.binding = api.service.bindings()[0]

        def mock_observe(fn, *, require_observe_only=False):
            def resolve(_binding, _task, *, observe_only=False):
                if require_observe_only:
                    assert observe_only
                return SimpleNamespace(room_observe=fn)
            monkeypatch.setattr(api.service, "_resolve_member_transport", resolve)

        api = SimpleNamespace(
            home=home, store=store, room_id=room_id, created=created, service=service, binding=binding,
            lease=lease, host_orchestrates=host_orchestrates, prepare=prepare, send=send, tasks=tasks,
            queued=queued, start=start, settle=settle, finish=finish, messages=messages,
            expect_room_pause=expect_room_pause, restart=restart, mock_observe=mock_observe)
        return api

    try:
        yield create
    finally:
        for store in stores:
            store.close()


@pytest.fixture
def room(make_room):
    return make_room()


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
        "Too much for one. @lead can you split the rest?", assignment,
        "Case A looks fine.", "Case B is slow.", "Both cases checked."]
    assert not room.queued()


def test_ordinary_reports_that_pass_still_spend_the_followup_round_budget(room):
    room.send("@west look into the slow build.")
    [first] = room.queued()
    room.finish(first, "Checking in the background.", room_followup={"delegation_ids": ["deleg_0"], "ready": True})
    for round_index in range(1, room.service.discussion_limits.max_rounds):
        [report] = room.queued()
        room.finish(report, "(pass)", room_followup={"delegation_ids": [f"deleg_{round_index}"], "ready": True})
    room.prepare()
    assert not room.queued()
    room.expect_room_pause()
    assert room.messages() == ["Checking in the background."]


def test_queued_seat_survives_another_thread_while_its_sibling_owes_a_report(room):
    room.host_orchestrates()
    room.send("Compare the two cases.")
    [host] = room.queued()
    room.finish(host, "@west Check case A.\n@east Check case B.")
    seats = {t["payload"]["target_member_id"]: t for t in room.queued()}
    ready = False
    room.mock_observe(_observe(["deleg_a"], lambda: ready))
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
    assert aggregate["payload"]["target_member_id"] == "lead" and aggregate["identity"].thread_id == "thread"
    room.finish(aggregate, "Both cases checked.")
    assert room.messages() == [
        "@west Check case A.\n@east Check case B.", "The unrelated answer.",
        "Case A looks fine.", "Case B is slow.", "Both cases checked."]


def test_later_human_message_does_not_drop_the_owed_result_on_the_same_thread(room):
    ready = False
    room.mock_observe(_observe(["deleg_build"], lambda: ready))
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
    assert (report["identity"].thread_id, report["payload"]["target_member_id"],
            report["payload"]["room_followup"]["delegation_ids"]) == ("thread", "west", ["deleg_build"])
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
    repo = room.store.hosted_room_driver
    driver.mark_attempt_indeterminate(room.store, east, room.lease, placement="profile", clock=room.service.runtime.clock)
    fence = dict(expected_execution_generation=east.execution_generation, expected_cancel_generation=east.cancel_generation)
    if state == "deferred":
        repo.defer_indeterminate_task(east.identity, room.lease, placement="profile", reason="Peer disconnected.", **fence)
    room.prepare()

    hosted_rooms.rename_room(room.store, placement="profile", room_id="work", event_id="rename", name="Renamed project")
    for _ in range(2):
        room.prepare()

    assignments = {t["identity"]: t for t in repo.list_tasks(placement="profile", room_id="work")
                   if t["payload"].get("parallel_members")}
    assert set(assignments) == {attempt.identity for attempt in seats.values()}
    assert assignments[east.identity]["status"] == state
    assert assignments[east.identity]["execution_generation"] == east.execution_generation
    assert "Renamed project" not in assignments[east.identity]["payload"]["prompt"] and not room.queued()

    if state == "deferred":
        repo.reopen_deferred_task(east.identity, room.lease, placement="profile", **fence)
    repo.resolve_indeterminate_task(east.identity, room.lease, placement="profile", settlement_id="recovered",
                                    status="settled", result={"text": "Case B is slow."}, **fence)
    room.prepare()
    [aggregate] = room.queued()
    assert aggregate["payload"]["target_member_id"] == "lead"
    assert "Case A looks fine." in aggregate["payload"]["prompt"] and "Case B is slow." in aggregate["payload"]["prompt"]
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
    ready = False
    room.mock_observe(_observe(["deleg_build"], lambda: ready))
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
        origin["identity"].task_id, origin["identity"].thread_id, origin["identity"].turn_id)
    room.settle(room.start(report), report_text)
    append = hosted_rooms.append_event

    def pause_before_receipt(store, **kwargs):
        if kwargs["kind"] == "turn.settled" and kwargs["payload"]["task_id"] == report["identity"].task_id:
            raise EventCursorConflictError("room cursor changed after the handoff")
        return append(store, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(hosted_rooms, "append_event", pause_before_receipt)
        room.prepare()
        assert not room.queued() and room.messages().count(report_text) == 1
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
            room_context={"routing": routing, "lead_member_id": "lead"}, freeze_input_context=True)
        assert replayed.task.identity == peer["identity"]
        room.finish(peer, "Confirmed from " + observed[-1])

    assert set(observed) == recipients
    room.restart()
    for _ in range(2):
        room.prepare()
    assert not room.queued() and room.messages().count(report_text) == 1
    assert {m for m in room.messages() if m.startswith("Confirmed from ")} == {"Confirmed from " + r for r in recipients}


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
    assert not room.queued() and room.messages().count(report_text) == 1


def _check_paragraphs_batch(room, host, peers):
    # Each paragraph is a separate assignment; only the opening block addresses workers.
    assignment = (
        "@member-west — **Search:** Compare the two `search` cases.\n\n"
        "@member-east — **Preview:** Inspect the `preview` results.\n\n"
        "@member-north — **Export:** Review the `export` timings.\n\n"
        "Work independently on the same inputs.\n\nReport the outcome once.")
    room.finish(host, assignment)
    room.restart()
    room.prepare()
    controls = [e for e in room.service._events("r") if e["kind"] == "room.host_assignment"]
    assert [c["payload"]["member_ids"] for c in controls] == [list(peers)]
    batch = room.queued()
    assert sorted(t["payload"]["target_member_id"] for t in batch) == sorted(peers)
    assert all(t["payload"]["host_assignment"] == {"seq": controls[0]["seq"], "phase": "member"} for t in batch)
    attempts = [(t["payload"]["target_member_id"], room.start(t)) for t in batch]
    for seat, attempt in reversed(attempts):
        room.settle(attempt, seat + " finished @everyone")
        room.prepare()
    [aggregate] = room.queued()
    assert aggregate["payload"]["target_member_id"] == "lead"
    assert all(seat + " finished" in aggregate["payload"]["prompt"] for seat in peers)
    room.finish(aggregate, "Results received.\n\n@member-west finished first.")
    assert not room.queued()


def _check_mixed_recipients_batch(room, host):
    room.finish(host, "@east check the hosting environment.")
    [east] = room.queued()
    assert east["payload"]["target_member_id"] == "east"
    room.finish(east, "Environment healthy. @everyone")
    [aggregate] = room.queued()
    assert aggregate["payload"]["target_member_id"] == "lead"
    room.finish(aggregate, "The check is complete.")
    [west] = room.queued()
    assert west["payload"]["target_member_id"] == "west"
    room.finish(west, "Both cases are equal.")
    assert not room.queued()


def _check_child_reports_pair(room, first):
    ready = False
    room.mock_observe(_observe(["deleg_worker"], lambda: ready))
    room.settle(first["west"], "Working in background",
                room_followup={"delegation_ids": ["deleg_worker"], "ready": False})
    room.prepare()
    # East is idle, even though its first answer is still behind the host's publication barrier.
    room.send("@east check this other request.", event_id="other", thread="other-thread")
    [other] = room.queued()
    assert other["identity"].thread_id == "other-thread" and other["payload"]["target_member_id"] == "east"
    room.finish(other, "Other request completed.")
    ready = True
    room.prepare()
    [worker] = room.queued()
    assert worker["payload"]["target_member_id"] == "west" and "room_followup" in worker["payload"]
    assert "East evidence @west" not in room.messages()
    room.finish(worker, "West evidence @everyone")


@pytest.mark.parametrize("scenario", ["repeat", "child_reports", "stop", "superseded", "mixed_recipients", "continue", "paragraphs"])
def test_designated_host_collects_final_public_outcomes_once_for_each_batch(make_room, scenario):
    peers = ("west", "east", "north") if scenario == "paragraphs" else ("west", "east")
    limits = (DiscussionLimits(max_rounds=8, max_messages=20) if scenario == "repeat"
              else DiscussionLimits(max_rounds=2) if scenario == "continue" else None)
    members = [{"member_id": "lead", "handle": "lead", "profile": "default"}, *(
        {"member_id": n, "handle": "member-" + n if scenario == "paragraphs" else n, "profile": n} for n in peers)]
    room = make_room(room_id="r", members=members, orchestrator=True, limits=limits)
    request = "@lead and @west compare two cases." if scenario == "mixed_recipients" else "Compare the two cases."
    room.send(request)

    def open_pair():
        batch = room.queued()
        assert {t["payload"]["target_member_id"] for t in batch} == {"west", "east"}
        return {t["payload"]["target_member_id"]: room.start(t) for t in batch}

    [host] = room.queued()
    if scenario == "paragraphs":
        return _check_paragraphs_batch(room, host, peers)
    if scenario == "mixed_recipients":
        return _check_mixed_recipients_batch(room, host)
    if scenario == "child_reports":
        room.finish(host, "Checking prerequisites.", room_followup={"delegation_ids": ["deleg_prep"], "ready": True})
        [host] = room.queued()
        assert "room_followup" in host["payload"]
    room.finish(host, "@west, @east compare the two cases independently.")
    if scenario == "continue":
        assert not room.queued()
        room.service.continue_room("r", discussion_event_id="request")
    first = open_pair()
    room.settle(first["east"], "East evidence @west")
    room.prepare()
    assert not room.queued() and "East evidence @west" not in room.messages()
    if scenario == "child_reports":
        _check_child_reports_pair(room, first)
    else:
        room.settle(first["west"], status="failed", error="West fixture unavailable")
        room.prepare()
    room.restart()
    for _ in range(3):
        room.prepare()
    [lead] = room.queued()
    assert lead["payload"]["target_member_id"] == "lead" and "East evidence @west" in lead["payload"]["prompt"]
    if scenario == "child_reports":
        assert ("West evidence @everyone" in lead["payload"]["prompt"]
                and "Working in background" not in lead["payload"]["prompt"]
                and "Other request completed." not in lead["payload"]["prompt"])
        room.finish(lead, "All results received.")
        assert not room.queued() and room.messages().count("All results received.") == 1
        return
    assert "West fixture unavailable" in lead["payload"]["prompt"]
    if scenario == "continue":
        room.finish(lead, "Reports received after resuming.")
        assert not room.queued()
        return
    if scenario in ("stop", "superseded"):
        if scenario == "stop":
            room.service.stop_room("r", cancel_id="user-stop")
        else:
            room.send("New direction.", event_id="new-request")
        room.prepare()
        assert driver.get_task(room.store, lead["identity"], placement="profile")["status"] == "cancelled"
        assert not any(t["payload"].get("host_assignment") for t in room.queued())
        return
    room.finish(lead, "The two reports differ.\n\nThe inputs match.\n\n@west and @east, please confirm your versions.")
    second = open_pair()
    room.settle(second["west"], "West verified.\n\n@east, please confirm your version.")
    room.prepare()
    assert not room.queued()
    room.settle(second["east"], "East verified")
    room.prepare()
    [lead] = room.queued()
    prompt = lead["payload"]["prompt"]
    assert lead["payload"]["target_member_id"] == "lead" and "West verified" in prompt and "East verified" in prompt
    assert "West fixture unavailable" not in prompt
    room.finish(lead, "Both are verified.")
    for _ in range(3):
        room.prepare()
    assert not room.queued() and room.messages().count("Both are verified.") == 1


@pytest.mark.parametrize("finish", ["reports", "superseded", "stop", "unavailable", "continue", "failure"])
def test_independent_assignments_publish_once_in_roster_order_across_report_chains(make_room, finish):
    room = make_room(room_id="r", orchestrator=True, members=[
        {"member_id": "lead", "profile": "default", "handle": "lead"},
        {"member_id": "a", "profile": "first", "handle": "a"},
        {"member_id": "b", "profile": "second", "handle": "b"}])
    room.send("Investigate both cases", event_id="q")

    def visible():
        return [e["payload"]["text"] for e in room.service._events("r")
                if e["kind"] == "message.member" and e["payload"].get("discussion_event_id") == "q"
                and e["payload"].get("member_id") in {"a", "b"}]

    [host] = room.queued()
    room.finish(host, "@a investigate case A.\n@b investigate case B.")
    assigned = {t["payload"]["target_member_id"]: t for t in room.queued()}
    # Start both seats before settling the later one. Completion order is deliberately reversed.
    attempts = [room.start(assigned["a"]), room.start(assigned["b"])]
    room.settle(attempts[1], "B final @a", settlement_id="b")
    room.prepare()
    assert visible() == []
    if finish in ("superseded", "stop"):
        room.send("Start over", event_id="next") if finish == "superseded" else room.service.stop_room("r", cancel_id="stop")
        room.prepare()
        assert visible() == []
        return
    if finish == "failure":
        room.settle(attempts[0], status="failed", settlement_id="a", error="member unavailable")
        room.prepare()
        assert visible() == ["B final @a"]
        assert any(e["kind"] == "turn.failed" and e["payload"]["member_id"] == "a" for e in room.service._events("r"))
        return
    room.settle(attempts[0], "Starting child - never final", settlement_id="a",
                room_followup={"ready": finish != "unavailable", "delegation_ids": ["deleg-a"]})
    room.restart()  # restart immediately after capturing the durable receipt
    if finish == "unavailable":
        room.mock_observe(lambda **_kw: None)
        room.prepare()
        room.prepare()
        assert visible() == ["B final @a"]
        assert any(e["kind"] == "turn.failed" and e["payload"]["member_id"] == "a" for e in room.service._events("r"))
        return
    room.prepare()
    assert visible() == []
    [report] = room.queued()
    room.finish(report, "Starting another child - never final",
                room_followup={"ready": True, "delegation_ids": ["deleg-b"]})
    if finish == "continue":
        for round_index in range(2, room.service.discussion_limits.max_rounds):
            [report] = room.queued()
            room.finish(report, "A child is still running.",
                        room_followup={"ready": True, "delegation_ids": [f"deleg-{round_index}"]})
        assert not room.queued() and not visible()
        room.service.continue_room("r", discussion_event_id="q")
    [last] = room.queued()
    assert last["payload"]["room_followup"]["task_id"] == report["identity"].task_id and not visible()
    room.finish(last, "A final @b")
    [collect] = room.queued()
    assert collect["payload"]["target_member_id"] == "lead"
    room.finish(collect, "Both cases investigated.")
    for _ in range(2):
        room.prepare()
    assert visible() == ["A final @b", "B final @a"] and not room.queued()
    # Even the last publisher has not read its peers' concurrent results. Both replay and the
    # durable projection must leave A's response available to B's next ordinary turn.
    events = room.service._events("r")
    my_reply = next(e["seq"] for e in events if e["kind"] == "message.member" and e["payload"]["member_id"] == "a")
    marks = policy.derive_member_watermarks(
        room.service._room("r"), events, local_profiles=room.service.room_profiles(room.service._room("r")))
    assert marks[("thread", "b")] < my_reply
    room.send("@b Compare the results", event_id="discuss")
    [ordinary] = room.queued()
    assert "A final @b" in ordinary["payload"]["prompt"]


@pytest.mark.parametrize("finish", ["ready", "stop", "stop_during_poll", "remove", "revoked", "nudge", "bounded"])
def test_settled_room_resumes_only_the_seat_that_owes_a_reply(make_room, finish):
    room = make_room(room_id="room", limits=DiscussionLimits(max_messages=2) if finish == "bounded" else None, members=[
        {"member_id": "worker", "profile": "default", "handle": "worker"},
        {"member_id": "reviewer", "profile": "reviewer", "handle": "reviewer"}])
    room.send("Each investigate", event_id="q")
    ids = ["deleg_1", "deleg_2"]
    [parent] = room.queued()
    room.finish(parent, "I started the checks.", room_followup={"delegation_ids": ids, "ready": False})
    assert room.queued()[0]["payload"]["target_member_id"] == "reviewer"
    room.mock_observe(_observe(ids, lambda: False))
    [reviewer] = room.queued()
    room.finish(reviewer, "I finished my own check.")
    assert not room.queued()
    # Normal retention can clear already-published tasks while a delayed child is still running.
    room.store.hosted_room_driver.prune_published_terminal_tasks(
        placement="profile", room_id="room", retention_seconds=0, retain=0)
    # A new host process has no callback to the original turn.
    room.restart()
    origin = parent["identity"]
    query = {"task_id": origin.task_id, "thread_id": origin.thread_id, "turn_id": origin.turn_id, "execution_generation": 1}

    def observe_ready(**fields):
        assert fields == query
        if finish == "stop_during_poll":
            room.service.stop_room("room", cancel_id="concurrent-stop")
        if finish == "revoked":
            raise AuthorityRefusal("permission_denied")
        return {"children": [], "room_followup": {"delegation_ids": ids, "ready": True}}

    room.mock_observe(observe_ready, require_observe_only=True)
    if finish == "stop":
        room.service.stop_room("room", cancel_id="stop-after-settlement")
    elif finish == "remove":
        rep = room.home / "profiles/replacement"
        rep.mkdir()
        (rep / "config.yaml").write_text("{}\n")
        room.service.replace_members(
            room_id="room", event_id="replace", expected_revision=room.created["revision"],
            members=[room.created["members"][1], {"member_id": "replacement", "profile": "replacement", "handle": "replacement"}])
    elif finish == "nudge":
        room.send("@reviewer next", event_id="new")
        [nudge] = room.queued()
        room.finish(nudge, "New answer")
    room.prepare()
    if finish == "bounded":
        assert not room.queued()
        room.service.continue_room("room", discussion_event_id="q")
        # A user Continue explicitly grants another ordinary round. Its seats
        # take their turns before the outstanding reply, as on the first round.
        for _ in range(2):
            if room.queued() and "room_followup" not in room.queued()[0]["payload"]:
                room.finish(room.queued()[0], "PASS")
        room.prepare()
    if finish in {"stop", "stop_during_poll", "remove", "revoked"}:
        assert not room.queued()
        room.prepare()
        assert not room.store.hosted_room_driver.pending_followups(placement="profile", room_id="room")
        return
    [resume] = room.queued()
    assert (resume["identity"].thread_id, resume["payload"]["target_member_id"],
            resume["payload"]["room_followup"]) == ("thread", "worker", {**query, "delegation_ids": ids})
    room.finish(resume, "Both results verified")
    room.prepare()
    assert not room.queued()
    assert room.messages() == [
        "I started the checks.", "I finished my own check.",
        *(["New answer"] if finish == "nudge" else []), "Both results verified"]
