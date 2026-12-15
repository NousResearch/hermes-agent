"""A room stays responsive while a member owes a delayed, durable answer."""
import threading
from types import SimpleNamespace

import pytest

from gateway import hosted_room_driver as driver
from gateway.hosted_room_discussion import DiscussionLimits
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService


@pytest.mark.parametrize("finish", ["ready", "stop", "stop_during_poll", "remove", "revoked", "nudge", "bounded"])
def test_settled_room_resumes_only_the_seat_that_owes_a_reply(tmp_path, monkeypatch, finish):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    reviewer = home / "profiles/reviewer"
    reviewer.mkdir(parents=True)
    (reviewer / "config.yaml").write_text("{}\n")
    store = open_persistence(profile_scope(home=home))
    try:
        def connect():
            server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
            service = HostedRoomService(server, store=store, placement="profile")
            if finish == "bounded":
                service.discussion_limits = DiscussionLimits(max_messages=2)
            return service

        service = connect()
        created = service.create_room(room_id="room", name="Room", members=[
            {"member_id": "worker", "profile": "default", "handle": "worker"},
            {"member_id": "reviewer", "profile": "reviewer", "handle": "reviewer"}])
        binding = service.bindings()[0]
        service.send(room_id="room", event_id="q", payload={"text": "Each investigate", "thread_id": "thread"})
        lease = service.runtime._ensure_lease(binding)

        def queued():
            return driver.list_tasks(store, room_id="room", placement="profile", status="queued")

        def complete(message, **result):
            [task] = queued()
            attempt = driver.start_task(store, task["identity"], lease, placement="profile",
                                        expected_cancel_generation=0, clock=service.runtime.clock)
            driver.settle_task(store, attempt, placement="profile", settlement_id="reply:" + task["identity"].task_id,
                               status="settled", result={"text": message, **result}, clock=service.runtime.clock)
            service.prepare_room(binding)
            return task

        ids = ["deleg_1", "deleg_2"]
        parent = complete("I started the checks.", room_followup={"delegation_ids": ids, "ready": False})
        assert queued()[0]["payload"]["target_member_id"] == "reviewer"
        monkeypatch.setattr(service, "_resolve_member_transport",
                            lambda *a, **kw: SimpleNamespace(room_followup_status=lambda **ref: None))
        complete("I finished my own check.")
        assert not queued()
        # Normal retention can clear already-published tasks while a delayed child is still running.
        store.hosted_room_driver.prune_published_terminal_tasks(placement="profile", room_id="room",
                                                                retention_seconds=0, retain=0)
        # A new host process has no callback to the original turn.
        service = connect()
        origin = parent["identity"]
        ref = {"task_id": origin.task_id, "thread_id": origin.thread_id, "turn_id": origin.turn_id,
               "execution_generation": 1, "delegation_ids": ids}

        def ready(**fields):
            assert fields == ref
            if finish == "stop_during_poll":
                service.stop_room("room", cancel_id="concurrent-stop")
            if finish == "revoked":
                raise AuthorityRefusal("permission_denied")
            return True

        def observe(_binding, _task, *, observe_only):
            assert observe_only
            return SimpleNamespace(room_followup_status=ready)

        monkeypatch.setattr(service, "_resolve_member_transport", observe)
        if finish == "stop":
            service.stop_room("room", cancel_id="stop-after-settlement")
        elif finish == "remove":
            (home / "profiles/replacement").mkdir()
            (home / "profiles/replacement/config.yaml").write_text("{}\n")
            service.replace_members(room_id="room", event_id="replace", expected_revision=created["revision"],
                                    members=[created["members"][1], {"member_id": "replacement",
                                             "profile": "replacement", "handle": "replacement"}])
        elif finish == "nudge":
            service.send(room_id="room", event_id="new", payload={"text": "@reviewer next", "thread_id": "thread"})
            complete("New answer")
        service.prepare_room(binding)
        if finish == "bounded":
            assert not queued()
            service.continue_room("room", discussion_event_id="q")
            # A user Continue explicitly grants another ordinary round. Its seats
            # take their turns before the outstanding reply, as on the first round.
            for _ in range(2):
                if queued() and "room_followup" not in queued()[0]["payload"]:
                    complete("PASS")
            service.prepare_room(binding)
        if finish in {"stop", "stop_during_poll", "remove", "revoked"}:
            assert not queued()
            service.prepare_room(binding)
            assert not store.hosted_room_driver.pending_followups(placement="profile", room_id="room")
            return
        [resume] = queued()
        assert resume["identity"].thread_id == "thread"
        assert resume["payload"]["target_member_id"] == "worker"
        assert resume["payload"]["room_followup"] == ref
        complete("Both results verified")
        service.prepare_room(binding)
        assert not queued()
        messages = [e["payload"]["text"] for e in service._events("room") if e["kind"] == "message.member"]
        assert messages == [
            "I started the checks.", "I finished my own check.",
            *(["New answer"] if finish == "nudge" else []), "Both results verified",
        ]
    finally:
        store.close()
