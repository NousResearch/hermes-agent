"""Only the final result of each independent seat appears, after the whole cohort finishes."""

import threading
from types import SimpleNamespace

import pytest

from gateway import hosted_room_driver as driver
from gateway.hosted_room_discussion import DiscussionLimits
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService


@pytest.mark.parametrize(
    "finish", ["reports", "superseded", "stop", "unavailable", "continue", "failure"]
)
def test_independent_assignments_publish_once_in_roster_order_across_report_chains(
    tmp_path, monkeypatch, finish
):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    second = home / "profiles" / "second"
    second.mkdir(parents=True)
    (second / "config.yaml").write_text("{}\n")
    with open_persistence(profile_scope(home=home)) as store:

        def connect():
            server = SimpleNamespace(
                _methods={}, _sessions={}, _sessions_lock=threading.Lock()
            )
            service = HostedRoomService(server, store=store, placement="profile")
            if finish == "continue":
                service.discussion_limits = DiscussionLimits(max_rounds=2)
            return service

        service = connect()
        service.create_room(
            room_id="r",
            name="Room",
            members=[
                {"member_id": "a", "profile": "default", "handle": "a"},
                {"member_id": "b", "profile": "second", "handle": "b"},
            ],
        )
        binding = service.bindings()[0]
        service.send(
            room_id="r",
            event_id="q",
            payload={"text": "/parallel @everyone investigate", "thread_id": "thread"},
        )
        lease = service.runtime._ensure_lease(binding)

        def tasks(status=None):
            return driver.list_tasks(
                store, room_id="r", placement="profile", status=status
            )

        def settle(task, message, *, status="settled", **extra):
            attempt = driver.start_task(
                store,
                task["identity"],
                lease,
                placement="profile",
                expected_cancel_generation=0,
                clock=service.runtime.clock,
            )
            driver.settle_task(
                store,
                attempt,
                placement="profile",
                settlement_id="s:" + task["identity"].task_id,
                status=status,
                result={"text": message, **extra},
                clock=service.runtime.clock,
            )
            service.prepare_room(binding)

        def visible():
            return [
                e["payload"]["text"]
                for e in service._events("r")
                if e["kind"] == "message.member"
                and e["payload"].get("discussion_event_id") == "q"
            ]

        first, second = tasks("queued")
        assert first["payload"]["target_member_id"] == "a"
        # Start both seats before settling the later one. Completion order is deliberately reversed.
        attempts = [
            driver.start_task(
                store,
                t["identity"],
                lease,
                placement="profile",
                expected_cancel_generation=0,
                clock=service.runtime.clock,
            )
            for t in (first, second)
        ]
        driver.settle_task(
            store,
            attempts[1],
            placement="profile",
            settlement_id="b",
            status="settled",
            result={"text": "B final @a"},
            clock=service.runtime.clock,
        )
        service.prepare_room(binding)
        assert visible() == []
        if finish in ("superseded", "stop"):
            if finish == "superseded":
                service.send(
                    room_id="r",
                    event_id="next",
                    payload={"text": "Start over", "thread_id": "thread"},
                )
            else:
                service.stop_room("r", cancel_id="stop")
            service.prepare_room(binding)
            assert visible() == []
            return
        if finish == "failure":
            driver.settle_task(
                store,
                attempts[0],
                placement="profile",
                settlement_id="a",
                status="failed",
                result={"error": "member unavailable"},
                clock=service.runtime.clock,
            )
            service.prepare_room(binding)
            assert visible() == ["B final @a"]
            assert any(
                e["kind"] == "turn.failed" and e["payload"]["member_id"] == "a"
                for e in service._events("r")
            )
            return
        driver.settle_task(
            store,
            attempts[0],
            placement="profile",
            settlement_id="a",
            status="settled",
            result={
                "text": "Starting child - never final",
                "room_followup": {
                    "ready": finish != "unavailable",
                    "delegation_ids": ["deleg-a"],
                },
            },
            clock=service.runtime.clock,
        )
        service = connect()  # restart immediately after capturing the durable receipt
        if finish == "unavailable":
            monkeypatch.setattr(
                service,
                "_resolve_member_transport",
                lambda *args: SimpleNamespace(room_followup_status=lambda **kw: False),
            )
            service.prepare_room(binding)
            service.prepare_room(binding)
            assert visible() == ["B final @a"]
            assert any(
                e["kind"] == "turn.failed" and e["payload"]["member_id"] == "a"
                for e in service._events("r")
            )
            return
        service.prepare_room(binding)
        assert visible() == []
        [report] = tasks("queued")
        settle(
            report,
            "Starting another child - never final",
            room_followup={"ready": True, "delegation_ids": ["deleg-b"]},
        )
        if finish == "continue":
            assert not tasks("queued") and not visible()
            service.continue_room("r", discussion_event_id="q")
        [last] = tasks("queued")
        assert last["payload"]["room_followup"]["task_id"] == report["identity"].task_id
        assert not visible()
        settle(last, "A final @b")
        for _ in range(2):
            service.prepare_room(binding)
        assert visible() == ["A final @b", "B final @a"]
        assert not tasks("queued")
        # Even the last publisher has not read its peers' concurrent results. Both replay and the
        # durable projection must leave A's response available to B's next ordinary turn.
        from gateway.hosted_room_discussion import derive_member_watermarks

        events = service._events("r")
        my_reply = next(
            e["seq"]
            for e in events
            if e["kind"] == "message.member" and e["payload"]["member_id"] == "a"
        )
        marks = derive_member_watermarks(
            service._room("r"),
            events,
            local_profiles=service.room_profiles(service._room("r")),
        )
        assert marks[("thread", "b")] < my_reply
        service.send(
            room_id="r",
            event_id="discuss",
            payload={"text": "@b Compare the results", "thread_id": "thread"},
        )
        [ordinary] = tasks("queued")
        assert "A final @b" in ordinary["payload"]["prompt"]
