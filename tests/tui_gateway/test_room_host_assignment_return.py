"""A restarted room returns the exact independent batch to its originating host once."""

import threading
from types import SimpleNamespace
import pytest

from gateway import hosted_room_driver as driver
from gateway.hosted_room_context import set_room_context
from gateway.hosted_room_discussion import DiscussionLimits
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService


def _connect(store, scenario):
    server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
    service = HostedRoomService(server, store=store, placement="profile")
    if scenario == "repeat":
        service.discussion_limits = DiscussionLimits(max_rounds=8, max_messages=20)
    elif scenario == "continue":
        service.discussion_limits = DiscussionLimits(max_rounds=2)
    return service


@pytest.mark.parametrize(
    "scenario", ["repeat", "child_reports", "stop", "superseded", "mixed_recipients", "continue", "paragraphs"]
)
def test_designated_host_collects_final_public_outcomes_once_for_each_batch(tmp_path, monkeypatch, scenario):
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    peers = ("west", "east", "north") if scenario == "paragraphs" else ("west", "east")
    for name in peers:
        profile = home / "profiles" / name
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("{}\n")
    with open_persistence(profile_scope(home=home)) as store:
        service = _connect(store, scenario)
        service.create_room(
            room_id="r",
            name="Work",
            members=[
                {"member_id": "lead", "handle": "lead", "profile": "default"},
                *(
                    {
                        "member_id": name,
                        "handle": "member-" + name if scenario == "paragraphs" else name,
                        "profile": name,
                    }
                    for name in peers
                ),
            ],
        )
        set_room_context(
            store,
            placement="profile",
            room_id="r",
            event_id="settings",
            purpose="",
            notes="",
            routing="orchestrator",
            lead_member_id="lead",
        )
        binding = service.bindings()[0]
        request = "@lead and @west compare two cases." if scenario == "mixed_recipients" else "Compare the two cases."
        service.send(room_id="r", event_id="request", payload={"text": request, "thread_id": "thread"})
        lease = service.runtime._ensure_lease(binding)

        def queued():
            return driver.list_tasks(store, room_id="r", placement="profile", status="queued")

        def start(task):
            return driver.start_task(
                store,
                task["identity"],
                lease,
                placement="profile",
                expected_cancel_generation=0,
                clock=service.runtime.clock,
            )

        def finish(attempt, status, result):
            driver.settle_task(
                store,
                attempt,
                placement="profile",
                settlement_id="finish-" + attempt.identity.task_id,
                status=status,
                result=result,
                clock=service.runtime.clock,
            )
            service.prepare_room(binding)

        def posted():
            return [e["payload"]["text"] for e in service._events("r") if e["kind"] == "message.member"]

        def open_pair():
            batch = queued()
            assert {t["payload"]["target_member_id"] for t in batch} == {"west", "east"}
            # The second can start while the first is still running.
            return {t["payload"]["target_member_id"]: start(t) for t in batch}

        (host,) = queued()
        if scenario == "paragraphs":
            # Each paragraph is a separate assignment; only the opening block addresses workers.
            assignment = (
                "@member-west — **Search:** Compare the two `search` cases.\n\n"
                "@member-east — **Preview:** Inspect the `preview` results.\n\n"
                "@member-north — **Export:** Review the `export` timings.\n\n"
                "Work independently on the same inputs.\n\nReport the outcome once."
            )
            finish(start(host), "settled", {"text": assignment})
            service = _connect(store, scenario)
            service.prepare_room(binding)
            controls = [e for e in service._events("r") if e["kind"] == "room.host_assignment"]
            assert [c["payload"]["member_ids"] for c in controls] == [list(peers)]
            batch = queued()
            assert sorted(t["payload"]["target_member_id"] for t in batch) == sorted(peers)
            assert all(t["payload"]["host_assignment"] == {"seq": controls[0]["seq"], "phase": "member"} for t in batch)
            attempts = [(t["payload"]["target_member_id"], start(t)) for t in batch]
            for seat, attempt in reversed(attempts):
                finish(attempt, "settled", {"text": seat + " finished @everyone"})
            (aggregate,) = queued()
            assert aggregate["payload"]["target_member_id"] == "lead"
            assert all(seat + " finished" in aggregate["payload"]["prompt"] for seat in peers)
            finish(start(aggregate), "settled", {"text": "Results received.\n\n@member-west finished first."})
            assert not queued()
            return
        if scenario == "mixed_recipients":
            finish(start(host), "settled", {"text": "@east check the hosting environment."})
            (east,) = queued()
            assert east["payload"]["target_member_id"] == "east"
            finish(start(east), "settled", {"text": "Environment healthy. @everyone"})
            (aggregate,) = queued()
            assert aggregate["payload"]["target_member_id"] == "lead"
            finish(start(aggregate), "settled", {"text": "The check is complete."})
            (west,) = queued()
            assert west["payload"]["target_member_id"] == "west"
            finish(start(west), "settled", {"text": "Both cases are equal."})
            assert not queued()
            return
        if scenario == "child_reports":
            finish(
                start(host),
                "settled",
                {
                    "text": "Checking prerequisites.",
                    "room_followup": {"delegation_ids": ["deleg_prep"], "ready": True},
                },
            )
            (host,) = queued()
            assert "room_followup" in host["payload"]
        finish(start(host), "settled", {"text": "@west, @east compare the two cases independently."})
        if scenario == "continue":
            assert not queued()
            service.continue_room("r", discussion_event_id="request")
        first = open_pair()
        finish(first["east"], "settled", {"text": "East evidence @west"})
        assert not queued() and "East evidence @west" not in posted()
        if scenario == "child_reports":
            ready = None
            service._resolve_member_transport = lambda binding, task, **kwargs: SimpleNamespace(
                room_followup_status=lambda **kwargs: ready
            )
            finish(
                first["west"],
                "settled",
                {
                    "text": "Working in background",
                    "room_followup": {"delegation_ids": ["deleg_worker"], "ready": False},
                },
            )
            # East is idle, even though its first answer is still behind the host's publication barrier.
            service.send(
                room_id="r", event_id="other",
                payload={"text": "@east check this other request.", "thread_id": "other-thread"},
            )
            (other,) = queued()
            assert other["identity"].thread_id == "other-thread" and other["payload"]["target_member_id"] == "east"
            finish(start(other), "settled", {"text": "Other request completed."})
            ready = True
            service.prepare_room(binding)
            (worker,) = queued()
            assert worker["payload"]["target_member_id"] == "west" and "room_followup" in worker["payload"]
            assert "East evidence @west" not in posted()
            finish(start(worker), "settled", {"text": "West evidence @everyone"})
        else:
            finish(first["west"], "failed", {"error": "West fixture unavailable"})
        service = _connect(store, scenario)
        binding = service.bindings()[0]
        for _ in range(3):
            service.prepare_room(binding)
        (lead,) = queued()
        assert lead["payload"]["target_member_id"] == "lead"
        assert "East evidence @west" in lead["payload"]["prompt"]
        if scenario == "child_reports":
            assert "West evidence @everyone" in lead["payload"]["prompt"]
            assert "Working in background" not in lead["payload"]["prompt"]
            assert "Other request completed." not in lead["payload"]["prompt"]
            finish(start(lead), "settled", {"text": "All results received."})
            assert not queued() and posted().count("All results received.") == 1
            return
        assert "West fixture unavailable" in lead["payload"]["prompt"]
        if scenario == "continue":
            finish(start(lead), "settled", {"text": "Reports received after resuming."})
            assert not queued()
            return
        if scenario in ("stop", "superseded"):
            if scenario == "stop":
                service.stop_room("r", cancel_id="user-stop")
            else:
                service.send(
                    room_id="r", event_id="new-request", payload={"text": "New direction.", "thread_id": "thread"}
                )
            service.prepare_room(binding)
            assert driver.get_task(store, lead["identity"], placement="profile")["status"] == "cancelled"
            assert not any(t["payload"].get("host_assignment") for t in queued())
            return
        finish(
            start(lead),
            "settled",
            {"text": "The two reports differ.\n\nThe inputs match.\n\n@west and @east, please confirm your versions."},
        )
        second = open_pair()
        finish(second["west"], "settled", {"text": "West verified.\n\n@east, please confirm your version."})
        assert not queued()
        finish(second["east"], "settled", {"text": "East verified"})
        (lead,) = queued()
        assert lead["payload"]["target_member_id"] == "lead"
        prompt = lead["payload"]["prompt"]
        assert "West verified" in prompt and "East verified" in prompt and "West fixture unavailable" not in prompt
        finish(start(lead), "settled", {"text": "Both are verified."})
        for _ in range(3):
            service.prepare_room(binding)
        assert not queued() and posted().count("Both are verified.") == 1
