"""The last report as the gateway begins to stop: one beat that says it is not running."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from gateway import status as gateway_status
from gateway.status_report import reporter as reporter_module
from gateway.status_report.target import STATUS_REPORT_URL_ENV
from tests.gateway.status_report.support import (
    AFTER_INTERVAL_S,
    QUICK_RETRY_S,
    RESPONSES,
    Receiver,
    Reply,
    a_status_source,
    assert_matches_contract,
    cases,
    fixture,
    make_reporter,
    new_credential,
    reply_for,
    settle,
    stamped_url,
)
from tests.waiting import async_wait_until

pytestmark = pytest.mark.asyncio

ROOT = Path(__file__).resolve().parents[3]
GOODBYE_QUIET_S = RESPONSES["goodbye_quiet_s"]
STOPPING_STATE = fixture("beat-stopping.json")["status"]["gateway_state"]


def _locks() -> list:
    return list(gateway_status._get_lock_dir().glob("*.lock"))


@pytest.fixture(autouse=True)
def earlier_threads(monkeypatch) -> None:
    """A reporter thread that an earlier file's gateway left running is not this file's to wait for."""
    monkeypatch.setattr(sys.modules[__name__], "_EARLIER_THREADS", frozenset(threading.enumerate()))


_EARLIER_THREADS: frozenset[threading.Thread] = frozenset()


def _reporter_threads() -> list[str]:
    return [thread.name for thread in threading.enumerate()
            if thread.name.startswith("status-report") and thread not in _EARLIER_THREADS]


def _releases(monkeypatch) -> list[str]:
    """Each release of the sender lock, by the name of the thread that made it."""
    seen, release = [], reporter_module.release_scoped_lock

    def release_seen(scope, identity):
        seen.append(threading.current_thread().name)
        release(scope, identity)

    monkeypatch.setattr(reporter_module, "release_scoped_lock", release_seen)
    return seen


def _running(receiver: Receiver) -> list[bool]:
    """What each report received says about the gateway, in order."""
    return [seen.body["status"]["gateway_running"] for seen in receiver.requests]


class Gateway:
    """What a gateway is to its reporter: the running flag its stop clears first, and the watcher
    task its stop cancels later without waiting for it."""

    def __init__(self, reporter, *, tick: float = 0.01) -> None:
        self.running = True
        self.reporter = reporter
        self.watcher = asyncio.create_task(reporter.run(lambda: self.running, tick=tick))

    async def reports(self, receiver: Receiver, count: int = 1) -> None:
        """Report *count* has its reply and the watcher has acted on it: the next beat is set. A
        reply scripted after this, or a clock moved, is for the report after."""
        await async_wait_until(
            lambda: receiver.answered >= count and self.reporter._due_at > time.time(),
            timeout=5, what=f"report {count} and its reply")

    async def sends(self, receiver: Receiver, count: int) -> None:
        """Report *count* has reached the receiver, answered or not."""
        await async_wait_until(lambda: len(receiver.requests) >= count, timeout=5, what=f"report {count}")

    async def stops(self) -> None:
        """A stop with work to finish: the watcher's loop sees the flag long before the cancel."""
        self.running = False
        await asyncio.wait({self.watcher}, timeout=5)
        assert self.watcher.done(), "the watcher outlived the gateway"

    def stops_at_once(self) -> None:
        """A stop with nothing to finish: the cancel arrives before the loop has looked again."""
        self.running = False
        self.watcher.cancel()

    async def ended(self, timeout: float = 5) -> None:
        await asyncio.wait({self.watcher}, timeout=timeout)
        assert self.watcher.done(), "the watcher outlived the gateway"


async def test_a_stop_sends_one_last_beat_that_says_the_gateway_is_not_running(clock):
    receiver = Receiver()
    reporter = make_reporter(receiver)
    gateway = Gateway(reporter)
    await gateway.reports(receiver)

    await gateway.stops()
    await settle()

    assert receiver.kinds == ["beat", "beat"] and _running(receiver) == [True, False]
    first, last = receiver.requests
    assert_matches_contract(last.body, "beat", running=False)
    assert last.body["seq"] == 2 and last.body["boot_id"] == first.body["boot_id"] == reporter.boot_id
    assert last.body["status"] == {
        **first.body["status"], "gateway_running": False, "gateway_state": STOPPING_STATE}
    assert first.body["status"]["gateway_state"] == "running" != STOPPING_STATE
    assert 2.0 <= last.timeout <= 3.0
    assert not gateway.watcher.cancelled() and gateway.watcher.exception() is None


async def test_a_failed_last_report_is_not_retried(clock):
    receiver = Receiver()
    reporter = make_reporter(receiver)
    gateway = Gateway(reporter)
    await gateway.reports(receiver)
    receiver.reply_with(Reply(500))

    await gateway.stops()
    clock.advance(QUICK_RETRY_S)
    await settle()

    assert _running(receiver) == [True, False]
    assert _locks() == []


async def test_the_report_outlasts_the_cancels_of_a_stopping_gateway_and_the_lock_is_given_back_after_it(clock, caplog):
    """The stop cancels the watcher, and the loop cancels every task again as it closes. A report
    still waiting for its reply is waited for through both, and the sender lock is held until then."""
    caplog.set_level(logging.INFO, logger="gateway.status_report")
    receiver, on_the_wire, answer = Receiver(), threading.Event(), threading.Event()

    def slow_to_answer(request, timeout=None):
        response = receiver(request, timeout)
        if len(receiver.requests) == 2:
            on_the_wire.set()
            answer.wait(timeout=5)
        return response

    gateway = Gateway(make_reporter(slow_to_answer), tick=60)
    await gateway.reports(receiver)
    try:
        gateway.stops_at_once()
        await async_wait_until(on_the_wire.is_set, timeout=5, what="the last report on the wire")
        for _ in range(2):  # the loop closing, and anything else that cancels what is still running
            gateway.watcher.cancel()
            for _turn in range(5):  # the cancel reaches the watcher within a few turns of the loop
                await asyncio.sleep(0)

        assert not gateway.watcher.done(), "the watcher did not wait for its last report"
        assert _locks(), "the sender lock was given back before the last report was done"
    finally:
        answer.set()
    await gateway.ended()

    assert gateway.watcher.cancelled()
    assert _running(receiver) == [True, False]
    assert _locks() == []
    assert "status report: stopping stored (204)" in [record.getMessage() for record in caplog.records]


@pytest.mark.parametrize("held_up", ["the reply", "the status read", "the lock"])
async def test_a_last_report_that_is_held_up_delays_the_stop_by_its_timeout_and_no_longer(
        clock, monkeypatch, caplog, held_up):
    caplog.set_level(logging.DEBUG, logger="gateway.status_report")
    # Long enough for the lock and the status read of the case that sends, on a loaded machine.
    monkeypatch.setattr(reporter_module, "_STOP_TIMEOUT_S", 1.0)
    receiver, release, stopping, releases = Receiver(), threading.Event(), [], _releases(monkeypatch)

    def source():
        if stopping and held_up == "the status read":
            release.wait(timeout=5)
        return a_status_source()

    def take_the_lock(scope, identity):
        if stopping and held_up == "the lock":
            release.wait(timeout=5)
        return gateway_status.acquire_scoped_lock(scope, identity)

    monkeypatch.setattr(reporter_module, "acquire_scoped_lock", take_the_lock)
    gateway = Gateway(make_reporter(receiver, source=source), tick=60)
    await gateway.reports(receiver)
    if held_up == "the reply":
        receiver.reply_with(Reply(hang=release))
    loop = asyncio.get_running_loop()
    try:
        stopping.append(True)
        started = loop.time()
        gateway.stops_at_once()
        await gateway.ended(timeout=3)  # what holds the report up lets go only after 5 s
        waited = loop.time() - started
    finally:
        release.set()
    await settle()

    assert gateway.watcher.cancelled()
    assert 0.9 <= waited < 2.4, f"the watcher waited {waited:.2f}s for a report with a 1s timeout"
    # Held up before it was sent, it is not sent late: by then the gateway has stopped.
    assert _running(receiver) == ([True, False] if held_up == "the reply" else [True])
    said = {"the reply": "stopping not answered", "the status read": "status not read",
            "the lock": "no lock answer in time"}[held_up]
    assert any(said in record.getMessage() for record in caplog.records), [r.getMessage() for r in caplog.records]
    # Once what was held up has run to its end: a lock answer that comes late takes the lock again.
    await async_wait_until(lambda: not _reporter_threads(), timeout=5, what="the reporter's threads to end")
    assert _locks() == []
    # One release, by one owner. A lock that did not answer is given back by the thread that
    # asked: the loop does not wait on a lock directory that is slow.
    by_the_thread = [name for name in releases if name.startswith("status-report")]
    assert len(releases) == 1 and len(by_the_thread) == (1 if held_up == "the lock" else 0), releases


@pytest.mark.parametrize("queued", ["the status read", "the post", "the status read, the loop held"])
async def test_work_still_queued_at_the_deadline_never_runs_late(clock, monkeypatch, caplog, queued):
    """Both reporter threads busy (a beat still on the wire, a goodbye): what a thread gets to only
    after the deadline is not run, so nothing is sent after the gateway has stopped."""
    caplog.set_level(logging.DEBUG, logger="gateway.status_report")
    # Long enough for the lock and the status read to be answered first, on a loaded machine.
    monkeypatch.setattr(reporter_module, "_STOP_TIMEOUT_S", 2.0)
    receiver, release, stopping, stop_reads, reporters = Receiver(), threading.Event(), [], [], []

    def occupy_both_threads():
        for _ in range(2):
            reporters[0]._submit(release.wait, 5)

    def source():
        if stopping:
            stop_reads.append(True)
            if queued == "the post":
                occupy_both_threads()
        return a_status_source()

    def take_the_lock(scope, identity):
        if stopping and queued.startswith("the status read"):
            occupy_both_threads()
        return gateway_status.acquire_scoped_lock(scope, identity)

    monkeypatch.setattr(reporter_module, "acquire_scoped_lock", take_the_lock)
    reporters.append(make_reporter(receiver, source=source))
    gateway = Gateway(reporters[0], tick=60)
    await gateway.reports(receiver)
    if queued.endswith("the loop held"):
        loop, done_by = asyncio.get_running_loop(), reporters[0]._done_by

        async def held_past_the_deadline(deadline, fn):
            # From the moment the status read is queued: the threads come free after the deadline,
            # while the loop cannot yet see that it passed.
            left = deadline - loop.time()
            threading.Timer(left + 0.2, release.set).start()
            loop.call_soon(time.sleep, left + 0.4)  # health: allow HX013 -- a loop held past the deadline is the case
            return await done_by(deadline, fn)

        monkeypatch.setattr(reporters[0], "_done_by", held_past_the_deadline)
    try:
        stopping.append(True)
        gateway.stops_at_once()
        await gateway.ended()
    finally:
        release.set()
    await settle()
    await async_wait_until(lambda: not _reporter_threads(), timeout=5, what="the reporter's threads to end")

    assert _running(receiver) == [True]
    reads_the_status = queued == "the post"
    assert stop_reads == ([True] if reads_the_status else [])
    said = "stopping not answered" if reads_the_status else "status not read"
    assert any(said in record.getMessage() for record in caplog.records)  # it got as far as that
    assert _locks() == []


async def test_a_last_report_with_no_time_left_to_send_is_not_sent(clock, monkeypatch):
    monkeypatch.setattr(reporter_module, "_STOP_TIMEOUT_S", 0.6)
    build = reporter_module.build_report

    def slow_build(*args, **kwargs):
        if kwargs.get("running") is False:
            time.sleep(0.7)  # health: allow HX013 -- the loop held past the deadline is the case
        return build(*args, **kwargs)

    monkeypatch.setattr(reporter_module, "build_report", slow_build)
    receiver = Receiver()
    gateway = Gateway(make_reporter(receiver), tick=60)
    await gateway.reports(receiver)

    gateway.stops_at_once()
    await gateway.ended(timeout=3)
    await settle()

    assert _running(receiver) == [True]
    assert _locks() == []


async def test_a_watcher_cancelled_while_the_gateway_runs_says_nothing(clock):
    receiver = Receiver()
    gateway = Gateway(make_reporter(receiver), tick=60)
    await gateway.reports(receiver)

    gateway.watcher.cancel()
    await gateway.ended()

    assert gateway.watcher.cancelled()
    assert _running(receiver) == [True]
    assert _locks() == []


async def test_a_watcher_that_dies_says_nothing(clock):
    """A watcher that crashed is respawned by the gateway's supervisor: the gateway did not stop."""
    receiver = Receiver()
    reporter = make_reporter(receiver)

    def is_running() -> bool:
        if receiver.requests:
            raise RuntimeError("the watcher died")
        return True

    watcher = asyncio.create_task(reporter.run(is_running, tick=0.01))
    await asyncio.wait({watcher}, timeout=5)
    await settle()

    assert isinstance(watcher.exception(), RuntimeError)
    assert _running(receiver) == [True]


async def test_a_gateway_that_stood_by_does_not_take_the_lock_to_say_that_it_stops(clock, monkeypatch):
    """Another gateway was the sender, and has gone by the time this one stops: the lock is free,
    but a gateway that never reported has no last report to make."""
    taken = [True]

    def take_the_lock(scope, identity):
        return (False, {"pid": 1}) if taken[0] else gateway_status.acquire_scoped_lock(scope, identity)

    monkeypatch.setattr(reporter_module, "acquire_scoped_lock", take_the_lock)
    receiver = Receiver()
    reporter = make_reporter(receiver)
    gateway = Gateway(reporter)
    await async_wait_until(lambda: reporter._standing_by_for is not None, timeout=5, what="the gateway standing by")
    taken[0] = False

    await gateway.stops()
    await settle()

    assert receiver.requests == []
    assert _locks() == []


async def test_a_sender_whose_lock_was_taken_over_says_nothing_when_it_stops(clock, monkeypatch):
    """The lock as of the stop, not as of the last beat: another gateway reports for this machine now."""
    receiver, releases = Receiver(), _releases(monkeypatch)
    gateway = Gateway(make_reporter(receiver))
    await gateway.reports(receiver)
    monkeypatch.setattr(reporter_module, "acquire_scoped_lock", lambda scope, identity: (False, {"pid": 1}))

    await gateway.stops()
    await settle()

    assert _running(receiver) == [True]
    assert releases == [], "a gateway that is no longer the sender gave back the lock"


async def _stopped_while_a_beat_confirms_the_lock(clock, monkeypatch):
    """A gateway that stops at once while its second beat is still confirming the lock, up to where
    its watcher waits for that answer. The caller sets *release* to let the lock answer."""
    confirming, release, calls = threading.Event(), threading.Event(), []

    def take_the_lock(scope, identity):
        calls.append(scope)
        if len(calls) == 2:  # the second beat's confirmation
            confirming.set()
            release.wait(timeout=5)
        return gateway_status.acquire_scoped_lock(scope, identity)

    monkeypatch.setattr(reporter_module, "acquire_scoped_lock", take_the_lock)
    receiver = Receiver()
    reporter = make_reporter(receiver)
    saying, say_stopping = asyncio.Event(), reporter._say_stopping

    async def say_stopping_seen() -> None:
        saying.set()
        await say_stopping()

    monkeypatch.setattr(reporter, "_say_stopping", say_stopping_seen)
    gateway = Gateway(reporter)
    await gateway.reports(receiver)
    clock.advance(AFTER_INTERVAL_S)
    await async_wait_until(confirming.is_set, timeout=5, what="the second beat confirming the lock")
    gateway.stops_at_once()
    await asyncio.wait_for(saying.wait(), timeout=5)
    for _turn in range(5):  # the watcher reaches its wait within a few turns of the loop
        await asyncio.sleep(0)
    return gateway, receiver, release, calls


async def test_a_beats_lock_confirmation_still_out_when_the_stop_begins_answers_for_the_last_report(clock, monkeypatch):
    """One confirmation at a time, also across a stop: a second one beside it could answer out of order."""
    gateway, receiver, release, calls = await _stopped_while_a_beat_confirms_the_lock(clock, monkeypatch)
    try:
        assert not gateway.watcher.done(), "the watcher did not wait for the confirmation"
    finally:
        release.set()
    await gateway.ended()

    assert len(calls) == 2, "a second confirmation ran beside the first"
    assert _running(receiver) == [True, False] and receiver.requests[1].body["seq"] == 2
    assert _locks() == []


async def test_a_confirmation_the_closing_loop_cancels_is_no_report_and_the_lock_is_given_back_once(clock, monkeypatch):
    """As it closes, the loop also cancels the confirmation a beat left out. Its thread then gives
    the lock back; the watcher, which waited for that answer, must not release beside it: of two
    releases the second could remove the lock of a gateway that took it in between."""
    releases = _releases(monkeypatch)
    gateway, receiver, release, calls = await _stopped_while_a_beat_confirms_the_lock(clock, monkeypatch)
    try:
        gateway.reporter._confirming.cancel()
        await gateway.ended()
        assert releases == [], "the watcher released a lock whose confirmation was still out"
    finally:
        release.set()
    await async_wait_until(lambda: not _reporter_threads(), timeout=5, what="the reporter's threads to end")

    assert len(calls) == 2 and _running(receiver) == [True]
    assert len(releases) == 1 and releases[0].startswith("status-report"), releases
    assert _locks() == []


async def test_an_answer_the_loop_gets_to_only_after_the_deadline_is_not_sent_late(clock, monkeypatch):
    """The stop's own work can keep the loop busy. A status read that came back in time, and is
    looked at only after the three seconds, is late like one that never came back."""
    monkeypatch.setattr(reporter_module, "_STOP_TIMEOUT_S", 0.3)
    receiver, stopping, loop = Receiver(), [], asyncio.get_running_loop()

    def source():
        if stopping:
            # Wait until the stall callback is actually running on the event loop before returning,
            # so wrap_future cannot observe an already-done Future ahead of the stall callback.
            stalling = threading.Event()

            def stall():
                stalling.set()
                threading.Event().wait(0.4)  # health: allow HX013 -- stalling the loop past _STOP_TIMEOUT_S is the behaviour under test

            loop.call_soon_threadsafe(stall)
            assert stalling.wait(5.0)
        return a_status_source()

    gateway = Gateway(make_reporter(receiver, source=source), tick=60)
    await gateway.reports(receiver)
    stopping.append(True)

    gateway.stops_at_once()
    await gateway.ended()
    await settle()

    assert _running(receiver) == [True]
    assert _locks() == []


async def test_the_reports_own_timeout_is_what_is_left_of_the_limit(clock, monkeypatch):
    """Three seconds for the lock, the status read and the reply together, not for each."""
    receiver, stopping = Receiver(), []

    def take_the_lock(scope, identity):
        if stopping:
            threading.Event().wait(timeout=0.2)  # health: allow HX013 -- the time the lock takes is what is measured
        return gateway_status.acquire_scoped_lock(scope, identity)

    monkeypatch.setattr(reporter_module, "acquire_scoped_lock", take_the_lock)
    gateway = Gateway(make_reporter(receiver), tick=60)
    await gateway.reports(receiver)
    stopping.append(True)

    gateway.stops_at_once()
    await gateway.ended()

    assert _running(receiver) == [True, False]
    assert 0 < receiver.requests[1].timeout <= reporter_module._STOP_TIMEOUT_S - 0.15


async def test_a_suspend_that_lands_after_the_stop_began_says_no_goodbye(clock):
    """The idle watcher can be waiting for its connector when the stop begins, and go on to suspend.
    The last report has said the gateway is stopping; a goodbye after it, with the higher seq, would
    have the receiver read a sleeping machine."""
    receiver, answer = Receiver(), threading.Event()
    reporter = make_reporter(receiver)
    gateway = Gateway(reporter)
    await gateway.reports(receiver)
    receiver.reply_with(Reply(hang=answer))
    try:
        gateway.running = False
        await gateway.sends(receiver, 2)

        reporter.goodbye()

        assert not reporter._goodbyes, "a goodbye was started after the last report"
    finally:
        answer.set()
    await gateway.ended()
    await settle()

    assert receiver.kinds == ["beat", "beat"] and _running(receiver) == [True, False]


@pytest.mark.parametrize("case", cases("wait") + cases("backoff"))
async def test_a_stop_while_the_receiver_holds_the_sender_off_says_nothing(clock, case):
    receiver = Receiver()
    receiver.reply_with(reply_for(case))
    gateway = Gateway(make_reporter(receiver))
    await gateway.reports(receiver)

    await gateway.stops()
    await settle()

    assert len(receiver.requests) == 1


async def test_a_stop_in_the_quiet_minute_after_a_goodbye_says_nothing(clock):
    """The gateway has said its machine is going to sleep. A stop that follows is that sleep, and a
    beat after the goodbye would have the receiver read a sleeping machine as a stopped gateway."""
    receiver = Receiver()
    reporter = make_reporter(receiver)
    gateway = Gateway(reporter)
    await gateway.reports(receiver)
    reporter.goodbye()
    await gateway.reports(receiver, 2)

    await gateway.stops()
    await settle()

    assert receiver.kinds == ["beat", "goodbye"]


async def test_a_stop_after_the_quiet_minute_is_reported(clock):
    receiver = Receiver()
    reporter = make_reporter(receiver)
    gateway = Gateway(reporter)
    await gateway.reports(receiver)
    reporter.goodbye()
    await gateway.reports(receiver, 2)
    clock.advance(GOODBYE_QUIET_S + 1)
    await gateway.reports(receiver, 3)  # still running: the beat after the quiet minute

    await gateway.stops()
    await settle()

    assert receiver.kinds == ["beat", "goodbye", "beat", "beat"]
    assert _running(receiver) == [True, True, True, False]


async def test_a_beat_still_on_the_wire_when_the_stop_begins_keeps_the_lower_seq(clock):
    """The beat's reply may come after the last report's: a receiver that drops a report whose seq
    is not above the stored one keeps the last report."""
    receiver, answer = Receiver(), threading.Event()
    gateway = Gateway(make_reporter(receiver))
    await gateway.reports(receiver)
    receiver.reply_with(Reply(hang=answer))
    try:
        clock.advance(AFTER_INTERVAL_S)
        await gateway.sends(receiver, 2)
        gateway.stops_at_once()
        await gateway.sends(receiver, 3)
    finally:
        answer.set()
    await gateway.ended()

    assert [seen.body["seq"] for seen in receiver.requests] == [1, 2, 3]
    assert _running(receiver) == [True, True, False]


_STOPPING_GATEWAY = textwrap.dedent("""
    import asyncio, os, sys, time
    sys.path.insert(0, sys.argv[1])
    from gateway.status_report.reporter import StatusReporter
    from gateway.status_report.target import report_target_from_env
    from hermes_constants import get_process_hermes_home

    class Stored:
        status, headers = 204, {}
        def __enter__(self): return self
        def __exit__(self, *exc_info): return False

    def receiver(request, timeout=None):
        time.sleep(0.3)  # a reply that takes longer than the rest of the stop
        with open(sys.argv[2], "ab") as seen:
            seen.write(request.data + b"\\n")
        return Stored()

    async def gateway():
        running = [True]
        reporter = StatusReporter(report_target_from_env(), launch_home=get_process_hermes_home(),
                                  read_source=lambda: {"gateway_running": True, "gateway_state": "running"},
                                  opener=receiver)
        watcher = asyncio.create_task(reporter.run(lambda: running[0], tick=60))
        while not os.path.exists(sys.argv[2]):
            await asyncio.sleep(0.01)
        running[0] = False  # a stop with nothing to finish
        watcher.cancel()    # cancels the watcher, does not wait for it, and returns

    asyncio.run(gateway())
    os._exit(0)  # as the gateway exits: no thread is joined
""")


async def test_a_gateway_process_that_stops_and_exits_at_once_has_delivered_its_last_report(tmp_path):
    """The whole way out: the stop's cancel, the loop's own cancel as ``asyncio.run`` returns, and
    an exit that joins no thread, with a receiver slower than all of it."""
    seen = tmp_path / "seen.jsonl"
    home = tmp_path / "gateway-home"
    home.mkdir()
    env = {**os.environ, "HERMES_HOME": str(home), STATUS_REPORT_URL_ENV: stamped_url(new_credential())}

    child = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c", _STOPPING_GATEWAY, str(ROOT), str(seen)], env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)

    assert child.returncode == 0, child.stderr[-2000:]
    reports = [json.loads(line) for line in seen.read_text(encoding="utf-8-sig").splitlines()]
    assert [report["status"]["gateway_running"] for report in reports] == [True, False]
    assert [report["seq"] for report in reports] == [1, 2] and len({report["boot_id"] for report in reports}) == 1
