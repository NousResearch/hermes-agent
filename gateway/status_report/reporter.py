"""The sender: when a report goes out, what each reply does to the next one, and which gateway sends."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import itertools
import logging
import random
import secrets
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, TypeVar

from agent.async_utils import consume_detached_task_result
from agent.runtime_scope import bind_state, scope_for_profile
from gateway.status import acquire_scoped_lock
from gateway.status_report.payload import ReportKind, build_report, read_status_source
from gateway.status_report.target import ReportTarget, report_target_from_env
from gateway.status_report.transport import Outcome, post_report
from gateway.status_scoped_locks import release_scoped_lock
from hermes_constants import get_process_hermes_home, profile_name_for_home

logger = logging.getLogger(__name__)

INTERVAL_S = 120.0
# The receiver may set another interval in a stored reply, within these bounds.
INTERVAL_MIN_S = 60.0
INTERVAL_MAX_S = 600.0
_JITTER = 0.1
_QUICK_RETRY_S = 5.0
_RETRY_AFTER_MAX_S = 600.0
_REJECTED_BACKOFF_S = tuple(minutes * 60.0 for minutes in (2, 4, 8, 16, 32, 60))
_BEAT_TIMEOUT_S = 10.0
# A machine freezes 2 to 4 s after its suspend is accepted; a goodbye still unanswered by then is lost anyway.
_GOODBYE_TIMEOUT_S = 3.0
_GOODBYE_QUIET_S = 60.0
# For the whole last report of a gateway that is stopping: its exit can be this much later.
_STOP_TIMEOUT_S = 3.0
_TICK_S = 1.0
# A wall-clock jump this long across one sleep of the loop is taken for the machine resuming from a
# suspend. A loop stall or a forward clock step that long reads the same. Keep the loop's tick well under it.
_RESUMED_GAP_S = 5.0
_LOCK_SCOPE = "status-report"
# Two: a goodbye must not queue behind a beat still waiting for its reply (up to its timeout).
_THREADS = 2
_THREAD_NAME = "status-report"

_T = TypeVar("_T")


def _jittered(interval_s: float) -> float:
    return random.uniform(interval_s * (1 - _JITTER), interval_s * (1 + _JITTER))


class StatusReporter:
    """Reports this gateway's status to the deployment's URL: a beat about every ``INTERVAL_S``, or
    the interval the receiver's last stored reply set, a goodbye before the gateway suspends its
    own machine, and one last beat that says it is not running as it begins to stop.

    Timed on the WALL clock. A machine suspend stops the monotonic clock the event loop sleeps on
    while the wall clock keeps host time, so a slept interval would resume with its remainder after
    the wake. Compared on ``time.time()`` the deadline is already past by then, and the first report
    after a wake goes out on the next poll, unless the receiver is holding the sender off or a
    goodbye's quiet minute is still running. The quiet minute ends early once the gateway knows it
    is awake (``awake``).

    State is in memory only and changes only on the event loop. File and network work runs on the
    reporter's own threads, never the loop's default ones: the suspend lever runs there, and a
    report waiting for its reply must not delay it."""

    def __init__(self, target: ReportTarget, *, launch_home: Path,
                 read_source: Callable[[], Mapping[str, Any]] = read_status_source, opener: Any = None) -> None:
        self.boot_id = secrets.token_hex(16)
        self._target = target
        self._launch_home = launch_home
        self._read_source = read_source
        self._opener = opener
        self._seqs = itertools.count(1)
        self._interval_s = INTERVAL_S
        self._goodbyes_said = 0
        self._awakes = 0
        self._due_at = 0.0
        self._last_poll_at = 0.0
        self._clock_seen_at = 0.0
        self._no_beat_before = 0.0
        self._held_off_until = 0.0
        self._retry_body: Optional[bytes] = None
        self._rejections = 0
        self._receiver_holds_off = False
        self._is_sender = False
        self._standing_by_for: Optional[str] = None
        self._poll_failures: set[str] = set()
        self._last_kind: Optional[str] = None
        self._goodbyes: set[asyncio.Task] = set()
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._confirming: Optional[asyncio.Task[bool]] = None
        self._stopped = False
        self._stopping = False

    def retarget(self, target: ReportTarget) -> None:
        """Report with *target*'s credential from the next beat, which is due now: a claimed warm-pool
        slot takes the one that names its address. Where reports go stays the launch environment's to say."""
        if target.url != self._target.url:
            raise ValueError("a claim may change the status report credential, not its URL")
        self._target, self._due_at = target, self._no_beat_before

    async def run(self, is_running: Callable[[], bool], *, tick: float = _TICK_S) -> None:
        """Poll until the gateway stops, then say that it is stopping. The sleep between polls
        only bounds how soon a due report is noticed; whether one is due is decided on the wall
        clock. A watcher that dies is not a stop: its supervisor respawns it, and it says nothing."""
        self._stopped = False
        try:
            while is_running():
                goodbyes_said = self._goodbyes_said
                try:
                    await self.poll()
                except Exception as exc:  # health: allow BLE001 -- must outlive any failed poll; the type is logged
                    self._poll_failed(exc, goodbye_since=self._goodbyes_said != goodbyes_said)
                # Across the sleep alone: a poll can wait for a reply for seconds without a suspend.
                self._clock_seen_at = time.time()
                await asyncio.sleep(tick)
                if time.time() - self._clock_seen_at >= _RESUMED_GAP_S:
                    self.awake()
        except asyncio.CancelledError:
            # A stop also cancels its watchers, and one with nothing to finish gets there before
            # this loop has looked at the flag again.
            if not is_running():
                await self._say_stopping()
            raise
        else:
            await self._say_stopping()
        finally:
            self._stopped = True
            for task in list(self._goodbyes):  # a goodbye outliving the watcher would report for it
                task.cancel()
            # A confirmation in flight could take the lock again after a release here: _confirm
            # sees _stopped and releases.
            if self._is_sender and (self._confirming is None or self._confirming.done()):
                self._is_sender = False
                self._give_back()
            pool, self._pool = self._pool, None
            if pool is not None:
                pool.shutdown(wait=False)  # work already running finishes; its threads then end

    def _submit(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> concurrent.futures.Future[_T]:
        """Run *fn* on the reporter's own threads, in a copy of the caller's context (as
        ``asyncio.to_thread`` does). The pool is made on first use, so a watcher that is respawned
        after it stopped gets a new one."""
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(_THREADS, thread_name_prefix=_THREAD_NAME)
        context = contextvars.copy_context()

        def call() -> _T:
            return context.run(fn, *args, **kwargs)

        return self._pool.submit(call)

    async def _off_loop(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        return await asyncio.wrap_future(self._submit(fn, *args, **kwargs))

    def _poll_failed(self, exc: Exception, *, goodbye_since: bool = False) -> None:
        """A poll that raised costs one interval, never the watcher: a supervised task that keeps
        dying is given up on, and the gateway would then never report again. Said once per type of
        error, by the type alone: an error's text can quote a path or the report URL.
        *goodbye_since*: a goodbye went out during the poll and has set the next beat; it is kept."""
        if not goodbye_since:
            # Never before a wait that a goodbye's late reply asked for while the poll was running.
            self._due_at = max(time.time() + _jittered(self._interval_s), self._no_beat_before)
        kind = type(exc).__name__
        if kind not in self._poll_failures:
            self._poll_failures.add(kind)
            logger.warning("status report: no report this interval (%s)", kind)

    async def poll(self) -> None:
        """Send a beat if one is due."""
        now = time.time()
        if now < self._last_poll_at:
            self._due_at -= self._last_poll_at - now
            self._no_beat_before -= self._last_poll_at - now
            self._held_off_until -= self._last_poll_at - now
        self._last_poll_at = now
        if now < self._due_at:
            return
        goodbyes_said = self._goodbyes_said
        if self._goodbyes:
            # A beat waits for a goodbye still on the wire, for at most the goodbye's timeout: a
            # receiver that got them the other way round would store the goodbye last. Bounded, so
            # that a goodbye that hangs cannot silence the beats.
            await asyncio.wait(self._goodbyes, timeout=_GOODBYE_TIMEOUT_S)
            now = time.time()
            if now < self._due_at or self._goodbyes_said != goodbyes_said:
                return  # its reply asked for a wait, or another goodbye went out meanwhile
        if not await self._become_sender():
            if self._goodbyes_said == goodbyes_said:  # else the goodbye set the next beat
                self._due_at = max(now + _jittered(self._interval_s), self._no_beat_before)
            return
        retry, self._retry_body = self._retry_body, None
        body = retry or await self._next_report("beat")
        if self._goodbyes_said != goodbyes_said:
            return  # a goodbye went out while this beat was prepared: it is superseded, and the goodbye set the next one
        outcome = await self._off_loop(
            post_report, self._target, body, timeout=_BEAT_TIMEOUT_S, opener=self._opener)
        self._settle(outcome, body, retried=retry is not None, after_goodbye=self._goodbyes_said != goodbyes_said)

    def goodbye(self) -> None:
        """Start the last report before this machine suspends and return at once: the caller never
        waits for the receiver. One attempt with a short timeout, on its own task, which confirms
        the sender lock first. Skipped by a gateway that is not the sender, or no longer is,
        while the receiver holds the sender off, and once the gateway has begun to stop: a goodbye
        then, after its last report or in its place, would have the receiver read a sleeping machine."""
        if not self._is_sender or self._receiver_holds_off or self._stopping:
            return
        self._retry_body = None
        self._goodbyes_said += 1
        self._no_beat_before = time.time() + _GOODBYE_QUIET_S
        # A jump the loop sees after its sleep counts from here: one that ended before this
        # goodbye was a stalled loop, not this machine resuming from the suspend that follows.
        self._clock_seen_at = time.time()
        # The next beat is due as soon as the quiet minute ends, not at the interval: a machine that
        # froze beats on waking, and one that woke soon after (or never froze) says so within a
        # minute, however long an interval the receiver set. A wait asked for in the goodbye's reply
        # moves it later (_hold_after_goodbye).
        self._due_at = self._no_beat_before
        # Its seq is taken now, below any beat after it: a goodbye held up past a wake must not
        # outrank the wake beat at the receiver.
        task = asyncio.get_running_loop().create_task(
            self._say_goodbye(next(self._seqs), self._no_beat_before, self._awakes))
        self._goodbyes.add(task)  # the loop keeps only a weak reference to a running task
        task.add_done_callback(self._goodbye_done)

    def awake(self) -> None:
        """End the quiet minute of the last goodbye: this gateway is awake, because its suspend was
        not accepted or the loop saw its wall clock jump as it does on a resume. The next beat is due now, or once a
        wait the receiver asked for is over. Without a quiet minute running no beat moves."""
        if time.time() >= self._no_beat_before:
            return
        self._awakes += 1
        self._no_beat_before = self._due_at = self._held_off_until

    def _goodbye_done(self, task: asyncio.Task) -> None:
        self._goodbyes.discard(task)
        # Read the task's exception here: left unread it is reported as never retrieved once the
        # task is collected. Only its type is logged, as for a report that got no reply.
        if not task.cancelled() and task.exception() is not None:
            logger.debug("status report: goodbye not sent (%s)", type(task.exception()).__name__)

    async def _say_goodbye(self, seq: int, quiet_until: float, awakes: int) -> None:
        # The lock as of now, not as of the last beat: a sender stopped long enough for another
        # gateway to take its lock would otherwise say goodbye for the machine that gateway reports.
        if not await self._become_sender():
            logger.debug("status report: goodbye not sent (not the sender)")
            return
        body = await self._next_report("goodbye", seq=seq)
        # Held up until its quiet minute was ended early (awake) or was over: the next beat says
        # the gateway is awake, and this goodbye would say it sleeps.
        if self._awakes != awakes or time.time() >= quiet_until:
            logger.debug("status report: goodbye not sent (held up until its quiet minute had ended)")
            return
        outcome = await self._off_loop(
            post_report, self._target, body, timeout=_GOODBYE_TIMEOUT_S, opener=self._opener)
        self._hold_after_goodbye(outcome)
        logger.info("status report: goodbye %s (%s)", outcome.kind, outcome.status or "no reply")

    async def _say_stopping(self) -> None:
        """The last report of a gateway that begins to stop: a beat that says it is not running.
        One attempt, never retried, with the sender lock confirmed first and still held. Skipped
        by a gateway that is not the sender, while the receiver holds the sender off, and in the
        quiet minute of a goodbye: a stop then is the machine going to sleep, which the goodbye
        has said.

        A stop cancels this task without waiting for it, the loop cancels every task again as it
        closes, and the process then exits without joining its threads. So the report is waited
        for here, through those cancels, until ``_STOP_TIMEOUT_S`` has passed: a stopped gateway's
        process can exit about that much later when the lock, the status read or the receiver is
        slow to answer, and the stop itself never waits. Work a thread gets to only after the
        deadline is not run, so nothing is sent late; a post sent in time may be answered late."""
        self._stopping = True
        if not self._is_sender or self._receiver_holds_off or time.time() < self._no_beat_before:
            return
        seq = next(self._seqs)  # above a beat still on the wire, whichever reply comes first
        deadline = asyncio.get_running_loop().time() + _STOP_TIMEOUT_S
        if not await self._still_the_sender(deadline):
            logger.debug("status report: stopping not sent (not the sender, or no lock answer in time)")
            return
        source = await self._done_by(deadline, lambda _left: self._read_scoped_source())
        if source is None:
            logger.debug("status report: stopping not sent (status not read: late or failed)")
            return
        body = build_report("beat", seq=seq, boot_id=self.boot_id, source=source, running=False)
        outcome = await self._done_by(  # the post's timeout is what is left, not three seconds more
            deadline, lambda left: post_report(self._target, body, timeout=left, opener=self._opener))
        if outcome is None:
            logger.debug("status report: stopping not answered (late or failed)")
        else:
            logger.info("status report: stopping %s (%s)", outcome.kind, outcome.status or "no reply")

    async def _done_by(self, deadline: float, fn: Callable[[float], _T]) -> Optional[_T]:
        """``fn(seconds_left)`` on the reporter's threads, waited for until *deadline* (the loop's
        clock). None when it failed or is not done by then, so *fn* never returns None. A thread
        that gets to it only after the deadline, behind busy ones, does not run it at all."""
        until = time.monotonic() + (deadline - asyncio.get_running_loop().time())

        def by_the_deadline() -> _T:
            left = until - time.monotonic()
            if left <= 0:
                raise TimeoutError("past the stop deadline")
            return fn(left)

        return await self._outlast(asyncio.wrap_future(self._submit(by_the_deadline)), deadline)

    async def _still_the_sender(self, deadline: float) -> bool:
        """The sender lock as of the stop, for the last report. Asked on the reporter's thread and
        waited for here, not on a task of its own as before a beat: the loop's shutdown would
        cancel that task before it had run."""
        if self._confirming is not None and not self._confirming.done():
            # One confirmation at a time: the one a beat left out answers for this report too. No
            # answer by the deadline, or one the loop's shutdown cancelled, is no report.
            return bool(await self._outlast(self._confirming, deadline))
        taking = self._submit(acquire_scoped_lock, _LOCK_SCOPE, self._target.url)
        answer = await self._outlast(asyncio.wrap_future(taking), deadline)
        if answer is None:
            # No answer in time, so no report. A late one would take the lock after run() has
            # given it back, so the release is the thread's from here, and only its: the loop
            # does not wait on a lock directory that is slow to answer.
            self._is_sender = False
            taking.add_done_callback(lambda done: self._give_back_if_held(done, True))
            return False
        self._is_sender = answer[0]
        return self._is_sender

    @staticmethod
    async def _outlast(work: asyncio.Future[_T], deadline: float) -> Optional[_T]:
        """The result of *work*, waited for until *deadline* (the loop's clock) through any cancel
        of this task; None when it is late, failed or was cancelled itself. *work* is left running."""
        work.add_done_callback(consume_detached_task_result)  # unread, the loop would log its error's text
        loop = asyncio.get_running_loop()
        while not work.done() and loop.time() < deadline:
            try:
                await asyncio.wait({work}, timeout=deadline - loop.time())
            except asyncio.CancelledError:
                continue
        # Late also when the answer is in but the loop was kept from reading it until now.
        if loop.time() >= deadline or not work.done() or work.cancelled() or work.exception() is not None:
            return None
        return work.result()

    async def _become_sender(self) -> bool:
        """Take, or confirm, the machine-local sender lock for this report URL before each report.
        Gateways of one machine that inherit the same URL share the lock, so it decides which of them
        reports; one that died is replaced on a later poll, and so is a lock directory that was
        repaired. Confirming it each time matters because a stopped owner counts as gone: a sender
        that resumes after another gateway took its lock stands by instead of reporting beside it.

        One confirmation at a time: a beat and a goodbye that both ask share its answer, so answers
        cannot land out of order."""
        if self._confirming is None or self._confirming.done():
            self._confirming = asyncio.get_running_loop().create_task(self._confirm())
            # Unread when every caller was cancelled, the loop would log the error's text.
            self._confirming.add_done_callback(consume_detached_task_result)
        return await asyncio.shield(self._confirming)

    async def _confirm(self) -> bool:
        taking = self._submit(acquire_scoped_lock, _LOCK_SCOPE, self._target.url)
        try:
            acquired, _holder = await asyncio.shield(asyncio.wrap_future(taking))
        except asyncio.CancelledError:
            # Callers wait through a shield; this is the loop's shutdown, after which nothing on
            # it runs, so the thread releases, and only the thread: a watcher still waiting for
            # its last report must not release as well.
            was_sender, self._is_sender = self._is_sender, False
            taking.add_done_callback(lambda done: self._give_back_if_held(done, was_sender))
            raise
        except Exception as exc:  # health: allow BLE001 -- an unexpected error must not keep a stopped watcher's lock
            if not (self._stopped or isinstance(exc, OSError)):
                raise
            acquired = None
        if self._stopped:
            # run() left the release to this (see its finally). A respawned watcher clears _stopped
            # first and adopts the answer.
            if acquired or (acquired is None and self._is_sender):
                self._give_back()
            self._is_sender = False
            return False
        if acquired is None:
            # Permissions (gateway.status has logged the directory and its repair), a read-only or
            # full disk, a file where the directory goes. One fixed reason: the error's text is a path.
            # A sender keeps sending: no other gateway can take the lock from this directory either.
            if self._is_sender:
                return True
            self._stand_by(logging.WARNING, "the gateway lock directory is not usable (it must be writable "
                           "by this user, on a disk with free space)")
            return False
        self._is_sender = acquired
        if acquired:
            self._standing_by_for = None
        else:
            self._stand_by(logging.INFO, "another gateway on this machine is the sender")
        return acquired

    def _give_back(self) -> None:
        release_scoped_lock(_LOCK_SCOPE, self._target.url)

    def _give_back_if_held(self, taking: concurrent.futures.Future, was_sender: bool) -> None:
        """On the reporter's thread: the lock the confirmation took, or the one this sender held
        (the confirmation failed, but the lock file is still ours)."""
        if was_sender or (not taking.cancelled() and taking.exception() is None and taking.result()[0]):
            self._give_back()

    def _stand_by(self, level: int, why: str) -> None:
        """Say why this gateway is not the sender once per reason, not on every poll."""
        if why != self._standing_by_for:
            self._standing_by_for = why
            logger.log(level, "status report: %s; standing by", why)

    async def _next_report(self, kind: ReportKind, *, seq: Optional[int] = None) -> bytes:
        seq = next(self._seqs) if seq is None else seq
        source = await self._off_loop(self._read_scoped_source)
        return build_report(kind, seq=seq, boot_id=self.boot_id, source=source)

    def _read_scoped_source(self) -> Mapping[str, Any]:
        # The launch profile's home alone: the status is two files under it. Its secrets and its
        # terminal policy are left unbuilt, so a .env or config.yaml that cannot be read warns on no beat.
        with bind_state(scope_for_profile(self._launch_home), secrets={}, terminal=False):
            return self._read_source()

    def _wait_asked_for(self, outcome: Outcome) -> Optional[float]:
        """The wait a reply holds the sender off for, or None: a usable ``Retry-After`` on a throttle,
        the next step of the backoff on a rejection (counted here). Its end is kept: ``awake`` ends
        a quiet minute, never a wait the receiver asked for."""
        wait = None
        if outcome.kind == "throttled" and outcome.retry_after_s is not None:
            wait = min(outcome.retry_after_s, _RETRY_AFTER_MAX_S)
        elif outcome.kind == "rejected":
            self._rejections += 1
            wait = _REJECTED_BACKOFF_S[min(self._rejections - 1, len(_REJECTED_BACKOFF_S) - 1)]
        if wait is not None:
            self._held_off_until = max(self._held_off_until, time.time() + wait)
        return wait

    def _hold_after_goodbye(self, outcome: Outcome) -> None:
        """A goodbye is never retried, but a wait its reply asks for holds the next beat as it does
        after a beat. It moves the quiet minute's end, so a beat that was in flight and settles
        after this keeps it too."""
        wait = self._wait_asked_for(outcome)
        if wait is None:
            return
        self._receiver_holds_off = True
        # The end _wait_asked_for stamped, not a second clock reading: awake() restores the floor
        # from _held_off_until, which must not end before this.
        self._no_beat_before = max(self._no_beat_before, self._held_off_until)
        self._due_at = max(self._due_at, self._no_beat_before)

    def _settle(self, outcome: Outcome, body: bytes, *, retried: bool, after_goodbye: bool = False) -> None:
        """Set the next beat from how this one went. *after_goodbye*: a goodbye went out while this
        beat was in flight, and the machine may have frozen and woken before its reply came back."""
        now = time.time()
        if outcome.kind == "stored":
            self._rejections = 0
            # A stored reply without a usable Report-Interval sets the interval back: a receiver
            # that stops sending one gets the normal interval again without a gateway restart.
            told = outcome.report_interval_s
            self._interval_s = INTERVAL_S if told is None else min(max(told, INTERVAL_MIN_S), INTERVAL_MAX_S)
        asked = self._wait_asked_for(outcome)
        wait, held_off = (_jittered(self._interval_s), False) if asked is None else (asked, True)
        if outcome.kind == "failed" and not retried and not after_goodbye:
            # One quick retry of the same report, unless a goodbye has gone out since: its seq is
            # higher, so the receiver would drop the retry.
            wait, self._retry_body = _QUICK_RETRY_S, body
        self._receiver_holds_off = held_off
        # A goodbye that went out while this report was in flight keeps the next beat at the end of
        # its quiet minute, unless the receiver asked for a wait: at once if the machine froze and
        # woke before this reply came back.
        if after_goodbye and not held_off:
            self._due_at = self._no_beat_before
        else:
            self._due_at = max(now + wait, self._no_beat_before)
        changed, self._last_kind = outcome.kind != self._last_kind, outcome.kind
        level = logging.DEBUG if not changed else logging.INFO if outcome.kind == "stored" else logging.WARNING
        logger.log(level, "status report: %s (%s), next in %.0fs",
                   outcome.kind, outcome.status or "no reply", self._due_at - now)


def status_reporter_from_launch_env(environ: Optional[Mapping[str, str]] = None) -> Optional[StatusReporter]:
    """The reporter of this gateway, or None: the launch environment has no report URL, or this is
    a named profile's gateway. A machine that runs one gateway per profile starts them all from the
    same environment, so each would report; only the launch (default) profile's gateway does."""
    target = report_target_from_env(environ)
    if target is None:
        return None
    launch_home = get_process_hermes_home()  # launch profile, pre-identity
    if profile_name_for_home(launch_home) != "default":
        logger.info("status report: off for this gateway (only the default profile's gateway reports)")
        return None
    return StatusReporter(target, launch_home=launch_home)
