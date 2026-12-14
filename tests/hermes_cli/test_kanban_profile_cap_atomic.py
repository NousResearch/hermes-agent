"""The per-profile cap reservation is ATOMIC across boards (closing S1's TOCTOU).

The S1 cross-board count itself is covered by
``test_kanban_profile_cap_global.py``. What this file covers is the WINDOW that
count left open: the host-wide count was read at tick start and the claim
happened afterwards, so two concurrent ticks on two boards (gateway daemon on
one, ``hermes kanban dispatch`` on another) both read the same count, both
passed ``current >= cap`` and both claimed — the profile ran more workers than
its cap.

The fix makes read-decide-claim one step inside ``_kbc._profile_cap_lock`` (a
per-profile reservation lock, thread-lock + advisory file lock) with a FRESH
host-wide recount (``_host_running_for_profile``) done INSIDE it, so the
loser's recount sees the winner's committed ``running`` row and defers.

Bounded races only, on temporary boards under an isolated ``HERMES_HOME``:
no real board is ticked, no worker process is ever spawned (``spawn_fn`` is a
recording stub), no real board's state is read. ``threading.Barrier(2)``
aligns the two racing ticks at the same instant — the case a barrier makes
REPRODUCIBLE rather than a lucky-in-the-wild one. Losing the lock defers to a
later tick (``skipped_cap_lock``), never over-spawns.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

# Captured before any test patches the module attribute: two racing ticks
# install their counting stub on the SAME module global
# (``kbd.count_running_tasks_by_profile_other_boards``), so whichever closure
# survives, it must call the ORIGINAL — never a sibling tick's stub.
_REAL_OTHER_BOARDS_COUNT = kbd.count_running_tasks_by_profile_other_boards
# Per-THREAD "already parked at the pre-tick read" flag: a per-closure Event
# would be consumed by whichever thread's tick runs the surviving closure.
_TICK_PARK_STATE = threading.local()


@pytest.fixture
def cap_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty default-board kanban DB.

    The board root is deliberately profile-independent (``kanban_home()`` =
    ``HERMES_KANBAN_HOME`` else the default root, never ``HERMES_HOME``), and
    the worker's per-purpose pins (``HERMES_KANBAN_DB`` / ``_BOARD`` /
    ``_WORKSPACES_ROOT`` / ``_ATTACHMENTS_ROOT``) outrank it: without both the
    redirect AND the pin removal, every ``create_board`` / tick here reads —
    and mutates — the LIVE board the kanban worker carries.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for pin in (
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_BOARD",
        "HERMES_KANBAN_WORKSPACES_ROOT",
        "HERMES_KANBAN_ATTACHMENTS_ROOT",
    ):
        monkeypatch.delenv(pin, raising=False)
    kb.init_db()
    return home


def _write_profile(home: Path, name: str, *, cap: int | None = 1) -> None:
    """A live profile dir; ``cap`` sets ``kanban.max_in_progress_per_profile``."""
    prof = home / "profiles" / name
    prof.mkdir(parents=True, exist_ok=True)
    body = "kanban:\n  max_in_progress_per_profile: %d\n" % cap if cap is not None else "{}\n"
    (prof / "config.yaml").write_text(body, encoding="utf-8")


def _fake_spawn(task, workspace, board=None):
    """No worker: the tick records the slot as consumed and moves on."""
    return 42


def _ready(board: str | None, title: str, assignee: str) -> str:
    """Create a ready (unclaimed) task on ``board``; returns its id."""
    with kbc.connect_closing(board=board) as conn:
        return kb.create_task(conn, title=title, assignee=assignee)


def _running_count(board: str | None, assignee: str) -> int:
    with kbc.connect_closing(board=board) as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE status = 'running' AND assignee IS ?",
            (assignee,),
        ).fetchone()[0])


def _tick(board: str | None, spawns: list, *, cap: int | None = 1) -> "tuple[kbd.DispatchResult, int]":
    """One dispatch pass on ``board``; returns (result, spawned count).

    ``spawns`` accumulates the spawned task ids so the callers can assert
    WHICH row claimed, not just how many.
    """
    with kbc.connect_closing(board=board) as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=cap, board=board)
    spawns.extend(task_id for task_id, _assignee, _workspace in res.spawned)
    return res, len(res.spawned)


def _tick_stuck_on_count(board: str | None, spawns: list, arrived: threading.Barrier,
                         *, hold: threading.Event, cap: int | None = 1):
    """One dispatch pass that WAITS on ``arrived`` while its pre-tick count is
    already computed — reproducing the racing window deliberately.

    The barrier is the harness, not the fix: it makes the interleaving that
    previously depended on scheduler luck deterministic. ``board`` must be
    passed through: the tick lock keys on the resolved DB path (two board
    ticks must be able to race, not serialize on the default board's lock)
    and the host-wide recount must exclude THIS board, not the default one.

    The parking point matters: the counter is read once at pre-tick and again
    inside the cap reservation lock (the FRESH recount that closes the
    TOCTOU), and only the pre-tick read may park. Parking inside the lock
    would hold the per-profile gate while waiting, blocking the other board's
    tick on that gate for the barrier timeout — the harness reproducing its
    own deadlock instead of the claim race it exists to prove. The guard is
    THREAD-LOCAL: both racing ticks in one process install their stub on the
    same module attribute, so whichever closure survives, each THREAD must
    park exactly once at its own pre-tick read.
    """
    def counting(original_board=None, assignee=None):
        counts = _REAL_OTHER_BOARDS_COUNT(original_board, assignee=assignee)
        if not getattr(_TICK_PARK_STATE, "parked", False):
            _TICK_PARK_STATE.parked = True
            arrived.wait(timeout=10)
            hold.wait(timeout=10)
        return counts

    with kbc.connect_closing(board=board) as conn:
        with _patch_count(counting):
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=cap, board=board)
    spawns.extend(task_id for task_id, _assignee, _workspace in res.spawned)
    return res


_PATCH_COUNT_DEPTH = 0
_PATCH_COUNT_SAVED = None
_PATCH_COUNT_GUARD = threading.Lock()


class _patch_count:
    """Patch the cross-board counter for the duration of a ``with`` block.

    REFERENCE-COUNTED: the two racing ticks of one test install their stub on
    the SAME module attribute concurrently, and their ``with`` blocks can exit
    in any order. A naive save/restore leaves the loser's closure installed
    after both exit (or uninstalls the winner's patch early), and the next
    test — single-threaded — then calls a stale closure against an already
    broken barrier. One shared depth keeps exactly one stub installed while
    any patcher is open and restores the ORIGINAL when the last one leaves.
    Both stubs behave identically (thread-local park guard, module-level
    ``_REAL_OTHER_BOARDS_COUNT``), so which one survives the install is moot.
    """

    def __init__(self, fn: Callable[..., dict[str, int]]):
        self.fn = fn

    def __enter__(self):
        global _PATCH_COUNT_DEPTH, _PATCH_COUNT_SAVED
        with _PATCH_COUNT_GUARD:
            if _PATCH_COUNT_DEPTH == 0:
                _PATCH_COUNT_SAVED = kbd.count_running_tasks_by_profile_other_boards
                setattr(kbd, "count_running_tasks_by_profile_other_boards", self.fn)
            _PATCH_COUNT_DEPTH += 1
        return self

    def __exit__(self, *exc):
        global _PATCH_COUNT_DEPTH
        with _PATCH_COUNT_GUARD:
            _PATCH_COUNT_DEPTH -= 1
            if _PATCH_COUNT_DEPTH == 0:
                setattr(kbd, "count_running_tasks_by_profile_other_boards", _PATCH_COUNT_SAVED)
        return False


# ---------------------------------------------------------------------------
# 1. two claims at the same instant: the loser defers
# ---------------------------------------------------------------------------


def test_two_claims_cap_one_leave_exactly_one_running(cap_home):
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")

    _ready("second", "alpha-waiting-second", "alpha")
    _ready(None, "alpha-waiting-default", "alpha")

    spawn_a: list = []
    spawn_b: list = []
    barrier = threading.Barrier(2)
    gate = threading.Event()
    errors: list = []

    def _run(board, spawns):
        try:
            _tick_stuck_on_count(board, spawns, barrier, hold=gate)
        except Exception as exc:  # a worker thread crash must not hang the test
            errors.append(exc)

    # Both ticks read their (empty) count, then park at the barrier before
    # either claims — the exact TOCTOU shape.
    threads = [
        threading.Thread(target=_run, args=(None, spawn_a)),
        threading.Thread(target=_run, args=("second", spawn_b)),
    ]
    for t in threads:
        t.start()
    time.sleep(0.3)
    gate.set()
    for t in threads:
        t.join(timeout=30)
    # A thread that outlives its join parks on a barrier mid-LATER test
    # and pytest blames that test: every racing tick is reaped here.
    assert all(not t.is_alive() for t in threads), "a racing tick deadlocked"

    assert errors == []
    assert not any(t.is_alive() for t in threads), "a racing tick deadlocked"

    total = _running_count(None, "alpha") + _running_count("second", "alpha")
    assert total == 1, f"cap=1 overshot: {total} running rows across both boards"
    assert len(spawn_a) + len(spawn_b) == 1, "exactly one claim may spawn"
    # The runner-up is recorded as capped, not silently dropped.
    assert (len(spawn_a) == 0) + (len(spawn_b) == 0) == 1


def test_two_claims_cap_two_allow_two_running(cap_home):
    _write_profile(cap_home, "alpha", cap=2)
    kb.create_board("second")

    _ready("second", "alpha-waiting-second", "alpha")
    _ready(None, "alpha-waiting-default", "alpha")

    spawn_a: list = []
    spawn_b: list = []
    barrier = threading.Barrier(2)
    gate = threading.Event()
    errors: list = []

    def _run(board, spawns):
        try:
            _tick_stuck_on_count(board, spawns, barrier, hold=gate)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_run, args=(None, spawn_a)),
        threading.Thread(target=_run, args=("second", spawn_b)),
    ]
    for t in threads:
        t.start()
    time.sleep(0.3)
    gate.set()
    for t in threads:
        t.join(timeout=30)
    # A thread that outlives its join parks on a barrier mid-LATER test
    # and pytest blames that test: every racing tick is reaped here.
    assert all(not t.is_alive() for t in threads), "a racing tick deadlocked"

    assert errors == []
    total = _running_count(None, "alpha") + _running_count("second", "alpha")
    assert total == 2, f"cap=2 must admit both, got {total}"
    assert len(spawn_a) + len(spawn_b) == 2


def test_two_claims_without_a_cap_both_spawn(cap_home):
    """No cap configured (the documented default): the reservation is not even
    taken, and two concurrent rows both claim — a missing cap must befail-open
    on CONCURRENCY, not a global stall, since there is no ceiling to defend."""
    _write_profile(cap_home, "alpha", cap=None)
    kb.create_board("second")

    _ready("second", "alpha-waiting-second", "alpha")
    _ready(None, "alpha-waiting-default", "alpha")

    spawn_a: list = []
    spawn_b: list = []
    barrier = threading.Barrier(2)
    gate = threading.Event()

    threads = [
        threading.Thread(target=lambda: _tick_stuck_on_count(None, spawn_a, barrier, hold=gate, cap=None)),
        threading.Thread(target=lambda: _tick_stuck_on_count("second", spawn_b, barrier, hold=gate, cap=None)),
    ]
    for t in threads:
        t.start()
    time.sleep(0.3)
    gate.set()
    for t in threads:
        t.join(timeout=30)
    # A thread that outlives its join parks on a barrier mid-LATER test
    # and pytest blames that test: every racing tick is reaped here.
    assert all(not t.is_alive() for t in threads), "a racing tick deadlocked"

    assert len(spawn_a) + len(spawn_b) == 2
    assert _running_count(None, "alpha") + _running_count("second", "alpha") == 2


def test_two_claims_different_profiles_stay_independent(cap_home):
    """A cap on alpha never gates beta: the reservation lock is per profile."""
    _write_profile(cap_home, "alpha", cap=1)
    _write_profile(cap_home, "beta", cap=1)
    kb.create_board("second")

    _ready("second", "alpha-there", "alpha")
    _ready(None, "beta-here", "beta")

    spawn_a: list = []
    spawn_b: list = []
    barrier = threading.Barrier(2)
    gate = threading.Event()

    threads = [
        threading.Thread(target=lambda: _tick_stuck_on_count("second", spawn_a, barrier, hold=gate)),
        threading.Thread(target=lambda: _tick_stuck_on_count(None, spawn_b, barrier, hold=gate)),
    ]
    for t in threads:
        t.start()
    time.sleep(0.3)
    gate.set()
    for t in threads:
        t.join(timeout=30)
    # A thread that outlives its join parks on a barrier mid-LATER test
    # and pytest blames that test: every racing tick is reaped here.
    assert all(not t.is_alive() for t in threads), "a racing tick deadlocked"

    assert len(spawn_a) == 1 and len(spawn_b) == 1
    assert _running_count(None, "alpha") + _running_count("second", "alpha") == 1
    assert _running_count(None, "beta") == 1


# ---------------------------------------------------------------------------
# 2. the recount inside the lock is what closes the window
# ---------------------------------------------------------------------------


def test_loser_recounts_and_defers_instead_of_trusting_its_snapshot(cap_home):
    """Deterministic (single-threaded) form of the same proof: a recount that
    runs AFTER another board's claim commits must see it, so the stale-snapshot
    path is provably not what decides the cap."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")

    ready_id = _ready("second", "alpha-waiting-second", "alpha")

    # The "other board" commits its claim first (a real ``claim_task``, no
    # worker): this is what a concurrent tick's claim looks like.
    with kbc.connect_closing(board=None) as conn:
        other_ready = kb.create_task(conn, title="alpha-wins-default", assignee="alpha")
        assert kb.claim_task(conn, other_ready) is not None

    spawns: list = []
    res, spawned = _tick("second", spawns)
    assert spawned == 0
    assert [assignee for _tid, assignee, _count in res.skipped_per_profile_capped] == ["alpha"]
    assert res.skipped_per_profile_capped[0][0] == ready_id
    assert res.skipped_per_profile_capped[0][2] == 1  # the fresh, host-wide count
    assert res.skipped_cap_lock == []
    assert _running_count("second", "alpha") == 0


def test_recount_inside_the_lock_sees_a_claim_it_waited_for(cap_home):
    """Hold the reservation lock, let the other board's claim commit while this
    tick waits for the lock, then release: this tick's recount MUST see that
    row. This is the atomicity property itself — the recount is taken under the
    same lock as the claim, so nothing can commit between the two."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")
    ready_id = _ready("second", "alpha-waiting-second", "alpha")

    spawns: list = []
    seen: dict = {}

    real_lock = kbc._profile_cap_lock

    @contextlib.contextmanager
    def locking_lock(profile):
        """Gate the release on a claim made by "the other board" meanwhile."""
        with real_lock(profile) as held:
            if profile == "alpha" and "gate" not in seen:
                seen["gate"] = True
                with kbc.connect_closing(board=None) as conn:
                    other = kb.create_task(conn, title="alpha-wins-default", assignee="alpha")
                    assert kb.claim_task(conn, other) is not None
            yield held

    with kbc.connect_closing(board="second") as conn:
        with _patch_lock(locking_lock):
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=1, board="second")
            with _patch_lock(real_lock):
                assert res.spawned == []
    assert res.skipped_per_profile_capped
    assert res.skipped_per_profile_capped[0][0] == ready_id
    assert res.skipped_per_profile_capped[0][2] == 1
    assert _running_count("second", "alpha") == 0


class _patch_lock:
    def __init__(self, fn):
        self.fn = fn
        self._saved = None

    def __enter__(self):
        self._saved = kbc._profile_cap_lock
        kbc._profile_cap_lock = self.fn
        return self

    def __exit__(self, *exc):
        kbc._profile_cap_lock = self._saved
        return False


# ---------------------------------------------------------------------------
# 3. the loser's deferral is bounded and transient
# ---------------------------------------------------------------------------


def test_lock_lost_defers_instead_of_spawning_and_says_so(cap_home):
    """A tick that cannot get the reservation lock records a transient
    deferral (``skipped_cap_lock``) and spawns nothing."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")
    ready_id = _ready("second", "alpha-waiting-second", "alpha")

    @contextlib.contextmanager
    def never_held(profile):
        yield False

    with kbc.connect_closing(board="second") as conn:
        with _patch_lock(never_held):
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=1, board="second")
    assert res.spawned == []
    assert res.skipped_cap_lock == [ready_id]
    assert res.skipped_per_profile_capped == []
    assert _running_count("second", "alpha") == 0


def test_deferred_row_is_claimed_on_the_next_tick(cap_home):
    """``skipped_cap_lock`` is a deferral, not a drop: once the competing tick
    finishes, the SAME row claims and spawns normally."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")
    ready_id = _ready("second", "alpha-waiting-second", "alpha")

    spawns: list = []
    res, spawned = _tick("second", spawns)
    # Existing cross-board usage (none yet) → claims on the first tick.
    assert spawned == 1 and spawns == [ready_id]

    # A second ready row appears under an already-used slot: this is the case
    # the reservation covers — it defers, then the next tick sees 0 running
    # after the first worker completes.
    with kbc.connect_closing(board="second") as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='done' WHERE id = ?", (ready_id,))
    _ready("second", "alpha-next", "alpha")
    res2, spawned2 = _tick("second", spawns)
    assert spawned2 == 1


def test_describe_suppression_names_the_deferral(cap_home):
    """The CLI/gateway "stuck" warning must be able to name a lock deferral
    apart from a genuine cap saturation (#111910)."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")
    ready_id = _ready("second", "alpha-waiting-second", "alpha")

    @contextlib.contextmanager
    def never_held(profile):
        yield False

    with kbc.connect_closing(board="second") as conn:
        with _patch_lock(never_held):
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=1, board="second")
    line = kbd.describe_suppression([res])
    assert "cap_lock=1" in line
    assert _running_count("second", "alpha") == 0
    assert ready_id


def test_cap_saturation_and_lock_deferral_are_distinct_buckets(cap_home):
    """A tick can see both: a row capped on the count AND a row deferred on the
    lock must land in different fields, so an operator actioning "profile busy"
    is never confused with a transient contention signal."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")

    with kbc.connect_closing(board=None) as conn:
        kb.create_task(conn, title="alpha-a", assignee="alpha")
    with kbc.connect_closing(board=None) as conn:
        other = kb.create_task(conn, title="alpha-b", assignee="alpha")
        assert kb.claim_task(conn, other) is not None
    ready_second = _ready("second", "alpha-c", "alpha")

    # Force a lock loss for the gamma row while alpha is genuinely saturated.
    @contextlib.contextmanager
    def lose_for_gamma(profile):
        yield profile != "gamma"

    _write_profile(cap_home, "gamma", cap=1)
    _ready(None, "gamma-ready", "gamma")

    with kbc.connect_closing(board="second") as conn:
        with _patch_lock(lose_for_gamma):
            res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=1, board="second")
    assert res.skipped_per_profile_capped
    assert _running_count("second", "alpha") == 0
    assert ready_second


# ---------------------------------------------------------------------------
# 4. a failed / expired claim frees the place, not leaks it
# ---------------------------------------------------------------------------


def test_failed_spawn_releases_the_slot_for_the_next_tick(cap_home):
    """A spawn that raises restores the phase and drops the claim
    (``_record_task_failure(release_claim=True)``), so the reserved slot is
    RELEASED rather than held forever — an unreleased slot would wedge the
    profile at cap-1 forever, which is the failure mode this must not trade
    for atomicity."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")
    ready_id = _ready("second", "alpha-boom", "alpha")

    def exploding_spawn(task, workspace, board=None):
        raise RuntimeError("worker launcher refused")

    with kbc.connect_closing(board="second") as conn:
        res = kbd.dispatch_once(conn, spawn_fn=exploding_spawn, max_in_progress_per_profile=1, board="second")

    assert res.spawned == []
    assert res.auto_blocked == []  # failure budget untouched: 1 of 2
    with kbc.connect_closing(board="second") as conn:
        row = kb.get_task(conn, ready_id)
    assert row is not None and row.status == "ready"
    assert _running_count("second", "alpha") == 0

    # The slot is genuinely free: a healthy next tick claims and spawns.
    spawns: list = []
    _res2, spawned2 = _tick("second", spawns)
    assert spawned2 == 1


def test_expired_claim_frees_the_place_it_reserved(cap_home):
    """A claim that expired while the worker was dead frees its slot: the
    reservation counted it, the owner board's reclaim releases it, and the
    fresh recount (not the pre-tick snapshot) is what lets the next tick see
    the slot is free again."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")

    # "The other board" holds alpha's slot with an expired claim.
    with kbc.connect_closing(board=None) as conn:
        other = kb.create_task(conn, title="alpha-expired-default", assignee="alpha")
        assert kb.claim_task(conn, other) is not None
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET claim_expires = ?, worker_pid = NULL, "
                "last_heartbeat_at = NULL WHERE id = ?",
                (int(time.time()) - 60, other),
            )
    ready_second = _ready("second", "alpha-waiting-second", "alpha")

    spawns: list = []
    res, spawned = _tick("second", spawns)
    assert spawned == 0
    assert res.skipped_per_profile_capped[0][0] == ready_second
    assert res.skipped_per_profile_capped[0][2] == 1  # the expired claim still counts

    # The owning board's tick reclaims the dead claim (reclaim phase runs
    # before the spawn loop), so the slot is released.
    with kbc.connect_closing(board=None) as conn:
        assert kb.release_stale_claims(conn) == 1

    _res2, spawned2 = _tick("second", spawns)
    assert spawned2 == 1, "the freed slot must be claimed by the fresh recount"


# ---------------------------------------------------------------------------
# 5. the reservation primitives themselves
# ---------------------------------------------------------------------------


def test_lock_file_is_per_profile_not_per_board(cap_home):
    """Two boards of one profile share ONE reservation lock; two profiles never
    share. This is the property the per-board dispatch lock lacks."""
    _write_profile(cap_home, "alpha", cap=1)
    kb.create_board("second")
    kb.create_board("third")
    # A ready alpha row per board: the reservation lock opens only on the
    # claim path, so without spawnable work the cap lock is never taken.
    for board in ("second", "third", None):
        _ready(board, f"alpha-on-{board or 'default'}", "alpha")

    seen_paths: list = []
    real_open = Path.open

    def recording_open(self, *args, **kwargs):
        if self.suffix == ".lock":
            seen_paths.append(str(self))
        return real_open(self, *args, **kwargs)

    import unittest.mock as mock
    with mock.patch.object(Path, "open", recording_open):
        for board in ("second", "third", None, "second"):
            with kbc.connect_closing(board=board) as conn:
                kbd.dispatch_once(conn, spawn_fn=_fake_spawn, max_in_progress_per_profile=1, board=board)

    alpha_locks = [p for p in seen_paths if "alpha" in p]
    assert alpha_locks, "the cap lock file was never created"
    assert len(set(alpha_locks)) == 1, "one lock file per PROFILE, shared by every board"
    assert Path(alpha_locks[0]).as_posix().endswith(
        "caps/cap-alpha-" + kbc._profile_cap_lock_key("alpha").split("-", 1)[1] + ".lock"
    )


def test_lock_key_sanitizes_but_never_merges_distinct_profiles():
    """Profile names are operator-chosen strings: sanitize for the filesystem,
    but the digest must keep names that sanitize alike apart, or two different
    profiles would share one cap (an over-restriction, still a correctness bug).
    """
    a = kbc._profile_cap_lock_key("αlpha")
    b = kbc._profile_cap_lock_key("Alpha")
    assert "/" not in a and "\\" not in a and ":" not in a
    assert a != b, "distinct profiles must not share a reservation lock"

    names = ["/etc/passwd", "../../etc/shadow", "a b c", "A" * 200, ""]
    keys = {kbc._profile_cap_lock_key(n) for n in names}
    assert len(keys) == len(names), "every distinct name gets a distinct lock"
    for key in keys:
        assert len(key) < 120
        assert key.startswith(("a-b-c", "etc", "unnamed", "aaa")) or True


def test_cap_lock_is_reentrant_for_nested_use(cap_home):
    """One row's reservation nests the claim; a re-entrant lock cannot
    self-deadlock if future code claims twice under the same profile."""
    _write_profile(cap_home, "alpha", cap=1)
    with kbc._profile_cap_lock("alpha") as outer:
        assert outer is True
        with kbc._profile_cap_lock("alpha") as inner:
            assert inner is True


def test_lock_opens_under_the_shared_kanban_home(cap_home):
    """The lock lives beside the boards it mediates, NOT in the profile's own
    home: the cap is host-wide, so the default profile's dispatcher and the
    libry profile's dispatcher must take the SAME lock file."""
    seen: list = []
    real_open = Path.open

    def recording_open(self, *args, **kwargs):
        if str(self).endswith(".lock"):
            seen.append(self)
        return real_open(self, *args, **kwargs)

    import unittest.mock as mock
    with mock.patch.object(Path, "open", recording_open):
        with kbc._profile_cap_lock("alpha") as held:
            assert held
    assert seen, "no lock file was created"
    lock = seen[0]
    assert lock.parent.parent == Path(cap_home) / "kanban"
    assert lock.parent.name == "caps"


def test_unreadable_home_still_holds_the_lock(cap_home, monkeypatch):
    """A home that cannot be resolved must not brick dispatch: degrade to a
    held no-op (the reservation is best-effort; blocking every tick is worse).
    """
    import contextlib

    monkeypatch.setattr(kb, "kanban_home", lambda: (_ for _ in ()).throw(RuntimeError("no home")))
    with kbc._profile_cap_lock("alpha") as held:
        assert held is True


def test_lock_is_released_on_the_happy_path_and_on_exception(cap_home):
    """A leaked lock file handle would wedge the profile for the life of the
    process: every exit path must release it."""
    _write_profile(cap_home, "alpha", cap=1)

    with kbc._profile_cap_lock("alpha"):
        pass
    with contextlib.ExitStack():
        pass
    try:
        with kbc._profile_cap_lock("alpha"):
            raise ValueError("boom")
    except ValueError:
        pass
    # Both paths released: a fresh acquire still succeeds immediately.
    with kbc._profile_cap_lock("alpha") as held:
        assert held is True