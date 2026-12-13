#!/usr/bin/env python3
"""A failed spawn must consume the tick's spawn slot: the cap bounds CLAIMS.

Regression test for t_c90bdf61. On 2026-12-13 11:14:03 five ready cards were all
claimed inside ONE dispatch tick while ``kanban.max_in_progress: 1`` was in
force (run ids 518-522, one lock ``copic:19012``), because every spawn raised
and ``_dispatch_lane_task`` returned False on the failure path. The lane loop
therefore never advanced ``spawned``, so it walked the whole ready lane:
claim -> spawn_failed -> release -> next row. Each card paid a run row, a
``claimed`` event and one unit of its retry budget for a spawn that never
started; six ticks later all four were ``gave_up``.

The real trigger was environmental (the MSIX update finished mid-tick and the
interpreter the gateway would exec had been removed), but the fan-out is the
dispatcher's own defect: ``max_in_progress`` is documented and operated as a
cap on concurrent work, and a claim that is immediately released is still a
claim (a run row, an event, a retry tick, a workspace on disk).

Run with the payload interpreter (no pytest on this box):

    PAYLOAD="C:/Program Files/WindowsApps/NousResearch.HermesBundled_<ver>_x64__e60prshbsznhj/app/resources/agent-payload"
    cd "$PAYLOAD/hermes-agent"
    PYTHONPYCACHEPREFIX=<scratch>/pycache \
    PYTHONPATH="<shadow>;$PAYLOAD/hermes-agent;$PAYLOAD/venv/Lib/site-packages" \
      "$PAYLOAD/tools/python-3.14.9+20261021-win32-x64/python.exe" \
      "$LOCALAPPDATA/hermes/scripts/test_kanban_dispatch_claim_storm.py"

``<shadow>`` holds a writable copy of ``hermes_cli/`` with the fix applied;
without it the suite runs against the read-only payload and the storm tests
fail, which is the point. PYTHONPYCACHEPREFIX is load-bearing: a copied
``__pycache__`` can shadow an edited module (same size, restored mtime).

Everything runs against a throwaway HERMES_HOME under the temp dir. The live
board is never opened: a kanban worker session exports
HERMES_KANBAN_DB/HERMES_KANBAN_BOARD which would otherwise pin every path to
the real board, so both are dropped here and the resolved path is asserted to
sit under the temp home before any row is touched.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

# --- isolated home, set BEFORE importing the CLI modules ---------------------
_TMP = tempfile.mkdtemp(prefix="kbstorm-")
for _var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_WORKSPACES_ROOT",
             "HERMES_KANBAN_ATTACHMENTS_ROOT"):
    os.environ.pop(_var, None)
os.environ["HERMES_HOME"] = _TMP
for _name in ("coder", "reviewer"):
    _pdir = os.path.join(_TMP, "profiles", _name)
    os.makedirs(_pdir, exist_ok=True)
    with open(os.path.join(_pdir, "profile.yaml"), "w", encoding="utf-8") as _fh:
        _fh.write(f"description: test profile {_name}\n")

from hermes_cli import kanban_db as kb          # noqa: E402
from hermes_cli import kanban_db_connect as kbc  # noqa: E402
from hermes_cli import kanban_db_dispatch as kbd  # noqa: E402


def _assert_sandboxed(path) -> None:
    resolved = str(path).replace("\\", "/").lower()
    root = _TMP.replace("\\", "/").lower()
    if not resolved.startswith(root):
        raise AssertionError(
            f"refusing to run: kanban path {path!r} is outside the temp home {_TMP!r}. "
            "A HERMES_KANBAN_DB pin from the worker session leaked through."
        )


_assert_sandboxed(kb.kanban_db_path())

# The exact exception Popen raised on the live board at 2026-12-13 11:14:03
# (sys.executable removed by the in-place update); the dispatcher re-raised it
# as "`hermes` executable not found on PATH".
_SPAWN_ERROR = FileNotFoundError(2, "The system cannot find the file specified")


class ClaimStormBase(unittest.TestCase):
    """Fresh default board per test, plus the counters the storm shows up in."""

    board = None

    def setUp(self) -> None:
        # The repo's conftest re-points HERMES_HOME at pytest's tmp dir for every
        # test; this module keeps its own throwaway home (asserted below) so the
        # live board is never opened.
        os.environ["HERMES_HOME"] = _TMP
        self._live_dbs = []
        self._procs = []
        self._wipe_home()
        home = kbc.init_db(board=self.board)
        _assert_sandboxed(home)
        self.conn = kbc.connect(board=self.board)
        self._live_dbs.append(self.conn)
        # Deterministic memory guard: the derived cap / pressure must not depend
        # on this host's RAM.
        self._orig_sample = kbd._system_memory_sample
        kbd._system_memory_sample = lambda sample=None: {}

    @staticmethod
    def _wipe_home() -> None:
        for name in ("kanban.db", "kanban.db-wal", "kanban.db-shm"):
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(_TMP, name))
        shutil.rmtree(os.path.join(_TMP, "kanban"), ignore_errors=True)

    def tearDown(self) -> None:
        kbd._system_memory_sample = self._orig_sample
        for p in self._procs:
            p.kill()
            with contextlib.suppress(Exception):
                p.wait(timeout=5)
        for conn in self._live_dbs:
            with contextlib.suppress(Exception):
                conn.close()

    # -- fixtures -----------------------------------------------------------
    def make_task(self, title: str, *, assignee="coder") -> str:
        return kb.create_task(self.conn, title=title, assignee=assignee)

    def failing_spawn(self):
        """spawn_fn that fails the way a mid-update interpreter loss fails."""
        def _spawn(task, workspace, board):
            raise _SPAWN_ERROR
        return _spawn

    def live_spawn(self):
        """spawn_fn returning a genuinely live pid so the reclaim phase leaves the row running."""
        def _spawn(task, workspace, board):
            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            self._procs.append(proc)
            return proc.pid
        return _spawn

    # -- counters -----------------------------------------------------------
    def claim_events(self) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM task_events WHERE kind = 'claimed'").fetchone()[0])

    def run_rows(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0])

    def spawn_failed_rows(self) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE status = 'spawn_failed'").fetchone()[0])

    def failure_count(self, task_id: str) -> int:
        return int(self.conn.execute(
            "SELECT consecutive_failures FROM tasks WHERE id = ?", (task_id,)).fetchone()[0])

    def statuses(self) -> dict:
        return {r["id"]: r["status"] for r in self.conn.execute("SELECT id, status FROM tasks")}


class TestFailedSpawnDoesNotClaimTheLane(ClaimStormBase):
    """t_c90bdf61: one tick at cap 1 must create at most ONE claim."""

    def test_five_ready_cards_at_cap_one_make_one_claim(self):
        ids = [self.make_task(f"ready {i}") for i in range(5)]

        res = kbd.dispatch_once(self.conn, max_in_progress=1, spawn_fn=self.failing_spawn())

        self.assertEqual([], res.spawned, "the spawn failed; nothing was spawned")
        self.assertEqual(1, self.claim_events(),
                         f"cap 1 must allow exactly 1 claim per tick, got {self.claim_events()} "
                         "claims for 5 ready cards (the 11:14:03 storm)")
        self.assertEqual(1, self.run_rows(),
                         f"a failed spawn must not leave a run row per ready card, got {self.run_rows()}")
        self.assertEqual(1, self.spawn_failed_rows())
        self.assertEqual(1, len(res.spawn_failed),
                         "the tick must name the card whose spawn failed")
        statuses = self.statuses()
        self.assertEqual({"ready"}, set(statuses.values()),
                         f"every card must stay ready after a failed spawn, got {statuses}")
        claimed_id = res.spawn_failed[0][0]
        self.assertIn(claimed_id, ids)
        self.assertEqual(1, self.failure_count(claimed_id),
                         "the card that was really tried pays one failure")
        for tid in ids:
            if tid != claimed_id:
                self.assertEqual(0, self.failure_count(tid),
                                 f"{tid} was never tried; it must not spend retry budget")

    def test_each_tick_makes_one_claim_then_the_breaker_moves_on(self):
        """Bounded per tick, not frozen forever: one claim per tick, the card pays
        one failure per tick, and at the failure limit it is auto-blocked so the
        next tick takes the next card — never a whole-lane claim per tick."""
        for i in range(3):
            self.make_task(f"ready {i}")
        spawn = self.failing_spawn()

        seen = []
        for _ in range(3):
            res = kbd.dispatch_once(self.conn, max_in_progress=1, failure_limit=2,
                                    spawn_fn=spawn)
            self.assertEqual(1, len(res.spawn_failed), f"one claim per tick, got {res.spawn_failed}")
            seen.append(res.spawn_failed[0][0])

        self.assertEqual(3, self.claim_events(), "3 ticks at cap 1 = 3 claims, never 3 per tick")
        self.assertEqual(2, self.failure_count(seen[0]),
                         "the retried card pays one failure per tick up to the limit")
        self.assertEqual("blocked", self.statuses()[seen[0]],
                         "at the failure limit the card is auto-blocked, not retried forever")
        self.assertEqual(seen[0], seen[1], "the same card is retried up to the failure limit")
        self.assertNotEqual(seen[0], seen[2],
                            f"after the breaker the next tick takes the next card, saw {seen}")

    def test_cap_two_allows_two_claims_not_five(self):
        for i in range(5):
            self.make_task(f"ready {i}")

        res = kbd.dispatch_once(self.conn, max_in_progress=2, spawn_fn=self.failing_spawn())

        self.assertEqual(2, len(res.spawn_failed), f"cap 2, got {res.spawn_failed}")
        self.assertEqual(2, self.claim_events())

    def test_pending_review_guard_does_not_bypass_the_cap(self):
        """max_spawn alone has the same defect shape: the budget must bound claims."""
        for i in range(4):
            self.make_task(f"ready {i}")

        res = kbd.dispatch_once(self.conn, max_spawn=1, spawn_fn=self.failing_spawn())

        self.assertEqual(1, len(res.spawn_failed), f"max_spawn=1, got {res.spawn_failed}")
        self.assertEqual(1, self.claim_events())

    def test_workspace_failure_also_consumes_the_slot(self):
        """The other post-claim failure path (workspace resolution) must count too."""
        for i in range(4):
            self.make_task(f"ready {i}")
        orig = kbd._kbw.resolve_workspace

        def _boom(task, *, board=None):
            raise OSError("workspace unavailable")

        kbd._kbw.resolve_workspace = _boom
        try:
            res = kbd.dispatch_once(self.conn, max_in_progress=1, spawn_fn=self.live_spawn())
        finally:
            kbd._kbw.resolve_workspace = orig

        self.assertEqual(1, len(res.spawn_failed), f"cap 1, got {res.spawn_failed}")
        self.assertEqual(1, self.claim_events())

    def test_stuck_warning_names_the_spawn_failure(self):
        """A tick that claimed and failed must not look like a silent zero-spawn tick."""
        self.make_task("ready")
        res = kbd.dispatch_once(self.conn, max_in_progress=1, spawn_fn=self.failing_spawn())

        described = kbd.describe_suppression([res])
        self.assertIn("spawn_failed=1", described,
                      f"the 'dispatcher stuck' warning must name the failed spawn, got {described!r}")


class TestSuccessfulSpawnsUnchanged(ClaimStormBase):
    """The fix must not spend the budget on rows that merely got skipped."""

    def test_cap_one_still_spawns_one_per_tick(self):
        for i in range(3):
            self.make_task(f"ready {i}")
        spawn = self.live_spawn()

        res = kbd.dispatch_once(self.conn, max_in_progress=1, spawn_fn=spawn)
        self.assertEqual(1, len(res.spawned), f"cap 1 but spawned {res.spawned}")
        self.assertEqual([], res.spawn_failed)

        res2 = kbd.dispatch_once(self.conn, max_in_progress=1, spawn_fn=spawn)
        self.assertEqual([], res2.spawned, "the running worker must hold the cap")

    def test_skipped_rows_do_not_consume_the_budget(self):
        """An unassigned card skipped *before* the claim must not eat a slot."""
        unassigned = self.make_task("no owner", assignee=None)
        first = self.make_task("first")
        second = self.make_task("second")
        spawn = self.live_spawn()

        res = kbd.dispatch_once(self.conn, max_in_progress=2, spawn_fn=spawn)

        self.assertEqual({first, second}, {t for (t, _a, _w) in res.spawned},
                         f"both spawnable cards must get their slots, got {res.spawned}")
        self.assertEqual([unassigned], res.skipped_unassigned,
                         "a row skipped before the claim must still be reported and cost no slot")


if __name__ == "__main__":
    import hermes_cli as _hermes_cli_pkg
    print(f"hermes_cli code root: {os.path.dirname(_hermes_cli_pkg.__file__)}", flush=True)
    print(f"dispatch module:      {kbd.__file__}", flush=True)
    unittest.main(verbosity=2)
