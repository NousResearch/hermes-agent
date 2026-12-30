"""The pre-update gateway pause must not sit out its whole wait for background processes that
have already run longer than that wait (a server an agent left running for days): they cannot
finish inside it, so the update is only delayed, with the Desktop closed meanwhile.

Stdlib ``unittest`` so it runs with or without pytest:
    python -m unittest tests.hermes_cli.test_update_pause_outlasting_processes -v
"""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from hermes_cli import update_cancel_gate, update_cmd_posix_pause as pause, update_pause_record
from hermes_cli.update_cmd_drain_report import held_only_by_outlasting_processes

PID = 99999
OLD_PROCESS = {"kind": "process", "process_id": "proc_1", "pid": 2639, "exited": False, "elapsed_s": 164350.0}
YOUNG_PROCESS = {**OLD_PROCESS, "process_id": "proc_2", "elapsed_s": 20.0}
CHAT_TURN = {"kind": "chat", "session": "agent:main:local:dm:x", "pid": PID, "elapsed_s": 3500.0}


def _write_state(home: Path, work, *, pid=PID, state="draining") -> None:
    (home / "gateway_state.json").write_text(
        json.dumps({"pid": pid, "gateway_state": state, "active_work": work}), encoding="utf-8")


class HeldOnlyByOutlastingProcesses(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def held(self, work, **state) -> bool:
        _write_state(self.home, work, **state)
        return held_only_by_outlasting_processes(self.home, PID, budget_s=115.0)

    def test_processes_older_than_the_wait_do_not_hold_it(self):
        self.assertTrue(self.held([OLD_PROCESS, {**OLD_PROCESS, "elapsed_s": 115.0}]))

    def test_any_other_live_work_keeps_the_wait(self):
        for unit in (CHAT_TURN, YOUNG_PROCESS, {**OLD_PROCESS, "exited": True},
                     {"kind": "process", "process_id": "no-age"}, {**OLD_PROCESS, "elapsed_s": "soon"},
                     {"kind": "delegation", "elapsed_s": 9000.0}, {"kind": "cron", "elapsed_s": 9000.0}, "garbage"):
            with self.subTest(unit=unit):
                self.assertFalse(self.held([OLD_PROCESS, unit]))

    def test_an_idle_or_unreported_gateway_keeps_the_wait(self):
        for work in ([], None):
            with self.subTest(work=work):
                self.assertFalse(self.held(work))

    def test_another_gateways_record_or_one_not_draining_proves_nothing(self):
        self.assertFalse(self.held([OLD_PROCESS], pid=PID + 1))
        self.assertFalse(self.held([OLD_PROCESS], state="running"))

    def test_a_missing_or_torn_record_keeps_the_wait(self):
        self.assertFalse(held_only_by_outlasting_processes(self.home, PID, budget_s=115.0))
        (self.home / "gateway_state.json").write_text("{not json", encoding="utf-8")
        self.assertFalse(held_only_by_outlasting_processes(self.home, PID, budget_s=115.0))

    def test_an_unbounded_wait_is_never_cut_short(self):
        _write_state(self.home, [OLD_PROCESS])
        self.assertFalse(held_only_by_outlasting_processes(self.home, PID, budget_s=float("inf")))


class StopGatewaysWait(unittest.TestCase):
    """``_stop_gateways`` against a gateway that acknowledged the pause and stays alive."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.left: list = []
        for target, attr, value in (
            (update_pause_record, "mark_stop_sent", lambda *_a, **_kw: None),
            (update_cancel_gate, "record_pause_targets", lambda *_a, **_kw: None),
            (update_cancel_gate, "is_cancel_requested", lambda *_a, **_kw: False),
            (pause, "_alive", lambda pid, _ct=None: True),
            (pause, "_leave_running", lambda _token, entries: self.left.extend(e["pid"] for e in entries)),
        ):
            patcher = mock.patch.object(target, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("gateway.control_socket.pause_gateway_for_update",
                             lambda home: {"pausing": True, "already_stopping": False, "pid": PID})
        patcher.start()
        self.addCleanup(patcher.stop)

    def stop(self, budget: float) -> tuple[str, float]:
        entry = {"pid": PID, "home": str(self.home), "kind": "launchd", "label": "ai.hermes.gateway"}
        started = time.monotonic()
        with mock.patch.object(pause, "_drain_budget", lambda: budget), self.assertRaises(pause.PauseRefused) as caught:
            pause._stop_gateways({}, [entry])
        return str(caught.exception), time.monotonic() - started

    def test_old_background_processes_end_the_wait_at_once(self):
        _write_state(self.home, [OLD_PROCESS])
        message, took = self.stop(budget=60.0)
        self.assertLess(took, 5.0, "the pause sat out a wait no unit could finish inside")
        self.assertIn("held only by background processes", message)
        self.assertEqual(self.left, [PID], "the gateway must keep running with its restart pending")

    def test_a_live_chat_turn_still_gets_the_whole_wait(self):
        _write_state(self.home, [OLD_PROCESS, CHAT_TURN])
        message, took = self.stop(budget=1.0)
        self.assertGreaterEqual(took, 1.0)
        self.assertIn("still running live work past the 1s wait", message)
        self.assertEqual(self.left, [PID])

    def test_an_already_stopping_gateway_is_waited_on_and_disarmed(self):
        _write_state(self.home, [OLD_PROCESS])
        polls = iter((True, True, False))
        disarmed: list = []
        entry = {"pid": PID, "home": str(self.home), "kind": "launchd", "label": "ai.hermes.gateway"}
        with (
            mock.patch(
                "gateway.control_socket.pause_gateway_for_update",
                lambda home: {"pausing": False, "already_stopping": True, "pid": PID},
            ),
            mock.patch.object(pause, "_alive", lambda pid, _ct=None: next(polls, False)),
            mock.patch.object(pause, "_disarm", lambda e: disarmed.append(e["pid"])),
            mock.patch.object(pause, "_drain_budget", lambda: 5.0),
        ):
            pause._stop_gateways({}, [entry])
        self.assertEqual(disarmed, [PID], "an already-stopping gateway must exit and disarm its supervisor")
        self.assertEqual(self.left, [], "an already-stopping gateway must not be left running")


if __name__ == "__main__":
    unittest.main()
