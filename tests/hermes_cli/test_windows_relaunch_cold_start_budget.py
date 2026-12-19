"""Windows update verification must allow the gateway's supported cold-start budget.

The process enters gateway.run well before its verified PID/lock identity is
published. A slow cold import must not become a failed restart and a second
--replace launch. This suite is stdlib-only so it also runs in release envs.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from hermes_cli import update_cmd_windows as windows
from hermes_startup_watchdog import DEFAULT_STARTUP_WATCHDOG_TIMEOUT_S


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.now > 1000:
            raise AssertionError("unbounded readiness poll")


class WindowsColdStartBudgetTests(unittest.TestCase):
    def test_normal_start_returns_without_waiting_out_the_budget(self):
        clock = Clock()
        with patch.object(windows, "_time", clock):
            deadline = windows._relaunch_verify_timeout_s({}, [], lambda _pid: False)
            ready = windows._poll_until_ready(
                [(("profile", "default"), lambda _scan: [4242], True)],
                deadline, set(), respawn_window=windows._RELAUNCH_VERIFY_TIMEOUT_S,
            )
        self.assertEqual(ready, {("profile", "default"): [4242]})
        self.assertLess(clock.now, 3)

    def test_flapping_process_is_not_credited(self):
        clock = Clock()
        with patch.object(windows, "_time", clock):
            ready = windows._poll_until_ready(
                [(("profile", "default"),
                  lambda _scan: [4242] if int(clock.now) % 2 == 0 else [], True)],
                5, set(), respawn_window=3,
            )
        self.assertEqual(ready, {})
        self.assertLess(clock.now, 14)

    def test_cold_start_identity_published_after_old_timeout_is_verified(self):
        clock = Clock()
        # A real cold start entered gateway.run ~68s after the restart stage;
        # its verified PID identity was not published until another 25s elapsed.
        def probe(_scan):
            return [4242] if clock.now >= 95 else []

        token = {"profiles": {"default": 123}, "unmapped": []}
        with patch.object(windows, "_time", clock), \
             patch("gateway.status._pid_exists", return_value=False), \
             patch("hermes_cli.profiles.get_profile_dir", return_value="unused-test-home"), \
             patch("hermes_cli.gateway_windows._live_gateway_pids", side_effect=lambda **_kw: probe(None)), \
             patch("hermes_cli.gateway_windows._write_start_attestation"):
            windows._verify_relaunched_gateways_alive(token, {"default": 123}, [])
        self.assertEqual(token["relaunched_profiles"], ["default"])
        self.assertEqual(token["profiles"], {})
        self.assertGreaterEqual(clock.now, 95 + windows._READY_CONFIRM_S)

    def test_dead_gateway_still_has_a_finite_failure_deadline(self):
        clock = Clock()
        with patch.object(windows, "_time", clock):
            deadline = windows._relaunch_verify_timeout_s({"default": 123}, [], lambda _pid: False)
            ready = windows._poll_until_ready(
                [(("profile", "default"), lambda _scan: [], True)],
                deadline, set(), respawn_window=windows._RELAUNCH_VERIFY_TIMEOUT_S,
            )
        self.assertEqual(ready, {})
        self.assertLessEqual(clock.now, DEFAULT_STARTUP_WATCHDOG_TIMEOUT_S +
                             windows._RELAUNCH_VERIFY_TIMEOUT_S + 1)

    def test_old_process_wait_is_additional_to_cold_start(self):
        from hermes_cli.gateway import GATEWAY_RESTART_WATCHER_TIMEOUT_S
        actual = windows._relaunch_verify_timeout_s({"default": 123}, [], lambda _pid: True)
        self.assertGreaterEqual(actual, DEFAULT_STARTUP_WATCHDOG_TIMEOUT_S +
                                GATEWAY_RESTART_WATCHER_TIMEOUT_S)


if __name__ == "__main__":
    unittest.main()
