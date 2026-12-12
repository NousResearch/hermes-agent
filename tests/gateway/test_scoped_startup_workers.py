"""Startup discovery must retain per-profile context under bounded fan-out."""
import asyncio
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


class DiscoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_scoped_workers(self):
        from gateway import run
        from hermes_constants import get_hermes_home
        from tools.mcp import manager

        with TemporaryDirectory() as tmp:
            homes = [(str(i), Path(tmp) / str(i)) for i in range(17)]
            for name, home in homes:
                home.mkdir()
                (home / "marker").write_text(name)
            before = get_hermes_home()
            active = peak = 0
            seen = []
            lock = threading.Lock()
            gate = threading.Event()

            def discover():
                nonlocal active, peak
                home = get_hermes_home()
                with lock:
                    active += 1
                    peak = max(peak, active)
                    if active == 4:
                        gate.set()
                gate.wait(2)
                time.sleep(0.01)
                with lock:
                    active -= 1
                    seen.append((home.name, (get_hermes_home() / "marker").read_text()))
                if home.name == "3":
                    raise ValueError("fixture failure")

            with patch.object(run, "_multiplex_profile_homes", return_value=homes), \
                 patch.object(manager, "discover_mcp_tools", discover), \
                 patch("hermes_startup_watchdog.report_startup_progress") as progress, \
                 self.assertLogs(run.logger, level="WARNING") as log:
                await run._discover_gateway_mcp_tools(SimpleNamespace(multiplex_profiles=True))
            self.assertIn("fixture failure", str(log.output))
            self.assertEqual(peak, 4)
            self.assertCountEqual(seen, [(k, k) for k, _ in homes])
            self.assertEqual(progress.call_count, len(homes))
            self.assertEqual(get_hermes_home(), before)

    async def test_one_loop(self):
        from tools.mcp import runtime

        def start():
            runtime._ensure_mcp_loop()
            return runtime._running_loop()

        try:
            loops = await asyncio.gather(*(asyncio.to_thread(start) for _ in range(16)))
            self.assertEqual(len(set(loops)), 1)
            self.assertTrue(loops[0].is_running())
        finally:
            await asyncio.to_thread(runtime._stop_mcp_loop)

    async def test_late_loop_is_retired(self):
        from tools.mcp import runtime

        wait = threading.Event.wait
        created = []
        new_loop = asyncio.new_event_loop

        def capture():
            loop = new_loop()
            created.append(loop)
            return loop

        def expire(event, timeout=None):
            if timeout == 5:
                return False
            return wait(event, timeout)

        try:
            with patch.object(asyncio, "new_event_loop", capture), patch.object(threading.Event, "wait", expire):
                with self.assertRaisesRegex(RuntimeError, "did not start"):
                    runtime._ensure_mcp_loop()
            self.assertIsNone(runtime._store.loop)
            self.assertIsNone(runtime._store.thread)
            for _ in range(100):
                if created[0].is_closed():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(created[0].is_closed())
        finally:
            await asyncio.to_thread(runtime._stop_mcp_loop)
