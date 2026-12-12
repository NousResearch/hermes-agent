"""Sidebar cache primitives (t_15ff704c) — what replaced the hand-rolled machinery.

The sidebar's fingerprint-keyed ``_SIDEBAR_PROFILE_CACHE`` dict became the shared
``session_list_cache.SIDEBAR_SLICES`` instance, and its blocking single-flight
decorator became ``SIDEBAR`` with stale-while-revalidate (the route-level contract
is pinned in ``test_profiles_sidebar_shared_cache.py``). This suite keeps the
primitives the old suite pinned — defensive copies, LRU bounds, fingerprint/
signature invalidation, never-cache-a-failed-scan, kill switch — against their new
homes, plus the ``bust_profile_tree`` reach the fold promised.

The decorator itself survives (renamed ``_polled_fanout_cache``) for its one
remaining consumer, ``GET /api/profiles/projects/tree``; its regression pins ride
along here.
"""

import inspect
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from hermes_cli.web_routers import profiles
from tui_gateway import session_list_cache as slc


class SidebarCacheTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
        patcher.start()
        self.addCleanup(patcher.stop)
        slc.reset()
        self.addCleanup(slc.reset)

    # ── The slice layer that replaced _SIDEBAR_PROFILE_CACHE ──────────────────

    def test_slice_copies_defensively_and_signature_move_rereads(self):
        cache = slc.SIDEBAR_SLICES
        key = ("/home/test/worker", "sidebar", (20, 50, 100), (), (), False)
        settled = ("state.db", 111, 222)
        calls = []

        def compute():
            calls.append(1)
            return {"recents": [{"id": "one"}], "usage": {"tokens": 1}}

        first = cache.get_or_compute(key, settled, compute)
        self.assertEqual(calls, [1])
        # Defensive copies on store AND hit: the scan's _tag_rows mutates rows in
        # place; that must never poison the entry the next poll reads.
        first["recents"][0]["id"] = "mutated"
        second = cache.get_or_compute(key, settled, compute)
        self.assertEqual(second["recents"][0]["id"], "one")
        self.assertEqual(len(calls), 1)  # unchanged settled signature: one read

        # A SETTLED signature move is a proven write — re-read NOW, not at the TTL
        # crossing (what the old db+WAL fingerprint eviction did; signatures replaced
        # the dev/ino/mtime fingerprint with the roster's store_signature).
        self.assertEqual(len(cache.get_or_compute(key, ("state.db", 333, 444), compute)), 2)
        self.assertEqual(len(calls), 2)

    def test_failed_slice_is_never_cached(self):
        cache = slc.SIDEBAR_SLICES
        key = ("/home/test/x", "sidebar", (20, 50, 100), (), (), False)
        calls = []

        def flaky():
            calls.append(1)
            return None if len(calls) == 1 else {"recents": [], "usage": {}}

        self.assertIsNone(cache.get_or_compute(
            key, ("state.db", 1, 1), flaky, cacheable=lambda s: s is not None))
        self.assertIsNotNone(cache.get_or_compute(
            key, ("state.db", 1, 1), flaky, cacheable=lambda s: s is not None))
        self.assertEqual(len(calls), 2)  # the None failure left nothing parked

    def test_slice_cache_is_lru_bounded(self):
        cache = slc.ResponseCache(max_entries=2)
        for index in range(3):
            cache.store((f"/db/{index}", "sidebar"), ("state.db", index, 1), {"i": index})
        self.assertEqual(len(cache._entries), 2)

    def test_bust_profile_tree_reaches_both_sidebar_layers(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            slc.SIDEBAR_SLICES.store(
                (str(home), "sidebar", (20, 50, 100), (), (), False),
                ("state.db", 1, 2), {"recents": []})
            slc.SIDEBAR.store(
                ("all", (20, 50, 100), (), (), (("default", str(home)),)),
                (("default", ("state.db", 1, 2)),), {"recents": {}})
            self.assertTrue(slc.SIDEBAR_SLICES._entries)
            self.assertTrue(slc.SIDEBAR._entries)

            slc.bust_profile_tree(home)

            self.assertFalse(slc.SIDEBAR_SLICES._entries)  # per-home prefix bust
            self.assertFalse(slc.SIDEBAR._entries)  # fan-out assembly: wholesale clear

    # ── The retired decorator, surviving as _polled_fanout_cache ──────────────

    def test_applies_defaults_and_returns_defensive_copies(self):
        calls = 0

        @profiles._polled_fanout_cache
        def scan(profile="all", limit=20):
            nonlocal calls
            calls += 1
            return {"profile": profile, "rows": [{"limit": limit}]}

        first = scan()
        first["rows"][0]["limit"] = 999
        second = scan(profile="all", limit=20)

        self.assertEqual(calls, 1)
        self.assertEqual(second, {"profile": "all", "rows": [{"limit": 20}]})

    def test_coalesces_concurrent_identical_scans(self):
        workers = 12
        entered = threading.Event()
        release = threading.Event()
        calls = 0
        calls_lock = threading.Lock()

        @profiles._polled_fanout_cache
        def scan(profile="all"):
            nonlocal calls
            with calls_lock:
                calls += 1
            entered.set()
            self.assertTrue(release.wait(timeout=2))
            return {"profile": profile, "rows": []}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(scan, "default") for _ in range(workers)]
            self.assertTrue(entered.wait(timeout=1))
            time.sleep(0.05)
            release.set()
            results = [future.result(timeout=2) for future in futures]

        self.assertEqual(calls, 1)
        self.assertEqual(results, [{"profile": "default", "rows": []}] * workers)

    def test_expires(self):
        clock = iter((100.0, 100.0, 100.0, 106.0, 106.0, 106.0))
        calls = 0

        @profiles._polled_fanout_cache
        def scan():
            nonlocal calls
            calls += 1
            return {"generation": calls}

        with mock.patch.object(profiles.time, "monotonic", side_effect=clock):
            self.assertEqual(scan(), {"generation": 1})
            self.assertEqual(scan(), {"generation": 2})
        self.assertEqual(calls, 2)

    def test_does_not_cache_failures(self):
        calls = 0

        @profiles._polled_fanout_cache
        def scan():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient")
            return {"ok": True}

        with self.assertRaisesRegex(RuntimeError, "transient"):
            scan()
        self.assertEqual(scan(), {"ok": True})
        self.assertEqual(scan(), {"ok": True})
        self.assertEqual(calls, 2)

    def test_does_not_cache_payloads_that_carry_profile_errors(self):
        # A 200 with a non-empty errors[] is how a failed profile scan is
        # reported. Caching it for the TTL keeps the empty recents page in
        # front of a store that has already recovered.
        calls = 0

        @profiles._polled_fanout_cache
        def scan():
            nonlocal calls
            calls += 1
            if calls == 1:
                return {
                    "errors": [{"profile": "default", "error": "disk I/O error"}],
                    "recents": {"sessions": []},
                }
            return {"errors": [], "recents": {"sessions": [{"id": "yesterday"}]}}

        first = scan()
        second = scan()

        self.assertEqual(first["errors"][0]["error"], "disk I/O error")
        self.assertEqual(second["recents"]["sessions"], [{"id": "yesterday"}])
        self.assertEqual(calls, 2)

    def test_can_be_disabled(self):
        calls = 0

        @profiles._polled_fanout_cache
        def scan():
            nonlocal calls
            calls += 1
            return calls

        with mock.patch.object(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 0.0):
            self.assertEqual((scan(), scan()), (1, 2))

    def test_preserves_fastapi_signature(self):
        def scan(profile: str = "all", limit: int = 20):
            return profile, limit

        wrapped = profiles._polled_fanout_cache(scan)

        self.assertEqual(inspect.signature(wrapped), inspect.signature(scan))


if __name__ == "__main__":
    unittest.main()
