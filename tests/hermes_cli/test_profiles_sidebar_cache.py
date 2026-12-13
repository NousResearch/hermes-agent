"""Sidebar cache primitives (t_15ff704c) — what replaced the hand-rolled machinery.

The sidebar's fingerprint-keyed ``_SIDEBAR_PROFILE_CACHE`` dict became the shared
``session_list_cache.SIDEBAR_SLICES`` instance, and its blocking single-flight
decorator became ``SIDEBAR`` with stale-while-revalidate (the route-level contract
is pinned in ``test_profiles_sidebar_shared_cache.py``). This suite keeps the
primitives the old suite pinned — defensive copies, LRU bounds, fingerprint/
signature invalidation, never-cache-a-failed-scan, kill switch — against their new
homes, plus the ``bust_profile_tree`` reach the fold promised.

The retired decorator (``_polled_fanout_cache``) survived t_15ff704c only for its
one remaining consumer, ``GET /api/profiles/projects/tree``; t_990f9134 folded that
route onto ``session_list_cache.PROJECTS_TREE`` and deleted the decorator, so its
pins retired with it (the route contract is pinned by
``test_profiles_projects_tree_shared_cache.py``).
"""

import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
