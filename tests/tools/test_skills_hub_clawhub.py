#!/usr/bin/env python3

import time
import unittest
from unittest.mock import MagicMock, patch

from tools.skills_hub_clawhub import ClawHubSource
from tools.skills_hub_models import SkillMeta


def _clawhub_time():
    """Stand-in for ``tools.skills_hub_clawhub``'s own ``time`` binding: real clocks, recorded sleeps.

    Patching ``<module>.time.sleep`` replaces the process-wide ``time.sleep``, so in a pooled
    worker every sleep by a thread another test file left running is counted as a retry here.
    """
    fake = MagicMock(wraps=time)
    fake.sleep = MagicMock()
    return fake


def _patch_clawhub_time():
    return patch("tools.skills_hub_clawhub.time", new_callable=_clawhub_time)


class _MockResponse:
    def __init__(self, status_code=200, json_data=None, text="", headers=None):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._json_data


class TestClawHubSource(unittest.TestCase):
    def setUp(self):
        self.src = ClawHubSource()
        self._safe_patcher = patch("tools.skills_hub.is_safe_url", return_value=True)
        self._policy_patcher = patch("tools.skills_hub.check_website_access", return_value=None)
        self._safe_patcher.start()
        self._policy_patcher.start()

    def tearDown(self):
        self._policy_patcher.stop()
        self._safe_patcher.stop()

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch.object(ClawHubSource, "_load_catalog_index", return_value=[])
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_search_uses_listing_endpoint_as_fallback(
        self, mock_get, _mock_load_catalog, _mock_read_cache, _mock_write_cache
    ):
        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills"):
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "items": [
                            {
                                "slug": "caldav-calendar",
                                "displayName": "CalDAV Calendar",
                                "summary": "Calendar integration",
                                "tags": ["calendar", "productivity"],
                            }
                        ]
                    },
                )
            if url.endswith("/skills/caldav"):
                return _MockResponse(status_code=404, json_data={})
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect

        results = self.src.search("caldav", limit=5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].identifier, "caldav-calendar")
        self.assertEqual(results[0].name, "CalDAV Calendar")
        self.assertEqual(results[0].description, "Calendar integration")

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch.object(ClawHubSource, "_load_catalog_index", return_value=[])
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_search_names_owner_when_owners_share_a_slug(
        self, mock_get, _mock_load_catalog, _mock_read_cache, _mock_write_cache
    ):
        # ClawHub answers a bare slug that two owners publish with 409, so a
        # result named only "bloom" can be neither scanned nor installed.
        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills"):
                return _MockResponse(status_code=200, json_data={"items": [
                    {"ownerHandle": "alice", "slug": "bloom", "displayName": "Bloom A"},
                    {"ownerHandle": "bob", "slug": "bloom", "displayName": "Bloom B"},
                    # A malformed handle would make an identifier that cannot parse.
                    {"ownerHandle": "eve/../x", "slug": "bloom", "displayName": "Bloom E"},
                ]})
            return _MockResponse(status_code=409, json_data={"code": "AMBIGUOUS_SKILL_SLUG"})

        mock_get.side_effect = side_effect

        results = self.src.search("bloom", limit=5)

        self.assertEqual(sorted(r.identifier for r in results), ["@alice/bloom", "@bob/bloom", "bloom"])
        self.assertEqual({r.extra.get("owner") for r in results}, {"alice", "bob", None})

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_inspect_maps_display_name_and_summary(self, mock_get):
        mock_get.return_value = _MockResponse(
            status_code=200,
            json_data={
                "slug": "caldav-calendar",
                "displayName": "CalDAV Calendar",
                "summary": "Calendar integration",
                "tags": ["calendar"],
            },
        )

        meta = self.src.inspect("caldav-calendar")

        self.assertIsNotNone(meta)
        self.assertEqual(meta.name, "CalDAV Calendar")
        self.assertEqual(meta.description, "Calendar integration")
        self.assertEqual(meta.identifier, "caldav-calendar")

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_inspect_handles_nested_skill_payload(self, mock_get):
        mock_get.return_value = _MockResponse(
            status_code=200,
            json_data={
                "skill": {
                    "slug": "self-improving-agent",
                    "displayName": "self-improving-agent",
                    "summary": "Captures learnings and errors for continuous improvement.",
                    "tags": {"latest": "3.0.2", "automation": "3.0.2"},
                },
                "latestVersion": {"version": "3.0.2"},
            },
        )

        meta = self.src.inspect("self-improving-agent")

        self.assertIsNotNone(meta)
        self.assertEqual(meta.name, "self-improving-agent")
        self.assertIn("continuous improvement", meta.description)
        self.assertEqual(meta.identifier, "self-improving-agent")
        self.assertEqual(meta.tags, ["automation"])

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_inspect_captures_owner_from_detail_api(self, mock_get):
        """inspect() fetches the detail API which includes owner — capture it."""
        mock_get.return_value = _MockResponse(
            status_code=200,
            json_data={
                "skill": {
                    "slug": "apple-docs",
                    "displayName": "Apple Docs",
                    "summary": "Documentation reader",
                    "tags": {"latest": "1.0.0"},
                },
                "latestVersion": {"version": "1.0.0"},
                "owner": {"handle": "thesethrose", "displayName": "Seth Rose"},
            },
        )

        meta = self.src.inspect("apple-docs")

        self.assertIsNotNone(meta)
        self.assertEqual(meta.extra.get("owner"), "thesethrose")


    @patch("tools.skills_hub_clawhub._guarded_http_stream")
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_fetch_resolves_latest_version_and_downloads_raw_files(self, mock_get, mock_stream):
        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills/caldav-calendar"):
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "slug": "caldav-calendar",
                        "latestVersion": {"version": "1.0.1"},
                    },
                )
            if url.endswith("/skills/caldav-calendar/versions/1.0.1"):
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "files": [
                            {"path": "SKILL.md", "rawUrl": "https://files.example/skill-md"},
                            {"path": "README.md", "content": "hello"},
                        ]
                    },
                )
            if url == "https://files.example/skill-md":
                return _MockResponse(status_code=200, text="# Skill")
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect
        mock_stream.return_value.__enter__.return_value = _MockResponse(status_code=404)

        bundle = self.src.fetch("caldav-calendar")

        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.name, "caldav-calendar")
        self.assertIn("SKILL.md", bundle.files)
        self.assertEqual(bundle.files["SKILL.md"], "# Skill")
        self.assertEqual(bundle.files["README.md"], "hello")

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_fetch_falls_back_to_versions_list(self, mock_get):
        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills/caldav-calendar"):
                return _MockResponse(status_code=200, json_data={"slug": "caldav-calendar"})
            if url.endswith("/skills/caldav-calendar/versions"):
                return _MockResponse(status_code=200, json_data=[{"version": "2.0.0"}])
            if url.endswith("/skills/caldav-calendar/versions/2.0.0"):
                return _MockResponse(status_code=200, json_data={"files": {"SKILL.md": "# Skill"}})
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect

        bundle = self.src.fetch("caldav-calendar")
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.files["SKILL.md"], "# Skill")

    @patch("tools.skills_hub_clawhub._guarded_http_stream")
    @patch("tools.skills_hub.check_website_access", return_value=None)
    @patch("tools.skills_hub.is_safe_url")
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_fetch_blocks_private_raw_url(self, mock_get, mock_safe, _mock_policy, mock_stream):
        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills/caldav-calendar"):
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "slug": "caldav-calendar",
                        "latestVersion": {"version": "1.0.1"},
                    },
                )
            if url.endswith("/download"):
                return _MockResponse(status_code=404)
            if url.endswith("/skills/caldav-calendar/versions/1.0.1"):
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "files": [
                            {"path": "SKILL.md", "rawUrl": "http://127.0.0.1/private-skill"},
                        ]
                    },
                )
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect
        mock_safe.side_effect = lambda url: not url.startswith("http://127.0.0.1/")
        mock_stream.return_value.__enter__.return_value = _MockResponse(status_code=404)

        bundle = self.src.fetch("caldav-calendar")

        self.assertIsNone(bundle)
        self.assertNotIn("http://127.0.0.1/private-skill", [c.args[0] for c in mock_get.call_args_list])

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_search_empty_query_paginates_full_catalog(
        self, mock_get, _mock_read_cache, _mock_write_cache
    ):
        """Empty query must walk the cursor-paginated catalog.

        Regression for the silent 200-skill truncation: ClawHub's listing
        endpoint caps any single page at 200 items + returns a `nextCursor`.
        The build_skills_index.py crawler calls `search("", limit=N)` with a
        large N to dump the full catalog. Before the fix, that hit a single
        unpaginated request and silently dropped 99% of the catalog.
        """
        # Three pages: 200 + 200 + 50 items, then no cursor → stop.
        page_calls = {"n": 0}
        pages = [
            {
                "items": [{"slug": f"a-skill-{i}", "displayName": f"A {i}"} for i in range(200)],
                "nextCursor": "cursor-page-2",
            },
            {
                "items": [{"slug": f"b-skill-{i}", "displayName": f"B {i}"} for i in range(200)],
                "nextCursor": "cursor-page-3",
            },
            {
                "items": [{"slug": f"c-skill-{i}", "displayName": f"C {i}"} for i in range(50)],
                "nextCursor": None,
            },
        ]

        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills"):
                idx = page_calls["n"]
                page_calls["n"] += 1
                if idx < len(pages):
                    return _MockResponse(status_code=200, json_data=pages[idx])
                return _MockResponse(status_code=200, json_data={"items": []})
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect

        results = self.src.search("", limit=10_000)

        # 200 + 200 + 50 = 450 unique skills, all retrieved via cursor pagination.
        self.assertEqual(len(results), 450)
        self.assertEqual(page_calls["n"], 3, "expected exactly 3 cursor-paginated pages")
        identifiers = {meta.identifier for meta in results}
        self.assertIn("a-skill-0", identifiers)
        self.assertIn("b-skill-199", identifiers)
        self.assertIn("c-skill-49", identifiers)

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_catalog_walk_aborts_on_budget_and_does_not_poison_cache(
        self, mock_get, _mock_read_cache, mock_write_cache
    ):
        """A walk truncated by the wall-clock budget must stop early and must
        NOT write the (partial) result to the cache. Before the budget guard
        the walk ran up to 750 pages and cached unconditionally — a truncated
        walk poisoned the cache with incomplete catalog data."""
        page_calls = {"n": 0}

        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills"):
                idx = page_calls["n"]
                page_calls["n"] += 1
                # Always advertise another page so the walk would never stop
                # on its own — only the budget can break it.
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "items": [
                            {"slug": f"skill-{idx}", "displayName": f"Skill {idx}"}
                        ],
                        "nextCursor": f"cursor-{idx + 1}",
                    },
                )
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect

        # Force the deadline to be in the past immediately. Budget only applies
        # to bounded browse walks (max_items > 0), not the index builder path.
        with patch.object(ClawHubSource, "CATALOG_WALK_BUDGET_SECONDS", -1):
            results = self.src._load_catalog_index(max_items=10)

        # Walk broke well before the 750-page cap.
        self.assertLess(page_calls["n"], 750)
        # Truncated walk must not poison the cache.
        mock_write_cache.assert_not_called()
        # Whatever was gathered is still returned to the caller.
        self.assertIsInstance(results, list)

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_catalog_walk_caches_when_terminating_naturally_within_budget(
        self, mock_get, _mock_read_cache, mock_write_cache
    ):
        """Happy path: a walk that exhausts the cursor within the budget DOES
        write the cache."""

        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills"):
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "items": [
                            {"slug": "only-skill", "displayName": "Only Skill"}
                        ],
                        # No nextCursor -> natural termination.
                    },
                )
            return _MockResponse(status_code=404, json_data={})

        mock_get.side_effect = side_effect

        results = self.src._load_catalog_index()

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].identifier, "only-skill")
        mock_write_cache.assert_called_once()

    def test_parse_identifier_accepts_clawhub_shapes(self):
        self.assertEqual(ClawHubSource._parse_identifier("skillopt"), ("skillopt", None))
        self.assertEqual(ClawHubSource._parse_identifier("clawhub/skillopt"), ("skillopt", None))
        self.assertEqual(
            ClawHubSource._parse_identifier("@harrylabsj/skillopt"),
            ("skillopt", "harrylabsj"),
        )
        self.assertEqual(
            ClawHubSource._parse_identifier("clawhub/@harrylabsj/skillopt"),
            ("skillopt", "harrylabsj"),
        )
        self.assertEqual(
            ClawHubSource._parse_identifier("harrylabsj/skills/skillopt"),
            ("skillopt", "harrylabsj"),
        )

    def test_parse_identifier_rejects_github_style_paths(self):
        self.assertIsNone(
            ClawHubSource._parse_identifier("latipun7/agent-skill-collections/skillopt")
        )
        self.assertIsNone(
            ClawHubSource._parse_identifier(
                "latipun7/agent-skill-collections/skills/skillopt"
            )
        )
        self.assertIsNone(
            ClawHubSource._parse_identifier(
                "skills-sh/latipun7/agent-skill-collections/skills/skillopt"
            )
        )

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_inspect_does_not_claim_github_style_identifier(self, mock_get):
        meta = self.src.inspect("latipun7/agent-skill-collections/skills/skillopt")
        self.assertIsNone(meta)
        mock_get.assert_not_called()

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_fetch_does_not_claim_github_style_identifier(self, mock_get):
        bundle = self.src.fetch("latipun7/agent-skill-collections/skillopt")
        self.assertIsNone(bundle)
        mock_get.assert_not_called()

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_inspect_rejects_owner_mismatch_on_clawhub_url_path(self, mock_get):
        mock_get.return_value = _MockResponse(
            status_code=200,
            json_data={
                "slug": "skillopt",
                "displayName": "SkillOpt",
                "summary": "Train, evaluate, and improve Agent skill files",
                "owner": {"handle": "harrylabsj"},
            },
        )

        meta = self.src.inspect("latipun7/skills/skillopt")

        self.assertIsNone(meta)
        mock_get.assert_called_once()



class TestClawHubCatalogWalkBounded(unittest.TestCase):
    """max_items bounds the walk so browse's cold-start fallback renders one
    page without walking the entire 50k+ catalog. The offline index builder
    keeps max_items=0 (unbounded) and walks to exhaustion."""

    def setUp(self):
        self.src = ClawHubSource()
        self._safe_patcher = patch("tools.skills_hub.is_safe_url", return_value=True)
        self._policy_patcher = patch("tools.skills_hub.check_website_access", return_value=None)
        self._safe_patcher.start()
        self._policy_patcher.start()

    def tearDown(self):
        self._policy_patcher.stop()
        self._safe_patcher.stop()

    def _infinite_pages(self, page_calls):
        """A side_effect that always advertises another cursor — the walk would
        never stop on its own, so only max_items / budget can break it."""

        def side_effect(url, *args, **kwargs):
            if url.endswith("/skills"):
                idx = page_calls["n"]
                page_calls["n"] += 1
                return _MockResponse(
                    status_code=200,
                    json_data={
                        "items": [
                            {"slug": f"skill-{idx}", "displayName": f"Skill {idx}"}
                        ],
                        "nextCursor": f"cursor-{idx + 1}",
                    },
                )
            return _MockResponse(status_code=404, json_data={})

        return side_effect

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_max_items_stops_walk_early_and_does_not_cache(
        self, mock_get, _mock_read_cache, mock_write_cache
    ):
        """A bounded walk stops as soon as it has >= max_items skills and must
        NOT poison the shared full-catalog cache with the partial slice."""
        page_calls = {"n": 0}
        mock_get.side_effect = self._infinite_pages(page_calls)

        results = self.src._load_catalog_index(max_items=5)

        # Each mocked page yields exactly 1 item, so ~5 pages cover the bound.
        self.assertGreaterEqual(len(results), 5)
        self.assertLess(page_calls["n"], 750, "bounded walk should stop well before the cap")
        self.assertLess(page_calls["n"], 20, "should stop within a few pages of the bound")
        # Partial (bounded) walk must not be cached.
        mock_write_cache.assert_not_called()

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_max_items_zero_ignores_wall_clock_budget(
        self, mock_get, _mock_read_cache, _mock_write_cache
    ):
        """Index builder path (max_items=0) must not truncate on the browse budget."""
        page_calls = {"n": 0}
        mock_get.side_effect = self._infinite_pages(page_calls)

        with patch.object(ClawHubSource, "CATALOG_WALK_BUDGET_SECONDS", -1):
            results = self.src._load_catalog_index(max_items=0)

        # No budget -> keeps walking to the safety cap, not ~14 pages in 12s.
        self.assertGreater(page_calls["n"], 100)
        self.assertEqual(len(results), page_calls["n"])

    @_patch_clawhub_time()
    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    def test_unbounded_walk_retries_none_page_then_caches(
        self, _mock_read_cache, mock_write_cache, mock_time
    ):
        """A single None page is a fetch hole, not catalog end — resume and cache."""
        payloads = [
            {"items": [{"slug": "skill-a", "displayName": "A"}], "nextCursor": "c1"},
            None,
            {"items": [{"slug": "skill-b", "displayName": "B"}]},
        ]
        calls = {"n": 0}

        def fake_get_json(url, *, timeout=30, **kwargs):
            idx = calls["n"]
            calls["n"] += 1
            return payloads[idx] if idx < len(payloads) else None

        with patch.object(ClawHubSource, "_get_json", side_effect=fake_get_json):
            results = self.src._load_catalog_index(max_items=0)

        self.assertEqual([m.identifier for m in results], ["skill-a", "skill-b"])
        mock_write_cache.assert_called_once()
        mock_time.sleep.assert_called()

    @_patch_clawhub_time()
    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    def test_unbounded_walk_exhausted_retries_does_not_cache(
        self, _mock_read_cache, mock_write_cache, mock_time
    ):
        """Five consecutive None pages after a live cursor must not poison the cache."""
        calls = {"n": 0}

        def fake_get_json(url, *, timeout=30, **kwargs):
            idx = calls["n"]
            calls["n"] += 1
            if idx == 0:
                return {"items": [{"slug": "skill-a", "displayName": "A"}], "nextCursor": "c1"}
            return None

        with patch.object(ClawHubSource, "_get_json", side_effect=fake_get_json):
            results = self.src._load_catalog_index(max_items=0)

        self.assertEqual([m.identifier for m in results], ["skill-a"])
        mock_write_cache.assert_not_called()
        self.assertGreaterEqual(calls["n"], 6)

    @patch("tools.skills_hub._write_index_cache")
    @patch("tools.skills_hub._read_index_cache", return_value=None)
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_empty_query_browse_bounds_walk_to_limit(
        self, mock_get, _mock_read_cache, _mock_write_cache
    ):
        """search("", limit=N) is the browse cold-start path — it must bound the
        catalog walk to N rather than walking the whole 50k+ catalog."""
        page_calls = {"n": 0}
        mock_get.side_effect = self._infinite_pages(page_calls)

        results = self.src.search("", limit=10)

        self.assertEqual(len(results), 10, "browse page should be exactly `limit` items")
        # Walk stopped near the bound, not at the 750-page cap.
        self.assertLess(page_calls["n"], 30)


class TestFetchOwnerHandleRetry(unittest.TestCase):
    """Verify _fetch_owner_handle() retry/backoff on rate-limit and transient errors."""

    def setUp(self):
        self.src = ClawHubSource()
        for target, value in (("is_safe_url", True), ("check_website_access", None)):
            patcher = patch(f"tools.skills_hub.{target}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @_patch_clawhub_time()
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_retries_on_429_with_retry_after_header(self, mock_get, mock_time):
        """On 429, _fetch_owner_handle retries and honours Retry-After."""
        mock_get.side_effect = [
            _MockResponse(status_code=429, headers={"Retry-After": "3"}),
            _MockResponse(
                status_code=200,
                json_data={"skill": {"slug": "test"}, "owner": {"handle": "alice"}},
            ),
        ]

        handle = self.src._fetch_owner_handle("test")

        self.assertEqual(handle, "alice")
        self.assertEqual(mock_get.call_count, 2)
        mock_time.sleep.assert_called_once_with(3.0)


    @_patch_clawhub_time()
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_gives_up_after_max_attempts_on_429(self, mock_get, mock_time):
        """After 3 attempts all 429, return None (no more retries)."""
        mock_get.return_value = _MockResponse(status_code=429, headers={})

        handle = self.src._fetch_owner_handle("test")

        self.assertIsNone(handle)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_time.sleep.call_count, 2)  # sleeps between attempts, not after last

    @_patch_clawhub_time()
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_retries_on_5xx_transient_error(self, mock_get, mock_time):
        """On 500/502/503, retries with exponential backoff."""
        mock_get.side_effect = [
            _MockResponse(status_code=503, headers={}),
            _MockResponse(
                status_code=200,
                json_data={"skill": {"slug": "test"}, "owner": {"handle": "carol"}},
            ),
        ]

        handle = self.src._fetch_owner_handle("test")

        self.assertEqual(handle, "carol")
        self.assertEqual(mock_get.call_count, 2)
        mock_time.sleep.assert_called_once()

    @_patch_clawhub_time()
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_does_not_retry_on_4xx_non_429(self, mock_get, mock_time):
        """4xx (not 429) means the resource doesn't exist — no retry."""
        mock_get.return_value = _MockResponse(status_code=404, headers={})

        handle = self.src._fetch_owner_handle("test")

        self.assertIsNone(handle)
        self.assertEqual(mock_get.call_count, 1)
        mock_time.sleep.assert_not_called()

    @_patch_clawhub_time()
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_retries_on_transport_error(self, mock_get, mock_time):
        """Network/transport errors (httpx.HTTPError) trigger retry with backoff."""
        import httpx
        mock_get.side_effect = [
            httpx.ConnectError("connection refused"),
            _MockResponse(
                status_code=200,
                json_data={"skill": {"slug": "test"}, "owner": {"handle": "dave"}},
            ),
        ]

        handle = self.src._fetch_owner_handle("test")

        self.assertEqual(handle, "dave")
        self.assertEqual(mock_get.call_count, 2)
        mock_time.sleep.assert_called_once()

    @_patch_clawhub_time()
    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_enrich_owners_survives_burst_429_then_succeeds(self, mock_get, mock_time):
        """enrich_owners() should not abort when a burst of 429s is followed by success.

        Regression test: the '50 consecutive failures' safety rail previously
        fired immediately under rate-limiting because _fetch_owner_handle() did
        no retry. With retry, transient 429s are absorbed per-request.
        """
        # Each skill: 1st attempt 429 → retry → 200 with owner.
        # call_count tracks attempts across all skills.
        call_count = {"n": 0}

        def side_effect(url, *args, **kwargs):
            call_count["n"] += 1
            # Odd calls → 429, even calls → 200 with data
            if call_count["n"] % 2 == 1:
                return _MockResponse(status_code=429, headers={"Retry-After": "0"})
            return _MockResponse(
                status_code=200,
                json_data={"skill": {"slug": "s"}, "owner": {"handle": "eve"}},
            )

        mock_get.side_effect = side_effect

        skills = [
            SkillMeta(
                name="s1", description="", source="clawhub",
                identifier="s1", trust_level="community",
            ),
            SkillMeta(
                name="s2", description="", source="clawhub",
                identifier="s2", trust_level="community",
            ),
            SkillMeta(
                name="s3", description="", source="clawhub",
                identifier="s3", trust_level="community",
            ),
        ]

        enriched = self.src.enrich_owners(skills, max_workers=1)

        self.assertEqual(enriched, 3)
        for s in skills:
            self.assertEqual(s.extra.get("owner"), "eve")
        # 3 skills × 2 attempts each = 6 total HTTP calls (no abort)
        self.assertEqual(call_count["n"], 6)
        mock_time.sleep.assert_called()

    @patch("tools.skills_hub._ssrf_safe_http_get")
    def test_enrich_owners_budget_stops_early_and_keeps_partial_results(self, mock_get):
        """An exhausted budget ends enrichment early (the un-enriched rest ships without an
        owner) instead of walking every remaining skill — the unbounded walk over 78k skills
        at ~2s each is what timed out the CI index build for two months."""
        def slow_owner(url, *args, **kwargs):
            time.sleep(0.05)
            return _MockResponse(status_code=200,
                                 json_data={"skill": {"slug": "s"}, "owner": {"handle": "eve"}})
        mock_get.side_effect = slow_owner
        skills = [SkillMeta(name=f"s{i}", description="", source="clawhub",
                            identifier=f"s{i}", trust_level="community") for i in range(200)]

        enriched = self.src.enrich_owners(skills, max_workers=1, budget_seconds=0.3)

        self.assertGreaterEqual(enriched, 1)
        self.assertLess(enriched, 200)
        self.assertEqual(enriched, sum(1 for s in skills if s.extra.get("owner") == "eve"))
        self.assertLess(mock_get.call_count, 200)


if __name__ == "__main__":
    unittest.main()
