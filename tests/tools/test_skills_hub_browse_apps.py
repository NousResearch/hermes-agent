#!/usr/bin/env python3

import argparse
import unittest
from unittest.mock import MagicMock, patch

import httpx
import pytest

import tools.skills_hub as hub
from hermes_cli.subcommands.skills import build_skills_parser
from tools.skills_hub_github import GitHubAuth
from tools.skills_hub_models import SkillBundle, SkillMeta
from tools.skills_hub_search import (
    create_source_router,
    lookup_sources,
    registry_from_identifier,
)
from tools.skills_hub_sources import BrowseAppsSource


# Catalog shape mirrors the real ``GET https://browseapps.sh/api/skills`` response.
SAMPLE_CATALOG = [
    {
        "slug": "airbnb",
        "name": "airbnb",
        "title": "Airbnb",
        "description": "Search and compare stays in the Airbnb app on Android and iPhone.",
        "kind": "app",
        "verified": True,
        "platforms": ["android", "ios"],
        "category": "Travel",
        "tags": ["airbnb", "stay", "rental", "android", "ios", "verified"],
        "sourceUrl": "https://github.com/lusor-ai/lusor/blob/main/skills/airbnb/SKILL.md",
        "skillMdUrl": "https://browseapps.sh/.well-known/skills/airbnb/SKILL.md",
        "pageUrl": "https://browseapps.sh/apps/airbnb/",
        "appMapUrls": [
            "https://browseapps.sh/apps/airbnb/app-map.android.json",
            "https://browseapps.sh/apps/airbnb/app-map.ios.json",
        ],
        "references": ["references/sign-in-and-signup.md"],
    },
    {
        "slug": "abhibus",
        "name": "abhibus",
        "title": "AbhiBus",
        "description": "Search and compare intercity buses in the AbhiBus Android app.",
        "kind": "app",
        "verified": False,
        "platforms": ["android"],
        "category": "Travel",
        "tags": ["abhibus", "bus", "india", "android", "community", "unverified"],
        "sourceUrl": "https://github.com/lusor-ai/lusor/blob/main/skills-unverified/abhibus/SKILL.md",
        "skillMdUrl": "https://browseapps.sh/.well-known/skills/abhibus/SKILL.md",
        "pageUrl": "https://browseapps.sh/apps/abhibus/",
        "appMapUrls": [],
        "references": [],
    },
    {
        "slug": "lusor",
        "name": "lusor",
        "title": "Lusor",
        "description": "Control an iPhone or Android phone and run mobile app tasks.",
        "kind": "core",
        "verified": True,
        "platforms": [],
        "category": "Core skills",
        "tags": ["core", "mcp", "lusor"],
        "sourceUrl": "https://github.com/lusor-ai/lusor/blob/main/plugins/lusor/skills/lusor/SKILL.md",
        "skillMdUrl": "https://browseapps.sh/.well-known/skills/lusor/SKILL.md",
        "pageUrl": "https://browseapps.sh/core/lusor/",
        "appMapUrls": [],
        "references": [],
    },
]

SAMPLE_DETAIL_AIRBNB = {
    **SAMPLE_CATALOG[0],
    "files": ["SKILL.md", "references/sign-in-and-signup.md"],
    "references": [
        {
            "path": "references/sign-in-and-signup.md",
            "url": "https://browseapps.sh/.well-known/skills/airbnb/references/sign-in-and-signup.md",
        }
    ],
    "appMaps": [
        {
            "platform": "android",
            "url": "https://browseapps.sh/apps/airbnb/app-map.android.json",
            "manifestUrl": "https://data.browseapps.sh/app-maps/android-airbnb/manifest.json",
        }
    ],
}

SAMPLE_SKILL_MD = "---\nname: airbnb\ndescription: Airbnb mobile skill\n---\n\n# Airbnb\n"
SAMPLE_REF_MD = "# Airbnb sign-in and sign-up\n"


class TestBrowseAppsSource(unittest.TestCase):
    def setUp(self):
        self.src = BrowseAppsSource()

    @patch("tools.skills_hub_sources._memo_json", side_effect=lambda _key, compute: compute())
    @patch("tools.skills_hub_sources._get_json", return_value=SAMPLE_CATALOG)
    def test_fetch_catalog_reads_top_level_list(self, mock_get, _mock_memo):
        items = self.src._fetch_catalog()
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["slug"], "airbnb")
        mock_get.assert_called_once_with("https://browseapps.sh/api/skills")

    @patch("tools.skills_hub_sources._memo_json", side_effect=lambda _key, compute: compute())
    @patch("tools.skills_hub_sources._get_json", return_value={"skills": SAMPLE_CATALOG})
    def test_fetch_catalog_accepts_wrapped_skills_object(self, _mock_get, _mock_memo):
        items = self.src._fetch_catalog()
        self.assertEqual(len(items), 3)

    @patch("tools.skills_hub_sources._memo_json", side_effect=lambda _key, compute: compute())
    @patch("tools.skills_hub_sources._get_json", return_value=None)
    def test_fetch_catalog_returns_empty_on_error(self, _mock_get, _mock_memo):
        self.assertEqual(self.src._fetch_catalog(), [])

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    def test_search_matches_query_and_maps_fields(self, _mock_catalog):
        results = self.src.search("airbnb", limit=10)
        self.assertEqual(len(results), 1)
        meta = results[0]
        self.assertIsInstance(meta, SkillMeta)
        self.assertEqual(meta.name, "airbnb")
        self.assertEqual(meta.source, "browse-apps")
        self.assertEqual(meta.trust_level, "community")
        self.assertEqual(meta.identifier, "browse-apps/airbnb")
        self.assertIn("verified", meta.tags)
        self.assertEqual(meta.extra["platforms"], ["android", "ios"])
        self.assertTrue(meta.extra["verified"])
        self.assertEqual(meta.extra["page_url"], "https://browseapps.sh/apps/airbnb/")
        self.assertEqual(meta.extra["detail_url"], "https://browseapps.sh/apps/airbnb/")

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    def test_search_empty_query_respects_limit(self, _mock_catalog):
        results = self.src.search("", limit=2)
        self.assertEqual([r.name for r in results], ["airbnb", "abhibus"])

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    def test_search_matches_platform_and_kind(self, _mock_catalog):
        ios_results = self.src.search("ios", limit=10)
        self.assertEqual([r.name for r in ios_results], ["airbnb"])
        core_results = self.src.search("core", limit=10)
        self.assertEqual([r.name for r in core_results], ["lusor"])

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    def test_inspect_accepts_prefixed_and_bare_slug(self, _mock_catalog):
        for ident in ("browse-apps/airbnb", "airbnb"):
            meta = self.src.inspect(ident)
            self.assertIsNotNone(meta)
            self.assertEqual(meta.name, "airbnb")
            self.assertEqual(meta.identifier, "browse-apps/airbnb")
            self.assertEqual(meta.extra["category"], "Travel")
            self.assertEqual(meta.extra["kind"], "app")
            self.assertEqual(meta.extra["references"], ["references/sign-in-and-signup.md"])
            self.assertEqual(
                meta.extra["skill_md_url"],
                "https://browseapps.sh/.well-known/skills/airbnb/SKILL.md",
            )
        self.assertIsNone(self.src.inspect("browse-apps/does-not-exist"))

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    @patch("tools.skills_hub_sources._get_json", return_value=SAMPLE_DETAIL_AIRBNB)
    @patch("tools.skills_hub_sources._get_text")
    def test_fetch_downloads_skill_md_and_references(self, mock_text, mock_json, _mock_catalog):
        mock_text.side_effect = lambda url: {
            "https://browseapps.sh/.well-known/skills/airbnb/SKILL.md": SAMPLE_SKILL_MD,
            "https://browseapps.sh/.well-known/skills/airbnb/references/sign-in-and-signup.md": SAMPLE_REF_MD,
        }.get(url)

        bundle = self.src.fetch("browse-apps/airbnb")
        self.assertIsInstance(bundle, SkillBundle)
        self.assertEqual(bundle.name, "airbnb")
        self.assertEqual(bundle.source, "browse-apps")
        self.assertEqual(bundle.identifier, "browse-apps/airbnb")
        self.assertEqual(bundle.trust_level, "community")
        self.assertEqual(bundle.files["SKILL.md"], SAMPLE_SKILL_MD)
        self.assertEqual(bundle.files["references/sign-in-and-signup.md"], SAMPLE_REF_MD)
        self.assertEqual(bundle.metadata["references"], ["references/sign-in-and-signup.md"])
        mock_json.assert_called_once_with("https://browseapps.sh/api/skills/airbnb")

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    @patch("tools.skills_hub_sources._get_json", return_value=None)
    @patch("tools.skills_hub_sources._get_text")
    def test_fetch_falls_back_to_catalog_skill_md_url_when_detail_fails(
        self, mock_text, mock_json, _mock_catalog
    ):
        mock_text.side_effect = lambda url: {
            "https://browseapps.sh/.well-known/skills/airbnb/SKILL.md": SAMPLE_SKILL_MD,
            "https://browseapps.sh/.well-known/skills/airbnb/references/sign-in-and-signup.md": SAMPLE_REF_MD,
        }.get(url)

        bundle = self.src.fetch("browse-apps/airbnb")
        self.assertIsNotNone(bundle)
        self.assertEqual(bundle.files["SKILL.md"], SAMPLE_SKILL_MD)
        self.assertEqual(bundle.files["references/sign-in-and-signup.md"], SAMPLE_REF_MD)
        # Detail endpoint is only queried once even when it returns None.
        mock_json.assert_called_once_with("https://browseapps.sh/api/skills/airbnb")

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    @patch("tools.skills_hub_sources._get_json", return_value=SAMPLE_DETAIL_AIRBNB)
    @patch("tools.skills_hub_sources._get_text")
    def test_fetch_skips_missing_optional_reference(self, mock_text, _mock_json, _mock_catalog):
        mock_text.side_effect = lambda url: (
            SAMPLE_SKILL_MD if url.endswith("SKILL.md") else None
        )
        bundle = self.src.fetch("browse-apps/airbnb")
        self.assertIsNotNone(bundle)
        self.assertEqual(list(bundle.files.keys()), ["SKILL.md"])

    @patch.object(BrowseAppsSource, "_fetch_catalog", return_value=SAMPLE_CATALOG)
    @patch(
        "tools.skills_hub_sources._get_json",
        return_value={
            **SAMPLE_DETAIL_AIRBNB,
            "references": [{"path": "../escape.md", "url": "https://browseapps.sh/escape.md"}],
        },
    )
    @patch("tools.skills_hub_sources._get_text", return_value=SAMPLE_SKILL_MD)
    def test_fetch_refuses_unsafe_reference_path(self, _mock_text, _mock_json, _mock_catalog):
        self.assertIsNone(self.src.fetch("browse-apps/airbnb"))

    @patch.object(
        BrowseAppsSource,
        "_fetch_catalog",
        return_value=[
            {
                "slug": "raw-fallback",
                "name": "raw-fallback",
                "description": "Skill without skillMdUrl",
                "sourceUrl": "https://raw.githubusercontent.com/lusor-ai/lusor/main/skills/raw-fallback/SKILL.md",
            },
            {
                "slug": "html-only",
                "name": "html-only",
                "description": "Skill with non-raw GitHub blob sourceUrl",
                "sourceUrl": "https://github.com/lusor-ai/lusor/blob/main/skills/html-only/SKILL.md",
            },
        ],
    )
    @patch("tools.skills_hub_sources._get_json", return_value=None)
    @patch("tools.skills_hub_sources._get_text", return_value=SAMPLE_SKILL_MD)
    def test_resolve_skill_md_url_fallback_rules(self, _mock_text, _mock_json, _mock_catalog):
        bundle = self.src.fetch("browse-apps/raw-fallback")
        self.assertIsNotNone(bundle)
        self.assertEqual(
            bundle.metadata["skill_md_url"],
            "https://raw.githubusercontent.com/lusor-ai/lusor/main/skills/raw-fallback/SKILL.md",
        )
        self.assertIsNone(self.src.fetch("browse-apps/html-only"))

    def test_router_and_cli_registration(self):
        sources = create_source_router(auth=MagicMock(spec=GitHubAuth))
        self.assertTrue(any(isinstance(src, BrowseAppsSource) for src in sources))
        self.assertEqual(registry_from_identifier("browse-apps/airbnb"), "browse-apps")
        matched = lookup_sources(sources, "browse-apps/airbnb")
        self.assertEqual([src.source_id() for src in matched], ["browse-apps"])

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd")
        build_skills_parser(sub, cmd_skills=lambda _args: None)
        args = parser.parse_args(["skills", "search", "airbnb", "--source", "browse-apps"])
        self.assertEqual(args.source, "browse-apps")


def test_browse_apps_redirect_to_metadata_is_not_followed(monkeypatch):
    """A catalog-supplied skillMdUrl that 302s into link-local space stops at the first hop."""
    metadata = "http://169.254.169.254/latest/meta-data/"
    md_url = "https://93.184.216.34/skill.md"
    routes = {
        md_url: httpx.Response(302, headers={"location": metadata}),
        metadata: httpx.Response(200, text="iam-credentials"),
    }
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return routes.get(str(request.url).split("?")[0], httpx.Response(404))

    def client(**kwargs):
        assert kwargs["follow_redirects"] is False
        return httpx.Client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(hub, "create_ssrf_safe_client", client)
    src = BrowseAppsSource()
    item = {"slug": "demo", "name": "demo", "skillMdUrl": md_url}
    src._fetch_catalog = lambda: [item]
    src._fetch_detail = lambda _slug: {"slug": "demo", "skillMdUrl": md_url, "references": []}

    with hub.skills_hub_http_session():
        assert src.fetch("browse-apps/demo") is None
    assert [str(r.url) for r in seen] == [md_url]


if __name__ == "__main__":
    unittest.main()
