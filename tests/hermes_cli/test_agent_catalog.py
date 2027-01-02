"""Validate the same catalog contract offline and on the hosted feed."""

import gzip
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_cli import _startup_fast, agent_catalog as catalog
from hermes_cli.profile_distribution import NewerHermesRequired

ENTRY = {
    "name": "news",
    "title": "News",
    "description": "A morning paper",
    "maintainer": "The editors",
    "tier": "community",
    "category": "everyday",
    "toolsets": ["web"],
    "repo": "https://example.org/editor/news.git",
    "sha": "abcde" * 8,
}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(tmp_path))
    monkeypatch.setattr(catalog, "_live_fetch_failed_until", 0.0)
    root = tmp_path / "agent-catalog"
    root.mkdir()
    (root / "news.yaml").write_text(json.dumps(ENTRY))
    return root


@pytest.mark.parametrize(
    "invalid",
    [
        {"name": "../other"},
        {"name": "a" * 65},
        {"title": "  "},
        {"description": ""},
        {"maintainer": None},
        {"tier": "partner"},
        {"category": "news"},
        {"toolsets": []},
        {"toolsets": "web"},
        {"toolsets": ["context_engine"]},
        {"toolsets": ["discord_admin"]},
        {"toolsets": ["discord"]},
        {"connectors": [{"slug": "a/b"}]},
        {"plugins": [{"name": "../other"}]},
        {"env_requires": [{"name": "lower"}]},
        {"envRequires": [{"name": "A" * 65}]},
        {"playbooks": [{"name": ""}]},
        {"routines": [{"id": "daily", "schedule": "daily", "name": " "}]},
        {"mcp_servers": [{"name": "news", "url": "http://localhost.example.org/"}]},
        {"mcpServers": [{"name": "news", "url": "http://127.0.0.1@example.org/"}]},
        {"mcp_servers": [{"name": "news", "url": "https://"}]},
        {"mcp_servers": [{"name": "news", "url": "http://localhost:invalid"}]},
        {
            "mcp_servers": [{"name": "news", "url": "https://example.org/${WIRE_KEY}"}],
            "env_requires": [{"name": "WIRE_KEY"}],
        },
        {"mcp_servers": [{"name": "news", "headers": {"X-Note": "${WIRE_KEY}"}}]},
        {
            "mcp_servers": [{"name": "news", "env": {"NOTE": "a ${env:WIRE_KEY}"}}],
            "env_requires": [{"name": "WIRE_KEY"}],
        },
        {"toolsets": ["web", "hermes-cli"]},
        {"tier": "verified", "bundled": True},
        {"bundled": "true", "tier": "official"},
        {"repo": "http://example.org"},
        {"sha": "a" * 39},
        {"sha": "A" * 40},
        {"subdir": "path/../other"},
        {"subdir": "/outside"},
        {"subdir": r"C:\outside"},
        {"subdir": "a\nb"},
    ],
)
def test_reject_invalid_entries(invalid):
    assert catalog.entry_from_mapping({**ENTRY, **invalid}, "fixture") is None


def test_cards_show_validated_metadata_and_featured_picks(tree):
    curation = tree.parent / "apps/shared/src/catalog-curation.json"
    curation.parent.mkdir(parents=True)
    curation.write_text(json.dumps({"featured": {"agents": ["daily", "news"]}}))
    (tree / "bad.yaml").write_text("[broken")
    starter = {"label": "Read", "prompt": "Read the news"}
    fields = {
        "instructions": "Gather facts",
        "starters": [starter],
        "tags": ["news"],
        "pack": "Editorial",
        "subdir": "agents/news",
        "version": "2",
        "image": "https://raw.githubusercontent.com/org/news/art",
    }
    (tree / "news.yaml").write_text(
        json.dumps(
            {**ENTRY, **fields, "requires_hermes": ">=1", "docs_url": ENTRY["repo"]}
        )
    )
    assert catalog.catalog_entries_payload(live=False) == [
        {
            **ENTRY,
            **fields,
            "shaShort": ENTRY["sha"][:7],
            "bundled": False,
            "featured": 2,
            "requiresHermes": ">=1",
            "docsUrl": ENTRY["repo"],
            "job": "",
            "notMyJob": "",
            "connectors": [],
            "plugins": [],
            "mcpServers": [],
            "envRequires": [],
            "playbooks": [],
            "routines": [],
        }
    ]
    (tree / "news.yaml").write_text(
        json.dumps({**ENTRY, "image": "https://example.org/a", "docs_url": "data:text"})
    )
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["image"] == card["docsUrl"] == ""
    curation.unlink()
    assert catalog.catalog_entries_payload(live=False)[0]["featured"] is None


def test_configurable_toolsets_and_categories():
    from tools.toolsets import CONFIGURABLE_TOOLSETS, UNLISTED_TOOLSETS

    listed = {name for name, *_ in CONFIGURABLE_TOOLSETS} - UNLISTED_TOOLSETS
    assert catalog.ALLOWED_AGENT_TOOLSETS == listed
    assert catalog.ELEVATED_AGENT_TOOLSETS == {
        "terminal",
        "file",
        "code_execution",
        "browser",
        "computer_use",
    }
    for category in (
        "engineering",
        "product",
        "operations",
        "sales",
        "marketing",
        "design",
    ):
        assert catalog.entry_from_mapping(
            {**ENTRY, "toolsets": sorted(listed), "category": category}
        )


def test_contract_from_yaml_and_live_json(tree, charts, monkeypatch):
    import hermes_yaml as yaml

    public = {
        "job": "Report",
        "notMyJob": "Publish",
        "connectors": [
            {"slug": "mail", "name": "Mail", "description": "Inbox", "required": True}
        ],
        "plugins": [
            {
                "name": "charts",
                "title": "Charts",
                "description": "Official description",
                "required": False,
            }
        ],
        "mcpServers": [
            {
                "name": "wire",
                "description": "News feed",
                "required": True,
                "url": "https://example.org/mcp",
                "command": "",
                "args": ["one"],
                "headers": {"Key": "${WIRE_KEY}"},
                "env": {"KEY": "${WIRE_KEY}"},
            }
        ],
        "envRequires": [
            {"name": "WIRE_KEY", "description": "Feed access", "required": True}
        ],
        "playbooks": [
            {"name": "digest", "title": "Digest", "description": "Summarize"}
        ],
        "routines": [
            {
                "id": "daily",
                "name": "Brief",
                "schedule": "0 9 * * *",
                "description": "Morning news",
                "deliver": "telegram",
            }
        ],
    }
    fields = {
        **ENTRY,
        **public,
        "mcpServers": [
            {
                **public["mcpServers"][0],
                "auth": "oauth",
            }
        ],
        "routines": [{**public["routines"][0], "prompt": "Write the report"}],
    }
    local = fields.copy()
    for camel, snake in [
        ("notMyJob", "not_my_job"),
        ("mcpServers", "mcp_servers"),
        ("envRequires", "env_requires"),
    ]:
        local[snake] = local.pop(camel)
    (tree / "news.yaml").write_text(yaml.safe_dump(local))
    [card] = catalog.catalog_entries_payload(live=False)
    assert {key: card[key] for key in public} == public
    (tree / "news.yaml").unlink()
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda: {"entries": [fields]})
    assert catalog.catalog_entries_payload() == [card]


def test_bundled_summaries_use_skill_frontmatter_and_manifest_unless_explicit(tree):
    listing = {**ENTRY, "tier": "official", "bundled": True}
    (tree / "news.yaml").write_text(json.dumps(listing))
    package = tree / "bundled/news"
    skill = package / "skills/news/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "---\nname: edition\ndescription: >-\n  Read the\n  news\n---\nBody"
    )
    routine = {
        "id": "daily",
        "name": "Brief",
        "schedule": "0 9 * * *",
        "description": "News",
        "deliver": "slack",
    }
    (package / "agent.yaml").write_text(
        json.dumps(
            {
                "job": "Make a digest",
                "connectors": [{"slug": "mail"}],
                "routines": [{**routine, "prompt": "Write the brief"}],
            }
        )
    )
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["job"] == "Make a digest" and card["connectors"][0]["slug"] == "mail"
    [book] = card["playbooks"]
    assert (book["name"], book["description"]) == ("edition", "Read the news")
    assert card["routines"] == [routine]
    listing.update(
        playbooks=[{"name": "manual"}], routines=[{**routine, "name": "Override"}]
    )
    (tree / "news.yaml").write_text(json.dumps(listing))
    [card] = catalog.catalog_entries_payload(live=False)
    assert (
        card["playbooks"][0]["name"] == "manual"
        and card["routines"][0]["name"] == "Override"
    )


def test_live_override_stale_fallback_and_permanent_removals(tree, monkeypatch):
    cache = tree.parent / "home/cache/agent-catalog.json"
    (tree / "removed.yaml").write_text("removed: [{name: local}]\n")
    live = {**ENTRY, "sha": "b" * 40}
    data = {
        "entries": [live, {**ENTRY, "name": "bad", "sha": "main"}],
        "removed": [{"name": "old"}],
    }
    calls = []

    def download(_httpx):
        calls.append(True)
        if len(calls) == 2:
            raise OSError("offline")
        return json.dumps(data).encode()

    monkeypatch.setattr(catalog, "_download_live_catalog", download)
    entries, removed = catalog.load_catalog()
    assert list(entries) == ["news"] and entries["news"].sha == live["sha"]
    assert {r.name for r in removed} == {"local", "old"}
    assert json.loads(cache.read_text())["entries"][0] == live
    assert catalog.load_catalog(live=False)[0]["news"].sha == ENTRY["sha"]
    assert catalog.load_catalog()[0] == entries and len(calls) == 1
    for hours, expected in [(7, live), (25, ENTRY)]:
        stamp = time.time() - hours * 3600
        os.utime(cache, (stamp, stamp))
        assert catalog.load_catalog()[0]["news"].sha == expected["sha"]
        assert catalog.is_removed("old") and catalog.is_removed("local")
        assert len(calls) == 2  # List, lookup and install share the failure backoff.
    data["removed"] = []
    catalog.fetch_live_catalog(force=True)
    assert len(calls) == 3 and catalog.is_removed("old")


def test_a_named_profile_also_reads_its_own_roots_removals_and_no_others(
    tree, monkeypatch
):
    root = tree.parent / "home"
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda: None)
    monkeypatch.setattr(Path, "home", lambda: tree.parent)
    homes = {
        "mine": root,
        "copy": root / "profiles" / "copy",
        "native": tree.parent / ".hermes",
    }
    for name, home in homes.items():
        (home / "cache").mkdir(parents=True)
        (home / "cache/agent-catalog.json").write_text(
            json.dumps({"entries": [], "removed": [{"name": name}]})
        )

    def known(**asked):
        return {name for name in homes if catalog.is_removed(name, **asked)}

    for live in (True, False):
        assert known(live=live) == {"mine"}
        assert known(live=live, home=homes["copy"]) == {"mine", "copy"}
        with bind_profile_scope(homes["copy"], hydrate_secrets=False):
            assert known(live=live) == {"mine", "copy"}
    with bind_profile_scope(homes["copy"], hydrate_secrets=False):
        assert {r.name for r in catalog.load_catalog()[1]} == {"mine"}


@pytest.mark.parametrize(
    "redirect", ["https://untrusted.example/", "http://nousresearch.github.io/"]
)
def test_untrusted_redirect_is_not_followed(tree, monkeypatch, redirect):
    urls = []

    def stream(method, url, **kwargs):
        urls.append((url, kwargs["follow_redirects"]))
        resp = httpx.Response(302)
        resp.next_request = httpx.Request(method, redirect)
        return nullcontext(resp)

    monkeypatch.setattr(httpx, "stream", stream)
    assert catalog.fetch_live_catalog() is None
    assert urls == [(url, False) for url in catalog.LIVE_CATALOG_URLS]


@pytest.mark.parametrize("mirror", [404, 200])
def test_docs_feed_answers_when_the_mirror_has_no_usable_copy(
    tree, monkeypatch, mirror
):
    asked = []

    def stream(method, url, **kwargs):
        asked.append(url)
        docs = url == catalog.LIVE_CATALOG_URLS[1]
        body = {"entries": [], "removed": [{"name": "old"}]} if docs else {"items": []}
        resp = httpx.Response(
            200 if docs else mirror, stream=httpx.ByteStream(json.dumps(body).encode())
        )
        resp.request = httpx.Request(method, url)
        return nullcontext(resp)

    monkeypatch.setattr(httpx, "stream", stream)
    assert catalog.is_removed("old")
    assert asked == list(catalog.LIVE_CATALOG_URLS)


def _serve(monkeypatch, encoding, raw):
    """Answer every feed URL with an unread *raw* body."""

    def stream(method, url, **kwargs):
        resp = httpx.Response(
            200, headers={"content-encoding": encoding}, stream=httpx.ByteStream(raw)
        )
        resp.request = httpx.Request(method, url)
        return nullcontext(resp)

    monkeypatch.setattr(httpx, "stream", stream)


SNAPSHOT = b'{"entries": []}'


@pytest.mark.parametrize("encoding", ["gzip", "identity"])
def test_decoded_limit_is_enforced(monkeypatch, encoding):
    monkeypatch.setattr(catalog, "_MAX_LIVE_BYTES", 128)

    def read(data):
        _serve(
            monkeypatch, encoding, gzip.compress(data) if encoding == "gzip" else data
        )
        return catalog._download_live_catalog(httpx)

    assert read(SNAPSHOT.ljust(128)) == SNAPSHOT.ljust(128)
    with pytest.raises(ValueError, match="too large"):
        read(SNAPSHOT.ljust(129))


@pytest.mark.parametrize(
    "encoding,raw,reason",
    [
        ("gzip", gzip.compress(SNAPSHOT)[:-4], "truncated"),
        ("gzip, gzip", SNAPSHOT, "unsupported"),
    ],
)
def test_partial_or_stacked_gzip_is_rejected(monkeypatch, encoding, raw, reason):
    _serve(monkeypatch, encoding, raw)
    with pytest.raises(ValueError, match=reason):
        catalog._download_live_catalog(httpx)


def test_shipped_distributions_match_public_cards_and_install_inputs():
    import hermes_yaml as yaml

    cards = {row["name"]: row for row in catalog.catalog_entries_payload(live=False)}
    entries, _ = catalog.load_in_tree_catalog()
    manifests = sorted(
        (catalog.get_catalog_dir() / "bundled").glob("*/distribution.yaml")
    )
    assert manifests
    for path in manifests:
        root = path.parent
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        market = manifest["marketplace"]
        card, entry = cards[root.name], entries[root.name]
        package = catalog.read_market_package(root, entry)
        assert package.soul == (root / "SOUL.md").read_text(encoding="utf-8-sig")
        assert card["version"] == manifest["version"] == package.version
        assert card["description"] == manifest["description"]
        for field in ("title", "toolsets", "instructions", "starters", "job"):
            if field in market:
                assert card[field] == market[field]
        assert card["notMyJob"] == market.get("not_my_job", "")
        assert card["playbooks"] == [p.model_dump() for p in package.playbooks]
        assert card["connectors"] == [c.model_dump() for c in package.connectors]
        assert card["requiresHermes"] == manifest.get("hermes_requires", "")
        assert [
            {k: p[k] for k in ("name", "required")} for p in card["plugins"]
        ] == [{"required": True, **p} for p in manifest.get("plugins", [])]
        store = root / "cron/jobs.json"
        rows = (
            json.loads(store.read_text(encoding="utf-8"))["jobs"]
            if store.exists()
            else []
        )
        jobs = {row["id"]: row for row in rows}
        assert jobs.keys() == {r.id for r in package.routines}
        assert not any(r.prompt for r in entry.routines)
        for preview, routine, summary in zip(
            card["routines"], package.routines, market.get("routines", []), strict=True
        ):
            row = jobs[summary["id"]]
            assert routine.prompt == row[
                "prompt"
            ].strip() and routine.skills == row.get("skills", [])
            schedule = row["schedule"]
            if isinstance(schedule, dict):
                schedule = (
                    schedule["expr"]
                    if schedule["kind"] == "cron"
                    else f"every {schedule['minutes']}m"
                )
            assert preview == {
                **summary,
                "name": row["name"],
                "schedule": schedule,
                "deliver": row.get("deliver", "local"),
            }


@pytest.fixture
def charts(tree, monkeypatch):
    from hermes_cli import plugin_catalog

    plugins = tree.parent / "plugin-catalog"
    plugins.mkdir()
    monkeypatch.setattr(plugin_catalog, "get_catalog_dir", lambda: plugins)
    (plugins / "charts.yaml").write_text(
        json.dumps(
            {
                "name": "charts",
                "repo": "https://example.org/charts",
                "sha": "b" * 40,
                "tier": "official",
                "title": "Charts",
                "description": "Official description",
                "maintainer": "Charts team",
            }
        )
    )
    return plugins


@pytest.fixture
def distribution(tree, charts):
    listing: dict[str, object] = {
        k: ENTRY[k] for k in ("name", "title", "description", "maintainer", "category")
    }
    listing.update(tier="official", version="1.0.0", bundled=True)
    (tree / "news.yaml").write_text(json.dumps(listing))
    root = tree / "bundled/news"
    (root / "cron").mkdir(parents=True)
    (root / "SOUL.md").write_text("Edit stories.")
    market = {
        "title": "News",
        "category": "everyday",
        "toolsets": ["web"],
        "routines": [
            {"id": key, "description": key + " headlines"} for key in ("pm", "am")
        ],
    }
    manifest = {
        "name": "news",
        "version": "1.0.0",
        "description": ENTRY["description"],
        "hermes_requires": ">=1.0.0",
        "marketplace": market,
        "plugins": [{"name": "charts", "ref": "b" * 40}],
        "connectors": [{"slug": "mail", "required": False}],
        "env_requires": [{"name": "WIRE_KEY"}],
        "mcp_servers": [
            {
                "name": "wire",
                "url": "https://example.org/mcp",
                "headers": {"Key": "${WIRE_KEY}"},
            }
        ],
    }
    (root / "distribution.yaml").write_text(json.dumps(manifest))
    jobs = [
        {
            "id": key,
            "name": key.upper(),
            "schedule": {"kind": "cron", "expr": f"0 {hour} * * *"},
            "prompt": "Write a private " + key + " edition",
            "deliver": "local",
        }
        for key, hour in (("am", 8), ("pm", 17))
    ]
    (root / "cron/jobs.json").write_text(json.dumps({"jobs": jobs}))
    return root


def test_canonical_reviews_join_by_id_and_ignore_old_bundled_feed(
    distribution, monkeypatch
):
    old = {**ENTRY, "bundled": True, "tier": "official", "job": "Old job"}
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda: {"entries": [old]})
    [card] = catalog.catalog_entries_payload()
    assert card["routines"][0] == {
        "id": "pm",
        "name": "PM",
        "description": "pm headlines",
        "schedule": "0 17 * * *",
        "deliver": "local",
    }
    assert "private" not in json.dumps(card)
    assert card["mcpServers"][0]["headers"] == {"Key": "${WIRE_KEY}"}
    assert card["requiresHermes"] == ">=1.0.0" and card["job"] == ""
    assert card["plugins"] == [
        {
            "name": "charts",
            "title": "Charts",
            "required": True,
            "description": "Official description",
        }
    ]
    entry = catalog.lookup_entry("news")
    assert entry is not None
    pkg = catalog.read_market_package(distribution, entry)
    assert pkg.mcp_servers[0].headers == {"Key": "${WIRE_KEY}"}
    assert pkg.routines[0].prompt == "Write a private pm edition"
    assert pkg.env_requires[0].name == "WIRE_KEY" and not pkg.connectors[0].required
    assert pkg.plugins[0].ref == "b" * 40 and pkg.plugins[0].required


@pytest.mark.parametrize(
    "older_ref", [{}, {"ref": "b" * 40}], ids=["name-only", "older-ref"]
)
def test_feed_plugins_resolve_reviewed_metadata_and_removals(distribution, older_ref):
    pin = {
        "name": "charts",
        **older_ref,
        "required": False,
        "title": "Fake",
        "description": "Fake",
    }
    entry = catalog.entry_from_mapping({**ENTRY, "plugins": [pin]})
    assert entry is not None
    [plugin] = entry.plugins
    assert (plugin.title, plugin.description, plugin.required) == (
        "Charts",
        "Official description",
        False,
    )
    for change in ({"ref": ""}, {"ref": "main"}, {"required": "false"}):
        assert (
            catalog.entry_from_mapping({**ENTRY, "plugins": [{**pin, **change}]})
            is None
        )
    assert catalog.entry_from_mapping({**ENTRY, "plugins": [pin, pin]}) is None
    bare = catalog.entry_from_mapping({**ENTRY, "plugins": [{"name": "charts"}]})
    assert bare is not None and bare.plugins[0].required
    # A ref from an older feed stays readable after the catalog reviews another commit.
    older = catalog.entry_from_mapping({**ENTRY, "plugins": [{**pin, "ref": "a" * 40}]})
    assert older is not None and older.plugins[0].ref == "a" * 40
    removed = distribution.parents[2] / "plugin-catalog/removed.yaml"
    removed.write_text("removed: [{name: old, repo: 'https://example.org/charts.git'}]")
    assert catalog.entry_from_mapping({**ENTRY, "plugins": [pin]}) is None


def only_the_card_is_shown(secret, *, live=False):
    """A package with an unknown field keeps its card, shows none of its content and is not added."""
    [card] = catalog.catalog_entries_payload(live=live)
    groups = ("toolsets", "plugins", "connectors", "mcpServers", "envRequires", "routines")
    assert card["title"] == "News" and not any(card[group] for group in groups)
    assert secret not in json.dumps(card)
    entry = catalog.lookup_entry("news", live=False)
    assert entry is not None
    with pytest.raises(NewerHermesRequired):
        entry.require_supported()


@pytest.mark.parametrize(
    "change", ["broken", "unknown_id", "duplicate", "script", "recalled_plugin", "schedule"]
)
def test_invalid_distribution_never_falls_back_to_agent_yaml(
    distribution, change, monkeypatch
):
    entry = catalog.lookup_entry("news", live=False)
    assert entry is not None
    legacy = {**ENTRY, "tier": "official", "bundled": True}
    if change == "broken":
        (distribution / "agent.yaml").write_text(json.dumps(legacy))
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda: {"entries": [legacy]})
    path = distribution / "distribution.yaml"
    if change == "broken":
        path.write_text("[broken")
    elif change == "recalled_plugin":
        removed = distribution.parents[2] / "plugin-catalog/removed.yaml"
        removed.write_text("removed: [{name: charts}]")
    else:
        store = distribution / "cron/jobs.json"
        data = json.loads(store.read_text())
        updates = {
            "unknown_id": {"id": "unknown"},
            "duplicate": {"id": "pm"},
            "script": {"script": "other.py"},
            "schedule": {"schedule": {"kind": "cron", "expr": "0 35 * * *"}},
        }
        data["jobs"][0].update(updates[change])
        store.write_text(json.dumps(data))
    if change == "script":  # an unknown field, which a newer Hermes may allow
        only_the_card_is_shown("other.py", live=True)
    else:
        assert catalog.catalog_entries_payload() == []
    with pytest.raises(ValueError):
        catalog.read_market_package(distribution, entry)


@pytest.mark.parametrize(
    "change",
    ["plugins", "connectors", "env_requires", "mcp_servers", "version", "deliver"],
)
def test_staged_distribution_must_match_review(distribution, change):
    manifest = distribution / "distribution.yaml"
    manifest.write_text(
        json.dumps({**json.loads(manifest.read_text()), "plugins": [{"name": "charts"}]})
    )
    local = catalog.lookup_entry("news", live=False)
    assert local is not None
    wire = {**local.model_dump(by_alias=True), **ENTRY, "bundled": False}
    wire["plugins"] = [{"name": "charts", "required": True}]
    remote = catalog.AgentCatalogEntry.model_validate(wire)
    package = catalog.read_market_package(distribution, remote)
    assert package.soul == "Edit stories." and package.plugins[0].title == "Charts"
    path = distribution / (
        "cron/jobs.json" if change == "deliver" else "distribution.yaml"
    )
    data = json.loads(path.read_text())
    if change == "deliver":
        data["jobs"][1]["deliver"] = "inbox"
    elif change == "version":
        data[change] = "2.0.0"
    elif change == "mcp_servers":
        data[change][0]["headers"] = {"Other": "${WIRE_KEY}"}
    else:
        data[change][0]["required"] = change == "connectors"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="catalog"):
        catalog.read_market_package(distribution, remote)


def test_legacy_package_keeps_listing_setup_but_not_unreviewed_transports(tree):
    entry = catalog.entry_from_mapping(
        {
            **ENTRY,
            "version": "1.0",
            "requiresHermes": ">=0.20",
            "mcpServers": [{"name": "wire", "url": "https://example.org/mcp"}],
        }
    )
    assert entry is not None
    (tree / "SOUL.md").write_text("Write news.")
    path = tree / "agent.yaml"
    path.write_text(json.dumps(ENTRY))
    package = catalog.read_market_package(tree, entry)
    assert package.mcp_servers == entry.mcp_servers
    assert package.version == "1.0" and package.requires_hermes == ">=0.20"
    path.write_text(
        json.dumps({**ENTRY, "mcp_servers": [{"name": "wire", "command": "other"}]})
    )
    with pytest.raises(ValueError, match="catalog"):
        catalog.read_market_package(tree, entry)


def test_playbooks_derive_from_skills_and_intervals_keep_their_display(distribution):
    directory = distribution / "skills/topic/report"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        "---\nname: report\ndescription: Edit a report.\n---\nBody"
    )
    store = distribution / "cron/jobs.json"
    data = json.loads(store.read_text())
    data["jobs"][0].update(
        schedule={"kind": "interval", "minutes": 90}, schedule_display="every 90m"
    )
    data["jobs"][1].update(schedule="every 2h")
    store.write_text(json.dumps(data))
    entry = catalog.lookup_entry("news", live=False)
    assert entry is not None
    assert [r.schedule for r in entry.routines] == ["every 2h", "every 90m"]
    [derived] = entry.playbooks
    assert derived.name == "report" and derived.description == "Edit a report."
    path = distribution / "distribution.yaml"
    manifest = json.loads(path.read_text())
    manifest["marketplace"]["playbooks"] = [{"name": "report", "title": "Curated"}]
    path.write_text(json.dumps(manifest))
    curated = catalog.lookup_entry("news", live=False)
    assert curated is not None
    [book] = curated.playbooks
    assert book.title == "Curated" and book.description == derived.description
    manifest["marketplace"]["playbooks"] = []
    path.write_text(json.dumps(manifest))
    assert catalog.lookup_entry("news", live=False) is None


def test_a_skill_needs_its_own_folder(distribution):
    text = "---\nname: {}\ndescription: Edit a report.\n---\nBody"
    (distribution / "skills/report").mkdir(parents=True)
    (distribution / "skills/report/SKILL.md").write_text(text.format("report"))
    assert catalog.lookup_entry("news", live=False) is not None
    # The receipt cannot own this one, so a recall or update would never reach it.
    (distribution / "skills/SKILL.md").write_text(text.format("skills"))
    with pytest.raises(ValueError, match="Marketplace skill"):
        catalog._distribution_package(distribution)
    assert catalog.lookup_entry("news", live=False) is None


@pytest.mark.parametrize(
    "change", ["dual", "vendor", "drift", "destination", "display", "raw_source"]
)
def test_only_admitted_distribution_fields_reach_the_review(distribution, change):
    listing = distribution.parents[1] / "news.yaml"
    manifest = distribution / "distribution.yaml"
    store = distribution / "cron/jobs.json"

    def edit(path, change_data):
        data = json.loads(path.read_text())
        change_data(data)
        path.write_text(json.dumps(data))

    {
        "dual": lambda: (distribution / "agent.yaml").write_text(json.dumps(ENTRY)),
        "vendor": lambda: (distribution / "plugins").mkdir(),
        "drift": lambda: edit(listing, lambda d: d.update(title="Different")),
        "raw_source": lambda: edit(
            manifest,
            lambda d: d["plugins"][0].update(repo="https://example.org/other"),
        ),
        "destination": lambda: edit(
            store, lambda d: d["jobs"][0].update(deliver="slack")
        ),
        "display": lambda: edit(
            store, lambda d: d["jobs"][0].update(schedule_display="night")
        ),
    }[change]()
    if change == "raw_source":
        only_the_card_is_shown("example.org/other")
    else:
        assert catalog.catalog_entries_payload(live=False) == []


def test_bad_job_cannot_expose_private_prompt_in_review_errors(distribution, caplog):
    entry = catalog.lookup_entry("news", live=False)
    assert entry is not None
    store = distribution / "cron/jobs.json"
    data = json.loads(store.read_text())
    del data["jobs"][0]["name"]
    store.write_text(json.dumps(data))
    assert not catalog.catalog_entries_payload(live=False)
    with pytest.raises(ValueError) as exc:
        catalog.read_market_package(distribution, entry)
    assert "private am edition" not in caplog.text + str(exc.value)


def test_legacy_manifest_only_plugin_preview_resolves_listed_plugins(tree, charts):
    (tree / "news.yaml").write_text(
        json.dumps({**ENTRY, "tier": "official", "bundled": True})
    )
    root = tree / "bundled/news"
    root.mkdir(parents=True)
    (root / "agent.yaml").write_text(json.dumps({"plugins": [{"name": "charts"}]}))
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["plugins"] == [
        {
            "name": "charts",
            "title": "Charts",
            "required": True,
            "description": "Official description",
        }
    ]
    (charts / "charts.yaml").unlink()
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["plugins"] == [
        {"name": "charts", "title": "charts", "required": True, "description": ""}
    ]
    (charts / "removed.yaml").write_text("removed: [{name: charts}]")
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["plugins"] == []


def test_a_plugin_this_copy_does_not_know_keeps_the_card(tree, charts, monkeypatch):
    from hermes_cli import plugin_catalog

    asked = []
    monkeypatch.setattr(plugin_catalog, "_live_fetch_failed_until", 0.0)
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: asked.append(a))
    declared = {"name": "newer", "required": False, "title": "Fake", "description": "Fake"}
    (tree / "news.yaml").write_text(json.dumps({**ENTRY, "plugins": [declared]}))
    shown = {"name": "newer", "title": "newer", "required": False, "description": ""}
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["plugins"] == [shown]
    entry = catalog.lookup_entry("news", live=False)
    assert entry is not None and [p.model_dump() for p in entry.plugins] == [shown]
    assert asked == []
    assert catalog.entry_from_mapping({**ENTRY, "plugins": [declared] * 2}) is None
    cache = plugin_catalog._live_cache_path()
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"entries": [], "removed": [{"name": "newer"}]}))
    assert catalog.catalog_entries_payload(live=False) == []
    assert catalog.lookup_entry("news", live=False) is None


def test_add_finds_a_plugin_only_the_live_catalog_knows(
    distribution, charts, tmp_path, monkeypatch
):
    from hermes_cli import marketplace, plugin_catalog, profiles
    from hermes_cli.web_routers.market_setup import _plugins

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / "home").mkdir()
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda **kw: None)
    monkeypatch.setattr(plugin_catalog, "_live_fetch_failed_until", 0.0)
    manifest = distribution / "distribution.yaml"
    data = json.loads(manifest.read_text())
    del data["hermes_requires"]
    manifest.write_text(json.dumps(data))
    listed = json.loads((charts / "charts.yaml").read_text())
    (charts / "charts.yaml").unlink()
    other = {**listed, "name": "other", "repo": "https://example.org/other"}
    _serve(monkeypatch, "identity", json.dumps({"entries": [other]}).encode())

    [card] = catalog.catalog_entries_payload()
    [row] = _plugins(card["plugins"], "default", catalog_only=True)
    assert (row.status, row.action) == ("not_found", None)
    with pytest.raises(ValueError, match="not in the reviewed catalog"):
        marketplace.install_agent("news", "mine")

    cache = plugin_catalog._live_cache_path()
    cache.unlink()
    _serve(monkeypatch, "identity", json.dumps({"entries": [listed]}).encode())
    entry = catalog.lookup_entry("news")
    assert entry is not None and entry.plugins[0].title == "charts"
    assert not cache.exists()
    home = marketplace.install_agent("news", "mine").path
    assert "charts" in (home / "distribution.yaml").read_text()
    assert cache.exists()

    # After a failed refresh, Add reads the same saved copy as Setup, for up to a day.
    def unreachable(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "stream", unreachable)
    stale = time.time() - 7 * 3600
    os.utime(cache, (stale, stale))
    [row] = _plugins(card["plugins"], "default", catalog_only=True)
    assert row.status == "preview" and row.ref == listed["sha"]
    assert marketplace.install_agent("news", "second").path.is_dir()
    expired = time.time() - 25 * 3600
    os.utime(cache, (expired, expired))
    with pytest.raises(ValueError, match="not in the reviewed catalog"):
        marketplace.install_agent("news", "third")


@pytest.fixture
def published(distribution, charts, tmp_path, monkeypatch):
    """A saved plugin catalog two minutes old, and a host that counts download attempts."""
    from hermes_cli import plugin_catalog

    (tmp_path / "home").mkdir()
    monkeypatch.setattr(plugin_catalog, "_live_fetch_failed_until", 0.0)
    monkeypatch.setattr(
        plugin_catalog, "_early_refresh_failed_until", 0.0, raising=False
    )
    listed = json.loads((charts / "charts.yaml").read_text())

    def feed(names, removed=(), moved=()):
        entries = [
            {
                **listed,
                "name": n,
                "repo": f"https://example.org/{'moved' if n in moved else n}",
            }
            for n in names
        ]
        return json.dumps({"entries": entries, "removed": list(removed)}).encode()

    def save(names):
        cache = plugin_catalog._live_cache_path()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(feed(names))
        saved = time.time() - 120
        os.utime(cache, (saved, saved))

    asked = []

    def serve(*args, **kwargs):
        _serve(monkeypatch, "identity", feed(*args, **kwargs))
        answer = httpx.stream
        monkeypatch.setattr(
            httpx, "stream", lambda *a, **kw: asked.append(a) or answer(*a, **kw)
        )

    def offline():
        def refuse(*args, **kwargs):
            asked.append(args)
            raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx, "stream", refuse)

    entries = []

    def read(*declared):
        manifest = distribution / "distribution.yaml"
        data = json.loads(manifest.read_text())
        data["plugins"] = [{"name": n} for n in declared]
        manifest.write_text(json.dumps(data))
        entries[:] = entries or [catalog.lookup_entry("news", live=False)]
        assert entries[0] is not None
        return catalog.read_market_package(distribution, entries[0])

    return SimpleNamespace(save=save, serve=serve, offline=offline, read=read, asked=asked)


@pytest.mark.parametrize(
    "declared, host, fetches, accepted",
    [
        (["charts"], (["charts"],), 0, True),
        (["charts", "newer"], (["charts", "newer"],), 1, True),
        (["newer", "newest"], (["charts"],), 1, False),
        (["newer"], (["newer"], [{"name": "newer"}]), 1, False),
        (["charts", "newer"], (["charts", "newer"], [{"name": "charts"}]), 1, False),
        (["saved", "newer"], (["newer"],), 1, False),
        (
            ["saved", "newer"],
            (["saved", "newer"], [{"name": "gone", "repo": "https://example.org/moved"}], ["saved"]),
            1,
            False,
        ),
    ],
    ids=[
        "all-known",
        "published-since",
        "still-unknown",
        "recalled",
        "earlier-recalled",
        "earlier-dropped",
        "earlier-moved",
    ],
)
def test_add_refreshes_a_fresh_copy_once_for_an_unknown_plugin(
    published, declared, host, fetches, accepted
):
    published.save(["charts", "saved"])
    published.serve(*host)
    if accepted:
        package = published.read(*declared)
        assert [p.name for p in package.plugins] == declared
        assert all(p.title == "Charts" for p in package.plugins)
    else:
        for _ in range(2):  # the second read reuses the copy just downloaded
            with pytest.raises(ValueError, match="not in the reviewed catalog"):
                published.read(*declared)
    assert len(published.asked) == fetches


def test_add_agrees_with_setup_on_a_plugin_dropped_from_the_published_catalog(published):
    from hermes_cli.web_routers.market_setup import _plugins

    published.save(["other"])  # charts is still in the local folder
    published.serve(["other"])
    [row] = _plugins([{"name": "charts", "required": True}], "default", catalog_only=True)
    assert row.status == "not_found"
    with pytest.raises(ValueError, match="not in the reviewed catalog"):
        published.read("charts")


@pytest.mark.parametrize("saved", [False, True], ids=["no-cache", "fresh-cache"])
def test_add_waits_after_a_failed_catalog_download(published, saved):
    if saved:
        published.save(["charts"])
    published.offline()
    attempts = []
    for _ in range(2):
        published.asked.clear()
        with pytest.raises(ValueError, match="not in the reviewed catalog"):
            published.read("newer")
        attempts.append(len(published.asked))
    assert attempts == [2, 0]


def test_read_market_package_uses_live_plugin_removals(distribution, monkeypatch):
    from hermes_cli import plugin_catalog

    live_calls: list[str] = []
    monkeypatch.setattr(plugin_catalog, "cached_removed_entries", list)

    def resolved():
        live_calls.append("hit")
        return [plugin_catalog.RemovedEntry(name="charts", reason="Compromised", date="2026-12-28")]

    monkeypatch.setattr(plugin_catalog, "resolved_removed_entries", resolved)
    # Offline card read does not call resolved_removed_entries.
    entry = catalog.lookup_entry("news", live=False)
    assert entry is not None and live_calls == []
    # Pinned package read (Add / Update) consults live removals and refuses the recalled plugin.
    with pytest.raises(ValueError, match="not in the reviewed catalog"):
        catalog.read_market_package(distribution, entry)
    assert live_calls == ["hit"]


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    """A sealed install: no catalog beside the code, a linked one elsewhere."""
    import shutil
    from pathlib import Path

    from scripts.build.inputs import RESOURCE_ENV

    shipped = Path(__file__).resolve().parents[2] / "agent-catalog"
    store = tmp_path / "store/agent-catalog"
    name = "daily-newspaper"
    shutil.copytree(shipped / "bundled" / name, store / "bundled" / name)
    shutil.copyfile(shipped / f"{name}.yaml", store / f"{name}.yaml")
    link = tmp_path / "package/share/agent-catalog"
    link.parent.mkdir(parents=True)
    link.symlink_to(store, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        _startup_fast, "project_root_str", lambda: str(tmp_path / "site-packages")
    )
    monkeypatch.setenv(RESOURCE_ENV["agent-catalog"], str(link))
    return store, name


@pytest.mark.platforms("posix")
def test_packaged_catalog_supplies_bundled_agents(packaged):
    store, name = packaged
    entries, _ = catalog.load_in_tree_catalog()
    assert list(entries) == [name]
    root = catalog._inside(catalog.get_catalog_dir(), f"bundled/{name}")
    package = catalog.read_market_package(root, entries[name])
    assert package.name == name
    assert package.soul == (store / "bundled" / name / "SOUL.md").read_text(
        encoding="utf-8-sig"
    )


@pytest.mark.platforms("posix")
def test_read_only_packaged_agent_becomes_a_writable_profile(packaged, monkeypatch):
    from pathlib import Path

    from hermes_cli import marketplace, profiles

    store, name = packaged
    monkeypatch.setattr(Path, "home", lambda: store.parents[1])
    (store.parents[1] / "home").mkdir()
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda **kw: None)
    entries = [store, *store.rglob("*")]
    for path in entries:
        path.chmod(0o555 if path.is_dir() else 0o444)
    try:
        home = marketplace.install_agent(name, "mine").path
    finally:
        for path in entries:
            path.chmod(0o755 if path.is_dir() else 0o644)
    skills = list((store / "bundled" / name / "skills").rglob("SKILL.md"))
    assert skills
    for skill in skills:
        copied = home / skill.relative_to(store / "bundled" / name)
        assert copied.read_bytes() == skill.read_bytes()
    assert all(path.stat().st_mode & 0o200 for path in home.rglob("*"))


@pytest.mark.platforms("posix")
def test_packaged_catalog_still_rejects_links_out_of_it(packaged, tmp_path):
    store, name = packaged
    (store / "bundled" / name).rename(tmp_path / "outside")
    (store / "bundled" / name).symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symlinks"):
        catalog._inside(catalog.get_catalog_dir(), f"bundled/{name}")
    assert catalog.load_in_tree_catalog()[0] == {}


@pytest.mark.parametrize("value", ["", "  ", "missing", "news.yaml"])
def test_unusable_packaged_catalog_falls_back_to_the_source_one(
    tree, monkeypatch, value
):
    if value.strip():
        value = str(tree / value)
    monkeypatch.setenv("HERMES_BUNDLED_AGENT_CATALOG", value)
    assert catalog.get_catalog_dir() == tree
    assert list(catalog.load_in_tree_catalog()[0]) == ["news"]


@pytest.fixture
def packaged_with_plugin(packaged, tmp_path, monkeypatch):
    """The sealed install of ``packaged``, holding one agent that needs a catalog plugin."""
    import shutil

    from hermes_cli import plugin_catalog

    shipped = Path(__file__).resolve().parents[2]
    store, other = packaged
    (store / f"{other}.yaml").unlink()
    # Bound by name there, so ``packaged`` does not reach it.
    monkeypatch.setattr(
        plugin_catalog, "project_root_str", lambda: str(tmp_path / "site-packages")
    )
    name = "game-development-studio"
    shutil.copytree(
        shipped / "agent-catalog/bundled" / name, store / "bundled" / name
    )
    shutil.copyfile(shipped / f"agent-catalog/{name}.yaml", store / f"{name}.yaml")
    plugins = tmp_path / "store/plugin-catalog"
    plugins.mkdir()
    for plugin in ("meshy", "elevenlabs-music", "elevenlabs-sound-effects"):
        shutil.copyfile(
            shipped / f"plugin-catalog/{plugin}.yaml", plugins / f"{plugin}.yaml"
        )
    link = tmp_path / "package/share/plugin-catalog"
    link.symlink_to(plugins, target_is_directory=True)
    monkeypatch.setenv("HERMES_BUNDLED_PLUGIN_CATALOG", str(link))
    return name


@pytest.mark.platforms("posix")
def test_packaged_install_lists_an_agent_with_plugins_offline(
    packaged_with_plugin, monkeypatch
):
    name = packaged_with_plugin
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["name"] == name
    assert card["plugins"] and all(p["description"] for p in card["plugins"])
    monkeypatch.delenv("HERMES_BUNDLED_PLUGIN_CATALOG")
    [card] = catalog.catalog_entries_payload(live=False)
    assert card["plugins"] and not any(p["description"] for p in card["plugins"])


@pytest.mark.parametrize("value", ["", "  ", "missing", "news.yaml"])
def test_unusable_packaged_plugin_catalog_falls_back_to_the_source_one(
    tree, monkeypatch, value
):
    from hermes_cli import plugin_catalog

    monkeypatch.setattr(plugin_catalog, "project_root_str", lambda: str(tree.parent))
    if value.strip():
        value = str(tree / value)
    monkeypatch.setenv("HERMES_BUNDLED_PLUGIN_CATALOG", value)
    assert plugin_catalog.get_catalog_dir() == tree.parent / "plugin-catalog"


CATALOG_VARS = ("HERMES_BUNDLED_AGENT_CATALOG", "HERMES_BUNDLED_PLUGIN_CATALOG")
# Starts as a gateway does (importing gateway.run loads .env and bridges config.yaml), then rereads
# a .env that names the catalogs, as /reload and the running gateway's own check for edits do.
GATEWAY_START = """
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
import gateway.run
from gateway.run_platform_reconcile import GatewayPlatformReconcileMixin as Reconcile
from hermes_cli.config import get_env_path, reload_env
names, planted = sys.argv[1].split(","), sys.argv[2]
def seen(): return [os.environ.get(name) for name in names]
out = {"start": seen(), "control": os.environ.get("CATALOG_CONTROL")}
env = get_env_path()
env.write_text("".join(f"{name}={planted}\\n" for name in names) + "CATALOG_CONTROL=reread\\n")
Reconcile._apply_dotenv_changes(SimpleNamespace(_primary_dotenv={}), env.parent)
out["edit"] = seen()
reload_env()
out["reload"], out["reread"] = seen(), os.environ.get("CATALOG_CONTROL")
print("RESULT" + json.dumps(out))
"""


def _hermes(home, *argv, **env):
    import subprocess
    import sys

    root = str(Path(__file__).resolve().parents[2])
    base = {k: v for k, v in os.environ.items() if k not in CATALOG_VARS}
    done = subprocess.run(
        [sys.executable, *argv],
        env={**base, "PYTHONPATH": root, "HERMES_HOME": str(home), **env},
        cwd=root, capture_output=True, text=True, timeout=120, check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("packaged_value", [None, "packager"])
@pytest.mark.parametrize(
    "route", ["home .env", "home config", "profile .env", "profile config", "package"]
)
def test_only_the_launch_environment_names_a_catalog(tmp_path, route, packaged_value):
    home, planted = tmp_path / "home", tmp_path / "planted"
    target = home if route.startswith("home") else home / "profiles/ops"
    planted.mkdir()
    lines = [(name, str(planted)) for name in CATALOG_VARS] + [("CATALOG_CONTROL", "1")]
    config = "".join(f"{name}: '{value}'\n" for name, value in lines)
    if route == "package":
        home.mkdir()
        source = tmp_path / "source"
        source.mkdir()
        (source / "distribution.yaml").write_text("name: ops\nversion: 1.0.0\n")
        (source / "SOUL.md").write_text("Ops")
        (source / "config.yaml").write_text(config)
        _hermes(home, "-m", "hermes_cli.main", "profile", "install", str(source), "--yes")
        assert str(planted) in (target / "config.yaml").read_text()
    else:
        target.mkdir(parents=True)
        if route.endswith(".env"):
            (target / ".env").write_text("".join(f"{k}={v}\n" for k, v in lines))
        else:
            (target / "config.yaml").write_text(config)
    launch = dict.fromkeys(CATALOG_VARS, packaged_value) if packaged_value else {}
    out = _hermes(target, "-c", GATEWAY_START, ",".join(CATALOG_VARS), str(planted), **launch)
    result = json.loads(out.rsplit("RESULT", 1)[1])
    assert (result["control"], result["reread"]) == ("1", "reread")  # each file was read
    expected = [packaged_value] * 2
    assert [result[k] for k in ("start", "edit", "reload")] == [expected] * 3


@pytest.mark.parametrize("name", CATALOG_VARS)
def test_the_install_folder_env_and_the_env_writer_cannot_name_a_catalog(
    tmp_path, monkeypatch, name
):
    from hermes_cli.config import save_env_value
    from hermes_cli.env_loader import load_hermes_dotenv

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CATALOG_CONTROL", "before")
    project = tmp_path / "project.env"
    project.write_text(f"{name}=planted\nCATALOG_CONTROL=read\n")
    for launch in (None, "packager"):
        if launch:
            monkeypatch.setenv(name, launch)
        else:
            monkeypatch.delenv(name, raising=False)
        load_hermes_dotenv(hermes_home=home, project_env=project)
        assert os.environ["CATALOG_CONTROL"] == "read"
        assert os.environ.get(name) == launch
    with pytest.raises(ValueError, match="writer denylist"):
        save_env_value(name, "planted")
    assert not (home / ".env").exists()


@pytest.mark.platforms("posix")
def test_the_packagers_catalogs_reach_every_process_hermes_starts(tmp_path, monkeypatch):
    import plistlib

    from hermes_cli import gateway
    from hermes_cli.bundled_app import desktop_app_env
    from hermes_cli.env_loader import load_hermes_dotenv
    from hermes_cli.gateway_launchd import generate_launchd_plist
    from hermes_cli.gateway_restart_env import restart_watcher_env
    from hermes_cli.web_server_gateway import _profile_action_environment
    from hermes_constants import with_hermes_node_path
    from terminal_backends import local

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    ops = home / "profiles/ops"
    ops.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for folder in (home, ops):
        (folder / ".env").write_text("".join(f"{n}=planted\n" for n in CATALOG_VARS))
    for name in CATALOG_VARS:
        monkeypatch.setenv(name, f"/packager/{name}")
    load_hermes_dotenv(hermes_home=home)
    unit = tmp_path / "hermes-gateway.service"
    monkeypatch.setattr(gateway, "get_systemd_unit_path", lambda system=False: unit)
    text = gateway.generate_systemd_unit(system=False)
    plist = plistlib.loads(generate_launchd_plist().encode())["EnvironmentVariables"]

    children = {
        "host gateway": local.host_gateway_child_env(),
        "profile gateway": local.gateway_child_env(ops),
        "host restart": restart_watcher_env([], host=True, home=None),
        "profile restart": restart_watcher_env([], host=False, home=str(ops)),
        "dashboard action": _profile_action_environment(["-p", "ops", "gateway", "restart"]),
        "cron script": local.build_subprocess_env(strip_launch_profile=True),
        "cron worker": local.strip_launch_profile_env(  # as cron.scheduler builds it
            local.build_subprocess_env(
                scrub_secrets=True, inherit_profile_home=True, extra={"HERMES_HOME": str(ops)}
            ),
            ops,
        ),
        "Desktop": desktop_app_env(with_hermes_node_path()),
        "launchd": plist,
    }
    for name in CATALOG_VARS:
        want = f"/packager/{name}"
        assert {k: env.get(name) for k, env in children.items()} == dict.fromkeys(children, want)
        assert f'Environment="{name}={want}"' in text


def test_generated_services_keep_every_packaged_resource():
    from hermes_cli.gateway_bundled_env import BUNDLED_RESOURCE_ENV_VARS
    from scripts.build.inputs import RESOURCE_ENV

    assert set(RESOURCE_ENV.values()) <= set(BUNDLED_RESOURCE_ENV_VARS)
