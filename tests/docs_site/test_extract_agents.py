"""Behavioral contracts for the agent Marketplace and live catalog feeds."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import hermes_yaml as yaml
import pytest

EXTRACT = (
    Path(__file__).resolve().parents[2]
    / "apps"
    / "docs"
    / "scripts"
    / "extract-agents.py"
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("extract_agents", EXTRACT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_entry(catalog, name, **overrides):
    entry = {
        "name": name,
        "title": name.title(),
        "description": "Summarize recent news.",
        "maintainer": "Example Group",
        "tier": "community",
        "category": "everyday",
        "toolsets": ["web"],
        "repo": f"https://github.com/example/{name}",
        "sha": "abcdef01" * 5,
        **overrides,
    }
    entry = {key: value for key, value in entry.items() if value is not None}
    (catalog / f"{name}.yaml").write_text(yaml.safe_dump(entry), encoding="utf-8")
    return entry


def _read(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def test_main_emits_both_schemas_counts_and_bundled_art(mod, tmp_path, monkeypatch):
    catalog = tmp_path / "agent-catalog"
    bundle = catalog / "bundled" / "desk"
    bundle.mkdir(parents=True)
    (bundle / "agent.yaml").write_text(
        "name: desk\ntoolsets: [web]\n", encoding="utf-8"
    )
    (bundle / "SOUL.md").write_text("Check sources.", encoding="utf-8")
    (bundle / "avatar.webp").write_bytes(b"desk avatar")
    desk = _write_entry(
        catalog,
        "desk",
        tier="official",
        bundled=True,
        category="research",
        repo=None,
        sha=None,
        toolsets=["vision", "web"],
    )
    news = _write_entry(
        catalog,
        "news",
        docs_url="https://example.com/docs",
        requires_hermes=">=0.19",
        instructions="Pick a topic.",
        starters=[{"label": "Start", "prompt": "What's new?"}],
        tags=["daily"],
        pack="newsroom",
        subdir="agents/news",
        version="v1.2",
        image="https://raw.githubusercontent.com/example/news/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/banner.webp",
    )
    (catalog / "removed.yaml").write_text(
        "removed:\n  - name: gone\n", encoding="utf-8"
    )
    picks = tmp_path / "apps/shared/src/catalog-curation.json"
    picks.parent.mkdir(parents=True)
    picks.write_text(
        json.dumps({"featured": {"agents": ["missing", "desk"]}}), encoding="utf-8"
    )
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    out = tmp_path / "api"
    assert mod.main(catalog, out) == 0
    bundled, community = _read(out, "agents.json")
    assert bundled["bundled"] is True and bundled["featured"] == 2
    assert bundled["repo"] == bundled["sha"] == bundled["shaShort"] == ""
    assert bundled["avatarPath"] == "/docs/api/agent-art/desk.webp"
    assert (out / "agent-art/desk.webp").read_bytes() == b"desk avatar"
    assert community["avatarPath"] == "" and community["bundled"] is False
    assert community["featured"] is None
    assert (
        community["maintainerSlug"] == "example-group"
        and community["shaShort"] == "abcdef0"
    )
    assert (
        community["docsUrl"] == news["docs_url"]
        and community["requiresHermes"] == news["requires_hermes"]
    )
    for key in news.keys() - {"docs_url", "requires_hermes"}:
        assert community[key] == news[key]
    meta = _read(out, "agents-meta.json")
    assert meta["total"] == 2 and meta["removedCount"] == 1
    assert meta["byTier"] == {"official": 1, "verified": 0, "community": 1}
    assert meta["byCategory"] == {"research": 1, "everyday": 1}
    assert _read(out, "agent-catalog.json") == {
        "generated_at": meta["generatedAt"],
        "entries": [desk, news],
        "removed": [{"name": "gone"}],
    }


def test_bad_entries_are_skipped_in_both_feeds(mod, tmp_path, capsys):
    (tmp_path / "broken.yaml").write_text("name: [oops", encoding="utf-8")
    _write_entry(tmp_path, "no-pin", sha=None)
    _write_entry(tmp_path, "forbidden", toolsets=["context_engine"])
    _write_entry(tmp_path, "untrusted", bundled=True)
    good = _write_entry(tmp_path, "good")
    out = tmp_path / "api"
    assert mod.main(tmp_path, out) == 0
    assert [e["name"] for e in _read(out, "agents.json")] == ["good"]
    assert _read(out, "agent-catalog.json")["entries"] == [good]
    err = capsys.readouterr().err
    assert all(
        name in err for name in ("broken.yaml", "no-pin", "forbidden", "untrusted")
    )


def test_invalid_cosmetics_are_dropped_without_losing_entry(mod, tmp_path):
    _write_entry(
        tmp_path,
        "desk",
        image="https://example.com/art",
        docs_url="https://[",
        version="bad value",
    )
    dates = {
        "desk.yaml": {
            "addedAt": "2026-01-01T00:00:00Z",
            "updatedAt": "2026-02-01T00:00:00Z",
        }
    }
    (entry,) = mod.load_catalog_entries(tmp_path, dates=dates)
    assert entry["image"] == entry["docsUrl"] == entry["version"] == ""
    assert entry["addedAt"] == dates["desk.yaml"]["addedAt"]
    assert entry["updatedAt"] == dates["desk.yaml"]["updatedAt"]


def test_missing_catalog_still_publishes_empty_feeds(tmp_path):
    out = tmp_path / "api"
    result = subprocess.run(
        [
            sys.executable,
            str(EXTRACT),
            "--catalog-dir",
            str(tmp_path / "missing"),
            "--output-dir",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert _read(out, "agents.json") == []
    meta = _read(out, "agents-meta.json")
    assert meta["total"] == meta["removedCount"] == 0
    assert meta["byTier"] == {"official": 0, "verified": 0, "community": 0}
    assert meta["byCategory"] == {}
    assert _read(out, "agent-catalog.json") == {
        "generated_at": meta["generatedAt"],
        "entries": [],
        "removed": [],
    }


def test_bundled_contract_enrichment_preserves_raw_feed(mod, tmp_path):
    bundle = tmp_path / "bundled/desk"
    skill = bundle / "skills/review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: review-notes\ndescription: >-\n  Review notes:\n  check sources.\n---\nBody.",
        encoding="utf-8",
    )
    (bundle / "SOUL.md").write_text("Review notes.", encoding="utf-8")
    routine = {
        "id": "weekly",
        "name": "Weekly",
        "schedule": "0 9 * * 1",
        "description": "Recap",
        "deliver": "local",
    }
    apps = {
        "job": "Check notes.",
        "not_my_job": "Send notes.",
        "connectors": [{"slug": "notes", "name": "Notes", "required": False}],
        "plugins": [{"name": "calendar", "description": "Check dates"}],
        "mcp_servers": [{"name": "docs", "url": "https://example.org/mcp"}],
        "env_requires": [{"name": "NOTES_DIR", "required": True}],
    }
    manifest = {
        "name": "desk",
        "toolsets": ["file"],
        **apps,
        "routines": [{**routine, "prompt": "Check notes."}],
    }
    (bundle / "agent.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    listing = dict(
        tier="official",
        category="operations",
        bundled=True,
        repo=None,
        sha=None,
        toolsets=["terminal", "file", "browser"],
    )
    raw = _write_entry(tmp_path, "desk", **listing)
    out = tmp_path / "api"
    assert mod.main(tmp_path, out) == 0
    (page,) = _read(out, "agents.json")
    assert page["playbooks"] == [
        {"name": "review-notes", "description": "Review notes: check sources."}
    ]
    assert page["routines"] == [routine]
    for key, field in [
        ("job", "job"),
        ("not_my_job", "notMyJob"),
        ("plugins", "plugins"),
        ("connectors", "connectors"),
        ("mcp_servers", "mcpServers"),
        ("env_requires", "envRequires"),
    ]:
        assert page[field] == apps[key]
    assert _read(out, "agent-catalog.json")["entries"] == [raw]

    _write_entry(
        tmp_path,
        "desk",
        **listing,
        job="Catalog job",
        not_my_job="Catalog boundary",
        connectors=[],
        plugins=[],
        mcp_servers=[],
        env_requires=[],
        playbooks=[],
        routines=[],
    )
    (page,) = mod.load_catalog_entries(tmp_path)
    assert (page["job"], page["notMyJob"]) == ("Catalog job", "Catalog boundary")
    for key in (
        "connectors",
        "plugins",
        "mcpServers",
        "envRequires",
        "playbooks",
        "routines",
    ):
        assert page[key] == []


def test_explicit_contract_in_community_entry(mod, tmp_path):
    _plugin(tmp_path / "plugin-catalog", "editor", "c" * 40)
    catalog = tmp_path / "agent-catalog"
    catalog.mkdir()
    raw = _write_entry(
        catalog,
        "notes",
        category="product",
        job="Write notes.",
        not_my_job="Send notes.",
        connectors=[{"slug": "notes"}],
        plugins=[{"name": "editor", "required": True}],
        mcp_servers=[{"name": "search", "command": "search", "args": ["notes"]}],
        env_requires=[{"name": "NOTES_DIR"}],
        playbooks=[{"name": "brief", "title": "Brief"}],
        routines=[{"id": "daily", "name": "Daily", "schedule": "0 9 * * *"}],
    )
    _write_entry(catalog, "invalid", connectors=[{"slug": "bad name"}])
    (page,) = mod.load_catalog_entries(catalog)
    for key in ("job", "connectors", "plugins", "playbooks", "routines"):
        assert page[key] == raw[key]
    assert page["notMyJob"] == raw["not_my_job"]
    assert page["mcpServers"] == raw["mcp_servers"]
    assert page["envRequires"] == raw["env_requires"]
    assert (page["repo"], page["sha"]) == (raw["repo"], raw["sha"])


def _plugin(directory, name, sha):
    directory.mkdir(exist_ok=True)
    (directory / "removed.yaml").write_text("removed: []\n", encoding="utf-8")
    plugin = {
        "name": name,
        "repo": f"https://github.com/example/{name}",
        "sha": sha,
        "title": name.title(),
        "maintainer": "Example",
        "description": "A tool.",
    }
    (directory / f"{name}.yaml").write_text(yaml.safe_dump(plugin), encoding="utf-8")


@pytest.mark.parametrize("with_plugins", [True, False])
def test_distribution_publishes_one_complete_preview_in_both_feeds(
    mod, tmp_path, with_plugins
):
    catalog = tmp_path / "agent-catalog"
    bundle = catalog / "bundled/studio"
    skill = bundle / "skills/review"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: review\ndescription: Check work.\n---\nRead it.", encoding="utf-8"
    )
    (bundle / "SOUL.md").write_text("Review work.", encoding="utf-8")
    (bundle / "avatar.webp").write_bytes(b"studio")
    card = _write_entry(
        catalog,
        "studio",
        tier="official",
        bundled=True,
        repo=None,
        sha=None,
        toolsets=None,
        version="1.0.0",
        tags=["studio"],
    )
    deps = []
    if with_plugins:
        for name, char in [("draw", "a"), ("paint", "b"), ("sound", "c")]:
            _plugin(tmp_path / "plugin-catalog", name, char * 40)
            deps.append({"name": name, "required": name != "sound"})
    job = {"id": "audit", "name": "Audit", "schedule": "0 9 * * 1", "deliver": "local"}
    if not with_plugins:  # An on-demand pack needs no cron store.
        (bundle / "cron").mkdir()
        schedule = {"kind": "cron", "expr": job["schedule"], "display": job["schedule"]}
        authored = {
            **job,
            "schedule": schedule,
            "schedule_display": job["schedule"],
            "skills": ["review"],
            "prompt": "Scheduler only.",
        }
        (bundle / "cron/jobs.json").write_text(
            json.dumps({"jobs": [authored]}), encoding="utf-8"
        )
    market = {
        "title": card["title"],
        "category": card["category"],
        "tags": card["tags"],
        "job": "Review.",
        "not_my_job": "Publish.",
        "instructions": "Share your draft.",
        "toolsets": ["file"],
        "starters": [{"label": "Review", "prompt": "Check my work."}],
        "playbooks": [{"name": "review", "title": "Review"}],
        "routines": []
        if with_plugins
        else [{"id": "audit", "description": "Review weekly."}],
    }
    setup = {
        "connectors": [{"slug": "notes", "required": False}],
        "env_requires": [{"name": "NOTES_DIR", "required": True}],
        "mcp_servers": [{"name": "docs", "url": "https://example.org/mcp"}],
    }
    dist = {
        "name": "studio",
        "version": card["version"],
        "description": card["description"],
        "author": card["maintainer"],
        "license": "MIT",
        "hermes_requires": ">=0.19",
        "marketplace": market,
        **setup,
    }
    if deps:
        dist["plugins"] = [
            {k: v for k, v in p.items() if k != "required" or not v} for p in deps
        ]
    (bundle / "distribution.yaml").write_text(yaml.safe_dump(dist), encoding="utf-8")
    out = tmp_path / "api"
    assert mod.main(catalog, out) == 0
    (raw,) = _read(out, "agent-catalog.json")["entries"]
    (page,) = _read(out, "agents.json")
    assert raw == {
        **card,
        **market,
        **setup,
        "plugins": deps,
        "requires_hermes": ">=0.19",
        "playbooks": [
            {"name": "review", "title": "Review", "description": "Check work."}
        ],
        "routines": [] if with_plugins else [{**job, "description": "Review weekly."}],
    }
    for key in (
        "toolsets",
        "connectors",
        "plugins",
        "playbooks",
        "routines",
        "instructions",
        "starters",
        "job",
    ):
        assert page[key] == raw[key]
    for key, alias in [
        ("mcp_servers", "mcpServers"),
        ("not_my_job", "notMyJob"),
        ("env_requires", "envRequires"),
        ("requires_hermes", "requiresHermes"),
    ]:
        assert page[alias] == raw[key] and key not in page
    assert "Scheduler only." not in json.dumps([page, raw])


def test_removed_and_unreviewed_entries_never_reach_either_feed(mod, tmp_path):
    _write_entry(tmp_path, "new-name", repo="https://github.com/example/old.git")
    _write_entry(tmp_path, "unlisted", plugins=[{"name": "draw"}])
    _write_entry(tmp_path, "pinned", plugins=[{"name": "draw", "ref": "c" * 40}])
    _write_entry(tmp_path, "gone")
    (tmp_path / "removed.yaml").write_text(
        "removed:\n- name: gone\n  repo: https://github.com/Example/OLD\n"
    )
    out = tmp_path / "api"
    assert mod.main(tmp_path, out) == 0
    assert (
        _read(out, "agents.json") == _read(out, "agent-catalog.json")["entries"] == []
    )
    assert _read(out, "agents-meta.json")["removedCount"] == 1
    (tmp_path / "removed.yaml").write_text("removed: invalid\n", encoding="utf-8")
    assert (
        mod.main(tmp_path, out) == 1
    )  # Don't replace the last good removal list with [] on error.
    assert _read(out, "agent-catalog.json")["removed"] == [
        {"name": "gone", "repo": "https://github.com/Example/OLD"}
    ]


def test_bundle_changes_affect_updated_date_without_resetting_added_date(
    mod, tmp_path, monkeypatch
):
    def local_git(command, **kwargs):
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        history = "\x002026-11-20\nM\tbundled/desk/cron/jobs.json\n\x002026-10-10\nA\tdesk.yaml\n"
        return subprocess.CompletedProcess(
            command, 0, stdout="false" if command[1] == "rev-parse" else history
        )

    monkeypatch.setattr(mod.subprocess, "run", local_git)
    assert mod.load_git_dates(tmp_path)["desk.yaml"] == {
        "addedAt": "2026-10-10",
        "updatedAt": "2026-11-20",
    }
