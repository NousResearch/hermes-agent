"""Tests for website/scripts/extract-plugins.py.

Behavioral contracts for the plugin catalog feed extractor:

1. Reads ``plugin-catalog/*.yaml`` entries (skipping ``removed.yaml``) and
   emits ``plugins.json`` rows carrying name/repo/sha/tier/capabilities plus
   a synthesized ``hermes plugins install <name>`` command.
2. Entries missing any of name/repo/sha are skipped (logged, not fatal).
3. A missing ``plugin-catalog/`` directory degrades gracefully: empty
   catalog list, zero counts in the meta sidecar, exit 0 — the docs build
   must stay green before the catalog directory lands on main.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACT = REPO_ROOT / "website" / "scripts" / "extract-plugins.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("extract_plugins", EXTRACT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_entry(catalog_dir: Path, name: str, **overrides) -> Path:
    import hermes_yaml as yaml

    entry = {
        "name": name,
        "repo": f"https://github.com/example/{name}",
        "sha": "38fe0fb53eff98d477f807432e965429e665ca33",
        "description": f"{name} does things.",
        "maintainer": "Example",
        "tier": "community",
    }
    entry.update(overrides)
    # Drop keys explicitly set to None so tests can simulate missing fields.
    entry = {k: v for k, v in entry.items() if v is not None}
    path = catalog_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(entry), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Entry loading + validation
# --------------------------------------------------------------------------

def test_valid_entry_is_extracted_with_install_command(mod, tmp_path):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(
        catalog,
        "example-plugin",
        tier="official",
        docs_url="https://example.com/docs",
        requires_hermes=">=0.19",
        platforms=["linux"],
        capabilities={
            "provides_tools": ["do_thing"],
            "provides_hooks": ["on_start"],
            "provides_middleware": [],
            "requires_env": ["EXAMPLE_TOKEN"],
        },
    )

    entries = mod.load_catalog_entries(catalog)

    assert len(entries) == 1
    e = entries[0]
    assert e["name"] == "example-plugin"
    assert e["repo"] == "https://github.com/example/example-plugin"
    assert e["sha"] == "38fe0fb53eff98d477f807432e965429e665ca33"
    assert e["shaShort"] == "38fe0fb"
    assert e["tier"] == "official"
    assert e["maintainer"] == "Example"
    assert e["requiresHermes"] == ">=0.19"
    assert e["platforms"] == ["linux"]
    assert e["docsUrl"] == "https://example.com/docs"
    assert e["capabilities"]["providesTools"] == ["do_thing"]
    assert e["capabilities"]["providesHooks"] == ["on_start"]
    assert e["capabilities"]["requiresEnv"] == ["EXAMPLE_TOKEN"]
    assert e["installCommand"] == "hermes plugins install example-plugin"


def test_entries_missing_required_fields_are_skipped(mod, tmp_path, capsys):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "good-plugin")
    _write_entry(catalog, "no-sha", sha=None)
    _write_entry(catalog, "no-repo", repo=None)

    entries = mod.load_catalog_entries(catalog)

    assert [e["name"] for e in entries] == ["good-plugin"]
    err = capsys.readouterr().err
    assert "no-sha" in err
    assert "no-repo" in err


def test_removed_yaml_is_not_treated_as_an_entry(mod, tmp_path):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "kept-plugin")
    (catalog / "removed.yaml").write_text(
        "removed:\n  - name: evil-plugin\n    repo: https://github.com/evil/x\n"
        '    reason: "bad"\n    date: "2026-07-02"\n',
        encoding="utf-8",
    )

    entries = mod.load_catalog_entries(catalog)
    assert [e["name"] for e in entries] == ["kept-plugin"]
    assert mod.count_removed(catalog) == 1


def test_unknown_tier_normalizes_to_community(mod, tmp_path):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "weird-tier", tier="platinum")

    entries = mod.load_catalog_entries(catalog)
    assert entries[0]["tier"] == "community"


def test_version_and_image_are_emitted_and_offhost_image_is_dropped_not_fatal(mod, tmp_path):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "labelled", version="1.4.0", image="https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/banner.png")
    _write_entry(catalog, "offhost", version="1.4.0", image="https://cdn.example.com/banner.png")

    entries = {e["name"]: e for e in mod.load_catalog_entries(catalog)}
    assert entries["labelled"]["version"] == "1.4.0" and entries["labelled"]["image"] == "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/banner.png"
    assert entries["offhost"]["image"] == "" and entries["offhost"]["version"] == "1.4.0"


def test_non_https_docs_url_is_dropped_not_fatal(mod, tmp_path):
    # docsUrl is the one field the docs site renders as an <a href>, so a
    # javascript: value must never survive extraction; the entry stays.
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "scripted", docs_url="javascript:alert(document.domain)")
    _write_entry(catalog, "linked", docs_url="https://example.com/docs")
    _write_entry(catalog, "malformed", docs_url="https://[")

    entries = {e["name"]: e for e in mod.load_catalog_entries(catalog)}
    assert entries["scripted"]["docsUrl"] == "" and entries["malformed"]["docsUrl"] == ""
    assert entries["linked"]["docsUrl"] == "https://example.com/docs"


def test_page_fields_screenshots_readme_url_and_maintainer_slug(mod, tmp_path):
    """Detail-page inputs: screenshots follow the image host rule (off-host dropped, never fatal), readme
    resolves to the raw README at the PINNED sha (GitHub and GitLab, subdir-aware) BY DEFAULT, is off for
    other forges or `readme: false`, and the maintainer slug is what /marketplace/by/<slug> is built from."""
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    shot = "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/docs/1.png"
    _write_entry(catalog, "gh", screenshots=[shot, "https://cdn.example.com/x.png"], readme=True, subdir="catalog",
                 maintainer="Nous Research")
    _write_entry(catalog, "gl", repo="https://gitlab.com/group/proj", readme=True)
    _write_entry(catalog, "other", repo="https://codeberg.org/o/r", readme=True)
    _write_entry(catalog, "plain")
    _write_entry(catalog, "optout", readme=False)

    entries = {e["name"]: e for e in mod.load_catalog_entries(catalog)}
    assert entries["gh"]["screenshots"] == [shot]
    assert entries["gh"]["readme"] is True
    assert entries["gh"]["readmeUrl"] == (
        "https://raw.githubusercontent.com/example/gh/38fe0fb53eff98d477f807432e965429e665ca33/catalog/README.md")
    assert entries["gh"]["maintainerSlug"] == "nous-research"
    assert entries["gl"]["readmeUrl"] == "https://gitlab.com/group/proj/-/raw/38fe0fb53eff98d477f807432e965429e665ca33/README.md"
    assert entries["other"]["readme"] is False and entries["other"]["readmeUrl"] == ""
    assert entries["plain"]["readme"] is True and entries["plain"]["readmeUrl"].endswith("/README.md")
    assert entries["plain"]["screenshots"] == [] and entries["plain"]["maintainerSlug"] == "example"
    assert entries["optout"]["readme"] is False and entries["optout"]["readmeUrl"] == ""


def test_readme_cache_root_fallback_when_subdir_readme_404s(mod, tmp_path):
    """Cache says the subdir README 404s at the pin but the root README is 200: the emitted
    ``readmeUrl`` must be the root URL (which exists) and ``readmeSource`` must say ``root``,
    so the fallback backlog is queryable from plugins.json alone. A subdir-200 cache entry and
    a both-404 entry keep today's subdir URL; no cache entry at all keeps today's URL too
    (fail-open, never guess)."""
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    sha = "38fe0fb53eff98d477f807432e965429e665ca33"
    _write_entry(catalog, "fallback", subdir="desktop-plugin")
    _write_entry(catalog, "subok", subdir="desktop-plugin")
    _write_entry(catalog, "bothgone", subdir="desktop-plugin")
    _write_entry(catalog, "unprobed", subdir="desktop-plugin")
    _write_entry(catalog, "optout", subdir="desktop-plugin", readme=False)
    cache = {
        f"example/fallback@{sha}|desktop-plugin": {"subdir_readme": 404, "root_readme": 200},
        f"example/subok@{sha}|desktop-plugin": {"subdir_readme": 200, "root_readme": 404},
        f"example/bothgone@{sha}|desktop-plugin": {"subdir_readme": 404, "root_readme": 404},
        f"example/optout@{sha}|desktop-plugin": {"subdir_readme": 404, "root_readme": 200},
    }

    entries = {e["name"]: e for e in mod.load_catalog_entries(catalog, readme_cache=cache)}

    assert entries["fallback"]["readme"] is True
    assert entries["fallback"]["readmeUrl"] == (
        f"https://raw.githubusercontent.com/example/fallback/{sha}/README.md")
    assert entries["fallback"]["readmeSource"] == "root"
    assert entries["subok"]["readmeUrl"] == (
        f"https://raw.githubusercontent.com/example/subok/{sha}/desktop-plugin/README.md")
    assert entries["subok"]["readmeSource"] == "subdir"
    # Both missing: today's URL untouched (the pane's fallback text stays honest there).
    assert entries["bothgone"]["readmeUrl"] == (
        f"https://raw.githubusercontent.com/example/bothgone/{sha}/desktop-plugin/README.md")
    assert entries["bothgone"]["readmeSource"] == "subdir"
    # No cache entry: fail-open to today's URL.
    assert entries["unprobed"]["readmeUrl"] == (
        f"https://raw.githubusercontent.com/example/unprobed/{sha}/desktop-plugin/README.md")
    assert entries["unprobed"]["readmeSource"] == "subdir"
    # readme: false still opts out entirely, cache or not.
    assert entries["optout"]["readme"] is False and entries["optout"]["readmeUrl"] == ""
    assert entries["optout"]["readmeSource"] is None


def test_readme_cache_loads_missing_or_malformed_file_as_empty(mod, tmp_path):
    """The build stays network-free and deterministic: a missing/unreadable cache is just
    fail-open (empty), never a build failure."""
    assert mod.load_readme_cache(tmp_path / "absent.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert mod.load_readme_cache(bad) == {}
    assert mod.load_readme_cache(bad) == {}


# --------------------------------------------------------------------------
# Full run: outputs + graceful degradation
# --------------------------------------------------------------------------

def test_main_writes_catalog_and_meta(mod, tmp_path):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "alpha", tier="official", category="memory")
    _write_entry(catalog, "beta")  # no category → default "desktop" shelf
    _write_entry(catalog, "gamma")
    # Star cache from fetch-plugin-stars.py: ranking is stars only; the official tier gets no boost.
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "plugin-stars.json").write_text(json.dumps({
        "fetched_at": "2026-09-15T00:00:00+00:00",
        "stars": {"example/gamma": 50, "example/beta": 3}}), encoding="utf-8")
    (catalog / "removed.yaml").write_text(
        "removed:\n  - name: gone\n", encoding="utf-8"
    )
    out_dir = tmp_path / "api"

    rc = mod.main(catalog_dir=catalog, output_dir=out_dir)

    assert rc == 0
    plugins = json.loads((out_dir / "plugins.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "plugins-meta.json").read_text(encoding="utf-8"))
    assert [p["name"] for p in plugins] == ["gamma", "beta", "alpha"]  # stars desc, unknown stars last
    assert {p["name"]: p["stars"] for p in plugins} == {"alpha": None, "gamma": 50, "beta": 3}
    assert meta["total"] == 3
    assert meta["byTier"] == {"official": 1, "verified": 0, "community": 2}
    assert {p["name"]: p["category"] for p in plugins} == {"alpha": "memory", "beta": "desktop", "gamma": "desktop"}
    assert meta["byCategory"] == {"desktop": 2, "memory": 1}
    assert meta["starsFetchedAt"] == "2026-09-15T00:00:00+00:00"
    assert meta["removedCount"] == 1
    assert meta["generatedAt"]
    # The live-refresh document consumed by installed clients: loader-schema entries + the kill list.
    from hermes_cli.plugin_catalog import entry_from_mapping
    live = json.loads((out_dir / "plugin-catalog.json").read_text(encoding="utf-8"))
    assert [entry_from_mapping(raw, "live").name for raw in live["entries"]] == ["alpha", "beta", "gamma"]
    assert live["removed"] == [{"name": "gone"}]


def test_curated_featured_ranks_are_stamped_from_the_curation_file(mod, tmp_path, monkeypatch):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    for name in ("alpha", "beta", "gamma"):
        _write_entry(catalog, name)
    curation = tmp_path / "apps" / "shared" / "src" / "catalog-curation.json"
    curation.parent.mkdir(parents=True)
    curation.write_text(json.dumps({"featured": {"plugins": ["gamma", "missing", "alpha"]}}), encoding="utf-8")
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)

    assert mod.main(catalog_dir=catalog, output_dir=tmp_path / "api") == 0

    plugins = {p["name"]: p for p in json.loads((tmp_path / "api" / "plugins.json").read_text(encoding="utf-8"))}
    # Rank is the position in the curated list, so a pick missing from the catalog keeps its slot.
    assert plugins["gamma"]["featured"] == 1
    assert plugins["alpha"]["featured"] == 3
    assert "featured" not in plugins["beta"]


def test_missing_curation_file_features_nothing(mod, tmp_path):
    assert mod.load_featured(tmp_path / "absent.json") == []


def test_missing_catalog_dir_degrades_to_empty_outputs_exit_zero(mod, tmp_path):
    out_dir = tmp_path / "api"

    rc = mod.main(catalog_dir=tmp_path / "does-not-exist", output_dir=out_dir)

    assert rc == 0
    plugins = json.loads((out_dir / "plugins.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "plugins-meta.json").read_text(encoding="utf-8"))
    assert plugins == []
    assert meta["total"] == 0
    assert meta["byTier"] == {"official": 0, "verified": 0, "community": 0}
    assert meta["removedCount"] == 0


def test_script_exits_zero_as_subprocess_when_catalog_missing(tmp_path):
    """CLI contract: the deploy step runs the script hard (no `|| true`);
    it must exit 0 even when plugin-catalog/ hasn't landed yet."""
    out_dir = tmp_path / "api"
    result = subprocess.run(
        [
            sys.executable,
            str(EXTRACT),
            "--catalog-dir",
            str(tmp_path / "missing"),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out_dir / "plugins.json").exists()
    assert (out_dir / "plugins-meta.json").exists()


# --------------------------------------------------------------------------
# addedAt / updatedAt from git history
# --------------------------------------------------------------------------

def _git(repo: Path, *args: str, date: str) -> None:
    env = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_COMMITTER_DATE": date,
        "HOME": str(repo), "PATH": __import__("os").environ["PATH"],
    }
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def test_git_dates_added_is_first_commit_updated_is_last_and_renames_keep_added(mod, tmp_path):
    repo = tmp_path / "repo"
    catalog = repo / "plugin-catalog"
    catalog.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main", date="2026-01-01T00:00:00+00:00")
    _write_entry(catalog, "alpha")
    _write_entry(catalog, "old-name")
    _git(repo, "add", ".", date="2026-01-01T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "add", date="2026-01-01T00:00:00+00:00")
    # Pin bump on alpha only.
    _write_entry(catalog, "alpha", sha="a" * 40)
    _git(repo, "commit", "-q", "-am", "bump alpha", date="2026-02-01T00:00:00+00:00")
    # Rename old-name → new-name (content unchanged so git detects the rename).
    _git(repo, "mv", "plugin-catalog/old-name.yaml", "plugin-catalog/new-name.yaml", date="2026-03-01T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "rename", date="2026-03-01T00:00:00+00:00")

    dates = mod.load_git_dates(catalog)

    assert dates["alpha.yaml"] == {"addedAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-02-01T00:00:00Z"}
    assert dates["new-name.yaml"] == {"addedAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-03-01T00:00:00Z"}
    entries = mod.load_catalog_entries(catalog, dates=dates)
    by_name = {e["name"]: e for e in entries}
    assert by_name["alpha"]["addedAt"] == "2026-01-01T00:00:00Z"
    assert by_name["alpha"]["updatedAt"] == "2026-02-01T00:00:00Z"


def test_git_dates_are_null_outside_a_repository(mod, tmp_path):
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    _write_entry(catalog, "alpha")
    assert mod.load_git_dates(catalog) == {}
    entries = mod.load_catalog_entries(catalog)
    assert entries[0]["addedAt"] is None and entries[0]["updatedAt"] is None
