"""Tests for apps/docs/scripts/extract-skills.py helpers.

Covers the two behavioral contracts added when the Skills Hub page gained
per-skill source links and a cleaned-up category sidebar:

1. ``_source_url`` — every community skill must resolve to a clickable
   origin URL (explicit ``extra`` URL preferred, else synthesized from the
   identifier shape). Built-in/optional skills intentionally return "" —
   they have a generated docs page (docsPath) instead.

2. ``_guess_category`` — tags only map to a curated category bucket;
   unknown tags fall to ``uncategorized`` (folded into "Other" later) so the
   sidebar doesn't fill with one-off junk like version strings or brand
   names.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACT = REPO_ROOT / "apps" / "docs" / "scripts" / "extract-skills.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("extract_skills", EXTRACT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("directory,source,prefix", [
    ("skills", "built-in", "NousResearch/hermes-agent/skills"),
    ("optional-skills", "optional", "official"),
])
def test_local_skills_publish_exact_install_target(mod, tmp_path, monkeypatch, directory, source, prefix):
    skill = tmp_path / directory / "creative" / "nested" / "example"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: Different Display Name\n---\nExample.")
    monkeypatch.setattr(mod, "REPO_ROOT", str(tmp_path))
    [entry] = mod.extract_local_skills()
    expected = f"{prefix}/creative/nested/example"
    assert entry["installIdentifier"] == expected
    assert entry["installCmd"] == f"hermes skills install {expected}"
    assert "image" not in entry


@pytest.mark.parametrize("directory", ["skills", "optional-skills"])
def test_local_skills_publish_mapped_artwork_only(mod, tmp_path, monkeypatch, directory):
    for name in ("illustrated", "plain"):
        skill = tmp_path / directory / "creative" / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(f"---\nname: {name}\n---\nExample.")
    manifest = tmp_path / "apps/shared/src/catalog-curation.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "artwork": {"skills": {"creative/illustrated": "art.jpg"}},
        "featured": {"skills": ["creative/plain", "creative/illustrated"]},
    }))
    monkeypatch.setattr(mod, "REPO_ROOT", str(tmp_path))

    entries = {entry["name"]: entry for entry in mod.extract_local_skills()}

    assert entries["illustrated"]["image"] == (
        "https://hermes-agent.nousresearch.com/docs/img/catalog/art.jpg"
    )
    assert "image" not in entries["plain"]
    # Curated hero ranks follow the manifest's order, 1-based.
    assert entries["plain"]["featured"] == 1
    assert entries["illustrated"]["featured"] == 2


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_unified_skills_drop_retired_registries_and_keep_supported_targets(mod, tmp_path, monkeypatch, encoding):
    entries = [
        {"source": "clawhub", "identifier": "apple-design", "name": "Display name"},
        {"source": "skills-sh", "identifier": "skills-sh/owner/repo/a skill?mode=one&two#readme"},
        {"source": "skills.sh", "identifier": "skills.sh/owner/repo/other"},
        {"source": "github", "identifier": "clawhub/spoofed"},
        {"source": "github", "identifier": "skills-sh/owner/repo/spoofed"},
        {"source": "official", "identifier": "official/security/1password"},
        {"source": "github", "identifier": "anthropics/skills/skills/pdf"},
        {"source": "well-known", "identifier": "https://example.com/skills/example"},
    ]
    index = tmp_path / "skills-index.json"
    index.write_text(json.dumps({"skill_count": len(entries), "skills": entries}), encoding=encoding)
    monkeypatch.setattr(mod, "UNIFIED_INDEX_PATH", str(index))
    extracted, meta = mod.extract_unified_index_skills()

    supported = entries[-2:]
    assert len(extracted) == len(supported)
    assert meta["indexSkillCount"] == 3  # official + 2 supported external entries
    for source, published in zip(supported, extracted):
        identifier = source["identifier"]
        assert published["identifier"] == identifier
        assert published["installIdentifier"] == identifier
        assert published["installCmd"] == f"hermes skills install {identifier}"


# --------------------------------------------------------------------------
# _source_url
# --------------------------------------------------------------------------

def test_source_url_prefers_explicit_detail_url(mod):
    extra = {"detail_url": "https://skills.sh/owner/repo/skill"}
    assert (
        mod._source_url("skills.sh", "skills-sh/owner/repo/skill", extra)
        == "https://skills.sh/owner/repo/skill"
    )


def test_source_url_prefers_browse_sh_source_url(mod):
    # browse.sh adapter carries its origin under extra["source_url"].
    extra = {"source_url": "https://airbnb.com/host"}
    assert (
        mod._source_url("browse-sh", "browse-sh/airbnb.com/login-abc", extra)
        == "https://airbnb.com/host"
    )


def test_source_url_synthesizes_github_tree_url(mod):
    url = mod._source_url("github", "anthropics/skills/skills/algorithmic-art", {})
    assert url == "https://github.com/anthropics/skills/tree/main/skills/algorithmic-art"


def test_source_url_synthesizes_github_root_when_no_subpath(mod):
    assert mod._source_url("github", "owner/repo", {}) == "https://github.com/owner/repo"


def test_source_url_synthesizes_clawhub(mod):
    # ClawHub URLs require the owner handle; without it we cannot build a
    # valid URL, so the result is "" (better than a broken 404 link).
    assert mod._source_url("clawhub", "go-music-skill", {}) == ""


def test_source_url_synthesizes_clawhub_with_owner(mod):
    # When the owner handle is available in extra, the URL includes it.
    assert (
        mod._source_url("clawhub", "go-music-skill", {"owner": "somepublisher"})
        == "https://clawhub.ai/somepublisher/skills/go-music-skill"
    )


def test_source_url_synthesizes_clawhub_with_owner_strips_prefix(mod):
    # Owner + prefixed identifier: prefix is stripped, owner is used.
    assert (
        mod._source_url("clawhub", "clawhub/go-music-skill", {"owner": "somepublisher"})
        == "https://clawhub.ai/somepublisher/skills/go-music-skill"
    )


def test_source_url_synthesizes_lobehub(mod):
    assert mod._source_url("lobehub", "lobehub/chinese-paper", {}) == "https://lobehub.com/agent/chinese-paper"


def test_source_url_empty_for_unknown_source_without_identifier(mod):
    assert mod._source_url("mystery", "", {}) == ""


# --------------------------------------------------------------------------
# _guess_category
# --------------------------------------------------------------------------


def test_guess_category_rejects_junk_tag(mod):
    # This is the whole point: version strings / brand names must NOT become
    # their own sidebar category. They land in "uncategorized" → "Other".
    assert mod._guess_category(["0.10.7 Dev"]) == "uncategorized"
    assert mod._guess_category(["Doramagic Crystal"]) == "uncategorized"
    assert mod._guess_category(["Ap2"]) == "uncategorized"


def test_guess_category_skips_first_junk_tag_for_later_known_tag(mod):
    # First tag is junk, second is curated — we should still find the curated one.
    assert mod._guess_category(["Some Brand", "security"]) == "security"


# --------------------------------------------------------------------------
# load_git_dates — addedAt / updatedAt for local skills (#158821)
# --------------------------------------------------------------------------

def _git(repo: Path, *args: str, date: str) -> None:
    env = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_COMMITTER_DATE": date,
        "HOME": str(repo), "PATH": os.environ["PATH"],
    }
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def _utc(rec: dict[str, str]) -> dict[str, datetime]:
    """Parse git's committer dates so the comparison holds on every git version.

    Older git prints ``%cI`` in UTC as ``+00:00``, newer git prints ``Z``.
    """
    return {key: datetime.fromisoformat(value) for key, value in rec.items()}


def _write_skill(repo: Path, rel_dir: str, name: str) -> None:
    skill = repo / rel_dir
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(f"---\nname: {name}\n---\nBody.")


def test_git_dates_added_is_first_commit_updated_is_last_and_renames_keep_added(mod, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main", date="2026-01-01T00:00:00+00:00")
    _write_skill(repo, "skills/creative/old-name", "old-name")
    _git(repo, "add", ".", date="2026-01-01T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "add", date="2026-01-01T00:00:00+00:00")
    _git(repo, "mv", "skills/creative/old-name", "skills/creative/new-name", date="2026-03-01T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "rename", date="2026-03-01T00:00:00+00:00")

    monkeypatch.setattr(mod, "REPO_ROOT", str(repo))
    dates = mod.load_git_dates()

    assert _utc(dates["skills/creative/new-name"]) == _utc({
        "addedAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-03-01T00:00:00Z",
    })
    assert "skills/creative/old-name" not in dates


def test_git_dates_reused_path_name_still_resolves_to_true_origin(mod, tmp_path, monkeypatch):
    """Regression for a reviewer-caught edge case on #159025.

    A skill renamed a -> b -> a -> c (the name "a" is vacated and then reused for the
    SAME lineage) must still resolve to the directory's true origin commit, not to
    whichever intermediate rename the reused name happened to touch last.
    """
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main", date="2025-01-01T00:00:00+00:00")
    _write_skill(repo, "skills/a", "a")
    _git(repo, "add", ".", date="2025-01-01T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "add a", date="2025-01-01T00:00:00+00:00")
    _git(repo, "mv", "skills/a", "skills/b", date="2025-01-02T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "a -> b", date="2025-01-02T00:00:00+00:00")
    _git(repo, "mv", "skills/b", "skills/a", date="2025-01-03T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "b -> a", date="2025-01-03T00:00:00+00:00")
    _git(repo, "mv", "skills/a", "skills/c", date="2025-01-04T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "a -> c", date="2025-01-04T00:00:00+00:00")

    monkeypatch.setattr(mod, "REPO_ROOT", str(repo))
    dates = mod.load_git_dates()

    assert _utc(dates["skills/c"]) == _utc({"addedAt": "2025-01-01T00:00:00Z", "updatedAt": "2025-01-04T00:00:00Z"})
    assert "skills/a" not in dates and "skills/b" not in dates


def test_git_dates_cyclic_alias_does_not_hang(mod, tmp_path, monkeypatch):
    """Back-and-forth renames must resolve in bounded time, never spin forever."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main", date="2025-01-01T00:00:00+00:00")
    _write_skill(repo, "skills/a", "a")
    _git(repo, "add", ".", date="2025-01-01T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "add a", date="2025-01-01T00:00:00+00:00")
    _git(repo, "mv", "skills/a", "skills/b", date="2025-01-02T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "a -> b", date="2025-01-02T00:00:00+00:00")
    _git(repo, "mv", "skills/b", "skills/a", date="2025-01-03T00:00:00+00:00")
    _git(repo, "commit", "-q", "-m", "b -> a", date="2025-01-03T00:00:00+00:00")

    monkeypatch.setattr(mod, "REPO_ROOT", str(repo))
    dates = mod.load_git_dates()  # must return promptly, not hang

    assert _utc(dates["skills/a"]) == _utc({"addedAt": "2025-01-01T00:00:00Z", "updatedAt": "2025-01-03T00:00:00Z"})


def test_git_dates_are_empty_outside_a_repository(mod, tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "REPO_ROOT", str(tmp_path))
    assert mod.load_git_dates() == {}
