"""Upgrading installed skills from pre-#172151 digests to the framed baseline.

The unframed content digest cannot tell an unchanged tree from a colliding edit (#172151).
A lock entry at the same upstream revision must therefore be re-verified against the fetched
bundle instead of short-circuiting on the matching revision; the migrated lock records the
UPSTREAM framed hash (the baseline), never the on-disk hash.
"""

import json

import tools.skills_hub as hub
from tools.skills_guard import content_hash, legacy_content_hash
from tools.skills_hub import HubLockFile
from tools.skills_hub_install import bundle_content_hash, check_for_skill_updates
from tools.skills_hub_models import SkillBundle

_REVISION = "a" * 40
_FILES = {
    "SKILL.md": "---\nname: demo-skill\n---\n",
    "docs/a.md": "notes\n",
    "docs/z.md": "more\n",
}


class _FixedSource:
    """One-revision GitHub source stub; counts fetch() calls."""

    def __init__(self, revision: str, bundle: SkillBundle, calls: list):
        self._revision = revision
        self._bundle = bundle
        self._calls = calls

    def source_id(self) -> str:
        return "github"

    def current_revision(self, identifier: str) -> str:
        return self._revision

    def fetch(self, identifier: str) -> SkillBundle:
        self._calls.append(identifier)
        return self._bundle


def _write_tree(root, files: dict) -> None:
    root.mkdir(parents=True)
    for rel_path, content in files.items():
        target = root.joinpath(*rel_path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def _seed_lock(tmp_path, skill_hash: str) -> HubLockFile:
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps({"version": 1, "installed": {"demo-skill": {
        "source": "github",
        "identifier": "owner/repo/demo-skill",
        "content_hash": skill_hash,
        "install_path": "demo-skill",
        "metadata": {"source_revision": _REVISION},
    }}}))
    return HubLockFile(lock_path)


def _bundle() -> SkillBundle:
    return SkillBundle(
        name="demo-skill", files=dict(_FILES), source="github",
        identifier="owner/repo/demo-skill", trust_level="community",
    )


def _prepare(monkeypatch, tmp_path):
    skill_dir = tmp_path / "skills" / "demo-skill"
    _write_tree(skill_dir, _FILES)
    monkeypatch.setattr(hub, "SKILLS_DIR", tmp_path / "skills")
    return skill_dir


def test_same_revision_legacy_lock_is_rewritten_to_the_upstream_framed_hash(monkeypatch, tmp_path):
    """The matching-revision short-circuit must not leave a pre-fix lock on its ambiguous
    unframed digest: the fetched bundle supplies the framed baseline to record."""
    skill_dir = _prepare(monkeypatch, tmp_path)
    recorded = legacy_content_hash(skill_dir)
    assert recorded != content_hash(skill_dir)
    lock = _seed_lock(tmp_path, recorded)
    calls: list = []
    source = _FixedSource(_REVISION, _bundle(), calls)

    results = check_for_skill_updates(lock=lock, sources=[source])

    assert [r["status"] for r in results] == ["up_to_date"]
    assert len(calls) == 1, "a legacy lock must not skip the bundle fetch on a matching revision"
    assert lock.get_installed("demo-skill")["content_hash"] == content_hash(skill_dir)
    assert results[0]["current_hash"] == results[0]["latest_hash"] == content_hash(skill_dir)


def test_same_revision_colliding_tree_records_the_upstream_baseline_not_the_disk(monkeypatch, tmp_path):
    """Old-lock collision (#172151): moving ``docs/`` from the last path into the previous
    file's bytes keeps the legacy digest. Re-verification must record the UPSTREAM framed
    hash, never the on-disk hash, so the edit stays detectable as a local edit."""
    skill_dir = _prepare(monkeypatch, tmp_path)
    recorded = legacy_content_hash(skill_dir)
    a, z = skill_dir / "docs" / "a.md", skill_dir / "docs" / "z.md"
    a.write_bytes(a.read_bytes() + b"docs/")
    z.rename(skill_dir / "z.md")
    assert legacy_content_hash(skill_dir) == recorded, "the collision shape must keep the legacy digest"
    lock = _seed_lock(tmp_path, recorded)
    calls: list = []
    bundle = _bundle()
    source = _FixedSource(_REVISION, bundle, calls)

    results = check_for_skill_updates(lock=lock, sources=[source])

    upstream_hash = bundle_content_hash(bundle)
    assert len(calls) == 1
    assert [r["status"] for r in results] == ["up_to_date"]
    assert lock.get_installed("demo-skill")["content_hash"] == upstream_hash
    assert content_hash(skill_dir) != upstream_hash, "the colliding edit must remain a local edit"


def test_same_revision_framed_lock_still_skips_the_bundle_fetch(monkeypatch, tmp_path):
    """A framed lock that matches the on-disk tree keeps the #101454 no-download path."""
    skill_dir = _prepare(monkeypatch, tmp_path)
    lock = _seed_lock(tmp_path, content_hash(skill_dir))
    calls: list = []
    source = _FixedSource(_REVISION, _bundle(), calls)

    results = check_for_skill_updates(lock=lock, sources=[source])

    assert [r["status"] for r in results] == ["up_to_date"]
    assert calls == []
    assert lock.get_installed("demo-skill")["content_hash"] == content_hash(skill_dir)
