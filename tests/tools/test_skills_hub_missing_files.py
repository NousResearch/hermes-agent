"""A hub skill that lost installed files is never reported up to date. Regression for #171735."""

from unittest.mock import MagicMock

import pytest

import tools.skills_hub as hub
from tools.skills_hub_install import bundle_content_hash, check_for_skill_updates
from tools.skills_hub_models import SkillBundle


@pytest.mark.parametrize("upstream, expected_status", [
    ("same_revision", "incomplete"), ("same_content", "incomplete"), ("moved", "update_available")])
def test_install_with_missing_files_is_never_up_to_date(tmp_path, monkeypatch, upstream, expected_status):
    """Both ``up_to_date`` paths compared the lock with upstream and never looked at the disk. Files the
    lock spells with backslashes, and catalog markers that never land, are not missing."""
    skill_dir = tmp_path / "skills" / "demo-skill"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("x")
    (skill_dir / "references" / "notes.md").write_text("x")
    monkeypatch.setattr(hub, "SKILLS_DIR", tmp_path / "skills")
    bundle = SkillBundle(
        name="demo-skill", source="github", identifier="owner/repo/demo-skill", trust_level="community",
        files={"SKILL.md": "x", "scripts/run.sh": "x", "references/notes.md": "x"})
    source = MagicMock()
    source.source_id.return_value = "github"
    source.current_revision.return_value = "a" * 40
    source.fetch.return_value = bundle
    lock = MagicMock()
    lock.list_installed.return_value = [{
        "name": "demo-skill", "source": "github", "identifier": "owner/repo/demo-skill",
        "content_hash": bundle_content_hash(bundle) if upstream == "same_content" else "installed-hash",
        "install_path": "demo-skill",
        "files": ["SKILL.md", "scripts/run.sh", "references\\notes.md", ".hermes-catalog.json"],
        "metadata": {"source_revision": "a" * 40} if upstream == "same_revision" else {},
    }]

    [row] = check_for_skill_updates(lock=lock, sources=[source])

    assert (row["status"], row.get("missing_files")) == (expected_status, ["scripts/run.sh"])
