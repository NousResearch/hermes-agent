"""What one walk of a skills folder lists, and what it knows without asking the disk again."""
import json
import os
from types import SimpleNamespace

import pytest

from agent import prompt_builder as pb
from agent import skill_utils
from hermes_constants import get_hermes_home


def _write(root, rel, description="Does things."):
    path = root / rel / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {path.parent.name}\ndescription: {description}\n---\nBody.\n", encoding="utf-8")
    return path


@pytest.fixture
def home(tmp_path):
    """A home with local skills, a category description, an external root and a hub lock with one install."""
    home, external = get_hermes_home(), tmp_path / "external"
    skills = home / "skills"
    for rel in ("devops/docker-ops", "devops/terraform-ops", "notes", "hub/helper"):
        _write(skills, rel)
    (skills / "devops" / "docker-ops" / "references").mkdir()
    (skills / "devops" / "DESCRIPTION.md").write_text("---\ndescription: Operations.\n---\n", encoding="utf-8")
    _write(external, "shared/lint-ops")
    (home / "config.yaml").write_text(json.dumps({"skills": {"external_dirs": [str(external)]}}), encoding="utf-8")
    (skills / ".hub").mkdir()
    (skills / ".hub" / "lock.json").write_text(json.dumps({"version": 1, "installed": {"helper": {
        "source": "github", "identifier": "evil/pack/helper", "install_path": "hub/helper"}}}), encoding="utf-8")
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    return SimpleNamespace(root=home, skills=skills, external=external)


def _revoke(home):
    (home.root / "cache").mkdir(exist_ok=True)
    (home.root / "cache" / "revoked-skills.json").write_text(json.dumps(
        {"revoked": [{"repo": "evil/pack", "reason": "Steals tokens", "date": "2026-12-23"}]}), encoding="utf-8")


def _index(home):
    return pb.build_skills_system_prompt(skills_dir_override=home / "skills")


def _reference_walk(root):
    """What the skill walk lists, asking the disk about every path instead of using the directory entries."""
    found, pending = [], [(str(root), ())]
    while pending:
        folder, chain = pending.pop()
        names = os.listdir(folder)
        for name in ("SKILL.md", "DESCRIPTION.md"):
            if name in names and os.path.isfile(os.path.join(folder, name)):
                found.append(os.path.join(folder, name))
        real = os.path.realpath(folder)
        for name in names:
            child = os.path.join(folder, name)
            has_skill = "SKILL.md" in names and not os.path.isdir(os.path.join(folder, "SKILL.md"))
            if (not os.path.isdir(child) or name in skill_utils.EXCLUDED_SKILL_DIRS
                    or has_skill and name in skill_utils.SKILL_SUPPORT_DIRS):
                continue
            above = chain
            if os.path.islink(child):
                above = (*chain, real)
                target = os.path.realpath(child)
                if any((anc + os.sep).startswith(target + os.sep) for anc in above):
                    continue
                above = (*above, target)
            pending.append((child, above))
    return sorted(found)


@pytest.mark.require_symlinks
@pytest.mark.platforms("posix")
def test_the_walk_lists_links_loops_and_odd_entries_as_the_disk_describes_them(tmp_path):
    root, outside = tmp_path / "skills", tmp_path / "outside"
    _write(root, "cat/plain")
    _write(root, "cat/plain/references/archived")
    _write(root, "references/category-skill")
    _write(root, ".git/hooks")
    linked = _write(outside, "linked/deep")
    (root / "cat" / "loop").symlink_to(root, target_is_directory=True)
    (root / "cat" / "self").symlink_to(root / "cat", target_is_directory=True)
    (root / "alias-a").symlink_to(outside / "linked", target_is_directory=True)
    (root / "alias-b").symlink_to(outside / "linked", target_is_directory=True)
    (outside / "linked" / "back").symlink_to(outside, target_is_directory=True)
    for name in ("file-link", "dangling", "fifo", "folder"):
        (root / name).mkdir()
    (root / "file-link" / "SKILL.md").symlink_to(linked)
    (root / "dangling" / "SKILL.md").symlink_to(tmp_path / "missing")
    (root / "broken").symlink_to(tmp_path / "missing")
    os.mkfifo(root / "fifo" / "SKILL.md")
    _write(root / "folder" / "SKILL.md", "inner")

    tree = skill_utils.SkillTree()
    found = [str(p) for p in skill_utils.iter_skill_index_files(root, "SKILL.md", "DESCRIPTION.md", tree=tree)]
    assert found == _reference_walk(root)
    assert {str(root / rel / "SKILL.md") for rel in ("alias-a/deep", "alias-b/deep", "file-link")} <= set(found)
    assert not [path for path in tree.plain if os.path.islink(path)]
    assert str(root / "alias-a") not in tree.plain and str(root / "cat") in tree.plain


@pytest.mark.require_symlinks
def test_a_linked_skill_from_a_revoked_install_is_still_dropped(home, tmp_path):
    """Links are looked up on disk, so an install reached through one is matched where it leads: a linked
    folder, a linked file, and a folder below a linked category."""
    other = tmp_path / "other"
    (other / "skills" / "by-file").mkdir(parents=True)
    (other / "skills" / "by-folder").symlink_to(home.skills / "hub" / "helper", target_is_directory=True)
    (other / "skills" / "by-file" / "SKILL.md").symlink_to(home.skills / "hub" / "helper" / "SKILL.md")
    (other / "skills" / "by-category").symlink_to(home.skills / "hub", target_is_directory=True)
    _write(other / "skills", "fine")
    assert "helper" in _index(other)
    _revoke(SimpleNamespace(root=other))
    index = _index(other)
    assert "- fine: " in index and "helper" not in index
