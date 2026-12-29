"""One walk of a skills folder answers everything a caller asks about it: which skills there are, their
versions, and which folders are links or hold a hub lock."""
from __future__ import annotations

from pathlib import Path

from agent.skill_utils import SkillTree, iter_skill_index_files


def skill_tree(root: Path) -> SkillTree:
    """The SKILL.md and DESCRIPTION.md files under *root*."""
    tree = SkillTree()
    tree.files = [str(path) for path in iter_skill_index_files(root, "SKILL.md", "DESCRIPTION.md", tree=tree)]
    return tree
