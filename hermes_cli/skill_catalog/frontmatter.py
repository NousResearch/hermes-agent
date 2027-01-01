"""The YAML header of a SKILL.md."""

import re

import hermes_yaml as yaml
from agent.skill_utils import load_frontmatter_yaml


def read_frontmatter(skill_md: str) -> dict:
    """YAML frontmatter of a SKILL.md body ({} when absent/invalid)."""
    match = re.search(r'\n---\s*\n', skill_md[3:]) if skill_md.startswith("---") else None
    try:
        return (load_frontmatter_yaml(skill_md[3:match.start() + 3]) or {}) if match else {}
    except yaml.YAMLError:
        return {}
