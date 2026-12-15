"""Which connected apps an installed package refers to, and how certain that is.

A package refers to an app through the app's tool names (``connectors__<app>__<tool>``). A skill
that lists one under ``metadata.hermes.requires_tools`` / ``fallback_for_tools`` DECLARES that it
needs the app; any other mention (skill prose, plugin code, a manifest) only suggests it MAY use
the app. Desktop shows both on its uninstall and disconnect confirmations, with the second marked
uncertain. The read is bounded: it never imports or runs package code.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agent.skill_utils import extract_skill_conditions, parse_frontmatter

__all__ = ["ConnectorRef", "package_connector_refs"]

RefBasis = Literal["declared", "mentioned"]

_TOOL_REF = re.compile(r"connectors__((?:(?!__)[A-Za-z0-9_-])+)__[A-Za-z0-9]")
_TEXT_SUFFIXES = frozenset({".md", ".py", ".yaml", ".yml", ".json", ".toml", ".txt", ".js", ".ts"})
_SKIPPED_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"})
_MAX_FILES = 400
_MAX_FILE_BYTES = 256 * 1024


@dataclass(frozen=True)
class ConnectorRef:
    slug: str
    basis: RefBasis


def _text_files(root: Path):
    seen = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS)
        for name in sorted(files):
            path = Path(current) / name
            if path.suffix.lower() not in _TEXT_SUFFIXES or path.is_symlink():
                continue
            seen += 1
            if seen > _MAX_FILES:
                return
            yield path


def _read(path: Path) -> str:
    try:
        if path.stat().st_size > _MAX_FILE_BYTES:
            return ""
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""


def _declared_slugs(skill_text: str) -> set[str]:
    conditions = extract_skill_conditions(parse_frontmatter(skill_text)[0])
    groups = (conditions["requires_tools"], conditions["fallback_for_tools"])
    tools = [t for group in groups for t in (group if isinstance(group, list) else [group])]
    return {m.group(1) for t in tools if isinstance(t, str) and (m := _TOOL_REF.match(t))}


def package_connector_refs(root: Path | None) -> list[ConnectorRef]:
    """Apps the package at *root* refers to, one row per app, declared beating mentioned."""
    if root is None or not root.is_dir():
        return []
    declared: set[str] = set()
    mentioned: set[str] = set()
    for path in _text_files(root):
        text = _read(path)
        if "connectors__" not in text:
            continue
        mentioned.update(m.group(1) for m in _TOOL_REF.finditer(text))
        if path.name == "SKILL.md":
            declared |= _declared_slugs(text)
    return [ConnectorRef(slug, "declared" if slug in declared else "mentioned")
            for slug in sorted(declared | mentioned)]
