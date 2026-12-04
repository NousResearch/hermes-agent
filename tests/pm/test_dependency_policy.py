"""Git dependency URLs pin immutable commits (scripts/ci/scan_supply_chain.py skips git+ URLs)."""

import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[2]


def _requirements():
    for relative in ("pyproject.toml", "pm/pyproject.toml"):
        data = tomllib.loads((ROOT / relative).read_text(encoding="utf-8"))
        project = data["project"]
        groups = {"project.dependencies": project["dependencies"]}
        groups["build-system.requires"] = data.get("build-system", {}).get("requires", [])
        groups.update({f"extra.{name}": specs for name, specs in
                       project.get("optional-dependencies", {}).items()})
        groups.update({f"group.{name}": specs for name, specs in
                       data.get("dependency-groups", {}).items()})
        groups["uv.override-dependencies"] = data.get("tool", {}).get("uv", {}).get(
            "override-dependencies", [])
        for group, specs in groups.items():
            for spec in specs:
                if isinstance(spec, str):  # include-group tables refer to groups scanned above.
                    yield relative, group, canonicalize_name(project["name"]), Requirement(spec)


def test_git_dependencies_pin_full_commit_sha():
    """Git dependency URLs pin a full forty-character hexadecimal commit SHA."""
    violations = []
    for path, group, _, requirement in _requirements():
        if requirement.url and requirement.url.startswith("git+"):
            revision = urlsplit(requirement.url).path.rpartition("@")[2]
            if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                violations.append(f"{path} [{group}]: {requirement}")
    assert not violations, "Mutable git dependency references:\n" + "\n".join(violations)
