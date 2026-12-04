"""Utility module names identify their subject instead of being generic."""

from pathlib import Path


def test_utility_modules_and_packages_avoid_generic_names():
    """Utility modules and packages must use subject names instead of forbidden generic names."""
    root = Path(__file__).resolve().parents[2] / "utils"
    forbidden = {"misc", "common", "helpers", "shared", "base", "core", "compat"}
    modules = sorted(root.rglob("*.py"))
    assert modules, f"No utility modules found under {root}"
    offenders = sorted(
        str(path.relative_to(root))
        for path in modules
        if forbidden.intersection(path.relative_to(root).with_suffix("").parts)
    )
    assert not offenders, f"Generic utility module or package names: {offenders}"
