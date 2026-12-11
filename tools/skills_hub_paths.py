"""Skills Hub bundle path validation: every bundle-controlled path (skill name, install parent, bundle
file, lock-file install path) is normalized and checked here before it touches disk.

Library module (not an agent tool). Kept apart from :mod:`tools.skills_hub_models` so the lock file
(:mod:`tools.skills_hub`) validates its entries without loading the source adapters' HTTP stack.
"""

from pathlib import PurePosixPath

from agent.skill_utils import EXCLUDED_SKILL_DIRS


def _normalize_bundle_path(path_value: str, *, field_name: str, allow_nested: bool) -> str:
    """Normalize and validate bundle-controlled paths before touching disk."""
    if not isinstance(path_value, str):
        raise ValueError(f"Unsafe {field_name}: expected a string")
    raw = path_value.strip()
    if not raw:
        raise ValueError(f"Unsafe {field_name}: empty path")
    normalized = raw.replace("\\", "/")
    path = PurePosixPath(normalized)
    parts = [part for part in path.parts if part not in {"", "."}]
    # A colon in any component is rejected: on Windows it marks a drive (``C:foo``) or an NTFS Alternate Data
    # Stream (``file.py:payload`` writes scanner-invisible bytes); ``/`` is the only legal separator once normalized.
    if (normalized.startswith("/") or path.is_absolute() or not parts or any(part == ".." for part in parts)
            or any(":" in part for part in parts) or (not allow_nested and len(parts) != 1)):
        raise ValueError(f"Unsafe {field_name}: {path_value}")
    return "/".join(parts)


def _validate_skill_name(name: str) -> str:
    normalized = _normalize_bundle_path(name, field_name="skill name", allow_nested=False)
    # Keep discovery exclusions reserved even on filesystems that fold case or trim trailing dots.
    if normalized.rstrip(" .").casefold() in EXCLUDED_SKILL_DIRS:
        raise ValueError(f"Reserved skill name: {name}")
    return normalized


def _validate_install_parent_path(category: str) -> str:
    return _normalize_bundle_path(category, field_name="install parent path", allow_nested=True)


def _validate_bundle_rel_path(rel_path: str) -> str:
    return _normalize_bundle_path(rel_path, field_name="bundle file path", allow_nested=True)


def _normalize_lock_install_path(install_path: str, skill_name: str) -> str:
    """Validate a lock-file ``install_path`` (the ``uninstall_skill`` rmtree target).

    Must be relative, traversal-free, and end with ``<skill_name>`` — nested official skills legitimately
    live at ``mlops/training/<skill_name>``; an empty/``"."``/absolute/mismatched entry could point rmtree
    at the whole ``skills/`` tree or outside it.
    """
    safe_skill_name = _validate_skill_name(skill_name)
    normalized = _normalize_bundle_path(install_path, field_name="install path", allow_nested=True)
    parts = normalized.split("/")
    # Windows drops trailing dots and spaces, so a part such as ".. " names the parent there.
    if "\0" in normalized or not all(part.rstrip(". ") for part in parts) or parts[-1] != safe_skill_name:
        raise ValueError(f"Unsafe install path: {install_path}")
    return normalized
