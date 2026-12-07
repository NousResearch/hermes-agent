"""Validate the small, executable Golden Path registry.

This is a repository guard, not a second test runner. The existing CI test and
required-check gates remain the activation boundary; this guard makes sure the
registry cannot silently lose its owners, invariants, or negative fixtures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPO_ROOT / "tests" / "fixtures" / "golden_paths.json"
REQUIRED_PATHS = {
    "saint_conversation",
    "task_lifecycle",
    "cron_execution",
    "production_activation",
}
ALLOWED_STATUSES = {"pilot-verified", "scoped"}


class RegistryError(ValueError):
    """Raised when the registry would make the activation gate ambiguous."""


def _relative_file(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise RegistryError(f"{label} must be a non-empty relative path")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RegistryError(f"{label} must stay inside the repository: {value!r}")
    resolved = root / candidate
    if not resolved.is_file():
        raise RegistryError(f"{label} does not exist: {value}")
    return resolved


def _test_reference(root: Path, value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise RegistryError(f"{label} must be a test reference")
    _relative_file(root, value.split("::", 1)[0], label)


def _validate_path(root: Path, item: Any, index: int) -> str:
    label = f"paths[{index}]"
    if not isinstance(item, dict):
        raise RegistryError(f"{label} must be an object")

    path_id = item.get("id")
    if not isinstance(path_id, str) or not path_id.strip():
        raise RegistryError(f"{label}.id must be a non-empty string")
    if item.get("status") not in ALLOWED_STATUSES:
        raise RegistryError(f"{label}.status must be one of {sorted(ALLOWED_STATUSES)}")
    if item.get("activation_gate") != "existing-ci-required-checks":
        raise RegistryError(f"{label}.activation_gate must use the existing CI gate")

    owner = item.get("owner")
    _relative_file(root, owner, f"{label}.owner")
    for field in ("owner_files", "entry_points", "tests"):
        values = item.get(field)
        if not isinstance(values, list) or not values:
            raise RegistryError(f"{label}.{field} must be a non-empty list")
        for value_index, value in enumerate(values):
            reference = f"{label}.{field}[{value_index}]"
            if field == "tests":
                _test_reference(root, value, reference)
            else:
                _relative_file(root, value, reference)
    if owner not in item["owner_files"]:
        raise RegistryError(f"{label}.owner must be listed in owner_files")
    gaps = item.get("gaps")
    if not isinstance(gaps, list) or not gaps or any(
        not isinstance(gap, str) or not gap.strip() for gap in gaps
    ):
        raise RegistryError(f"{label}.gaps must document remaining bounded gaps")

    states = item.get("states")
    if not isinstance(states, list) or not states or any(
        not isinstance(state, str) or not state.strip() for state in states
    ):
        raise RegistryError(f"{label}.states must contain non-empty strings")
    if len(states) != len(set(states)):
        raise RegistryError(f"{label}.states must be unique")
    state_set = set(states)

    transitions = item.get("transitions")
    if not isinstance(transitions, list) or not transitions:
        raise RegistryError(f"{label}.transitions must be a non-empty list")
    for transition_index, transition in enumerate(transitions):
        transition_label = f"{label}.transitions[{transition_index}]"
        if not isinstance(transition, dict):
            raise RegistryError(f"{transition_label} must be an object")
        if set(transition) != {"from", "to"}:
            raise RegistryError(f"{transition_label} must contain only from/to")
        if transition["from"] not in state_set or transition["to"] not in state_set:
            raise RegistryError(f"{transition_label} references an unknown state")

    invariants = item.get("invariants")
    if not isinstance(invariants, list) or not invariants:
        raise RegistryError(f"{label}.invariants must be a non-empty list")
    invariant_ids: list[str] = []
    for invariant_index, invariant in enumerate(invariants):
        invariant_label = f"{label}.invariants[{invariant_index}]"
        if not isinstance(invariant, dict):
            raise RegistryError(f"{invariant_label} must be an object")
        invariant_id = invariant.get("id")
        if not isinstance(invariant_id, str) or not invariant_id.strip():
            raise RegistryError(f"{invariant_label}.id must be a non-empty string")
        if not isinstance(invariant.get("statement"), str) or not invariant["statement"].strip():
            raise RegistryError(f"{invariant_label}.statement must be non-empty")
        invariant_tests = invariant.get("tests")
        if not isinstance(invariant_tests, list) or not invariant_tests:
            raise RegistryError(f"{invariant_label}.tests must be a non-empty list")
        for test_index, test in enumerate(invariant_tests):
            _test_reference(root, test, f"{invariant_label}.tests[{test_index}]")
        invariant_ids.append(invariant_id)
    if len(invariant_ids) != len(set(invariant_ids)):
        raise RegistryError(f"{label}.invariants ids must be unique")

    negative_fixture = item.get("negative_fixture")
    if path_id == "saint_conversation" or negative_fixture is not None:
        _relative_file(root, negative_fixture, f"{label}.negative_fixture")
    negative_fixtures = item.get("negative_fixtures")
    if not isinstance(negative_fixtures, list) or not negative_fixtures:
        raise RegistryError(f"{label}.negative_fixtures must be a non-empty list")
    for fixture_index, fixture in enumerate(negative_fixtures):
        _relative_file(root, fixture, f"{label}.negative_fixtures[{fixture_index}]")

    return path_id


def validate_registry(registry: Any, root: Path = REPO_ROOT) -> list[str]:
    if not isinstance(registry, dict):
        raise RegistryError("registry must be an object")
    if registry.get("schema_version") != 1:
        raise RegistryError("schema_version must be 1")
    if registry.get("activation_gate") != "existing-ci-required-checks":
        raise RegistryError("registry must use the existing CI required-check gate")
    paths = registry.get("paths")
    if not isinstance(paths, list) or not paths:
        raise RegistryError("paths must be a non-empty list")
    path_ids: list[str] = []
    owners: list[str] = []
    for index, item in enumerate(paths):
        path_id = _validate_path(root, item, index)
        path_ids.append(path_id)
        owners.append(item["owner"])
    if len(path_ids) != len(set(path_ids)):
        raise RegistryError("path ids must be unique")
    missing = REQUIRED_PATHS - set(path_ids)
    if missing:
        raise RegistryError(f"missing required paths: {sorted(missing)}")
    if len(owners) != len(set(owners)):
        raise RegistryError("each golden path must have a distinct accountable owner")
    return path_ids


def load_registry(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"cannot read registry {path}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    try:
        path_ids = validate_registry(load_registry(args.registry), args.repo_root)
    except RegistryError as exc:
        print(f"golden-paths: FAILED - {exc}")
        return 1
    print(f"golden-paths: ok - {', '.join(path_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
