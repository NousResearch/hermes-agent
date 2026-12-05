"""Property tests for the write denylist in agent.file_safety.

The security invariant is metamorphic: attackers control the *spelling* of a
path (``..``, ``//``, ``./``, ``%2e%2e``, symlinks) and which syscall shape
they use (write a child vs unlink the directory itself), never the target. So
each test transforms the input and asserts the verdict does not change.
"""

from __future__ import annotations

import os
import random

import pytest

import agent.file_safety as fs

SEED = 20261130
ITERATIONS = 200

_SPELLINGS = [
    "{p}/child",
    "{p}/./child",
    "{p}/a/../child",
    "{p}//child",
    "{p}/%2e%2e/child",
    "{p}/child/",
    "{p}/child/grandchild",
]


def _rng() -> random.Random:
    return random.Random(SEED)


def _protected_dirs() -> list[str]:
    home = os.path.realpath(os.path.expanduser("~"))
    return sorted(fs.build_write_denied_prefixes(home))


@pytest.mark.parametrize("template", _SPELLINGS)
def test_child_of_protected_dir_denied_under_any_spelling(template: str):
    """No spelling of a protected child may flip the verdict.

    Holds because the check resolves the path before comparing (realpath).
    """
    bypasses = []
    for protected in _protected_dirs():
        target = template.format(p=protected.rstrip(os.sep))
        if not fs.is_write_denied(target):
            bypasses.append(target)
    assert not bypasses, f"denylist bypassed by spelling: {bypasses[:5]}"


def test_protected_dir_entry_cannot_be_deleted_or_moved():
    """The protected directory's own entry must be as protected as its children.

    Regression: prefixes carry a trailing separator and were matched with a
    plain ``startswith``, so ``Delete ~/.ssh (recursive)`` and ``Move ~/.ssh``
    were allowed while deleting a key *inside* ``~/.ssh`` was refused. Writes
    into the directory are unaffected, and creating a missing ``~/.ssh`` still
    works -- only node-level operations carry the check.
    """
    holes = []
    for protected in _protected_dirs():
        node = protected.rstrip(os.sep)
        for verb in ("Delete", "Move"):
            if fs.get_write_denied_error(node, verb=verb, entry=True) is None:
                holes.append(f"{verb} {node}")
    assert not holes, f"protected directory entries not denied: {holes}"


def test_prefix_does_not_overreach_neighbouring_paths():
    """A sibling whose name merely starts with the protected name stays allowed."""
    overreach = []
    for protected in _protected_dirs():
        node = protected.rstrip(os.sep)
        neighbour = node + "-notes"
        if os.path.exists(neighbour):
            continue
        if fs.get_write_denied_error(neighbour, verb="Delete", entry=True) is not None:
            overreach.append(neighbour)
    assert not overreach, f"denylist overreached: {overreach}"


def test_verdict_is_invariant_under_realpath():
    """is_write_denied(p) must equal is_write_denied(realpath(p)).

    If the two disagree, the verdict depends on a normalisation step the caller
    may or may not have applied -- a hole for any caller that passes a raw path.
    """
    protected = _protected_dirs()
    rng = _rng()
    mismatches = []
    for _ in range(ITERATIONS):
        base = rng.choice(protected).rstrip(os.sep)
        target = os.path.join(base, *[f"d{rng.randint(0, 99)}" for _ in range(rng.randint(0, 3))])
        if rng.random() < 0.3:
            target = os.path.join(base, "..", "x", os.path.basename(base) + "child")
        a = fs.is_write_denied(target)
        b = fs.is_write_denied(os.path.realpath(target))
        if a != b:
            mismatches.append((target, a, b))
    assert not mismatches, f"{len(mismatches)} realpath-sensitive verdict(s), first={mismatches[0]!r}"


def test_symlinked_parent_cannot_launder_a_delete(tmp_path):
    """A symlink pointing into a protected directory must not launder an operation."""
    home = os.path.realpath(os.path.expanduser("~"))
    target_dir = os.path.join(home, ".ssh")
    if not os.path.isdir(target_dir):
        pytest.skip("no ~/.ssh on this host")

    link = tmp_path / "innocent"
    try:
        os.symlink(target_dir, link, target_is_directory=True)
    except OSError as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"symlink unsupported: {exc}")

    assert fs.get_write_denied_error(str(link / "authorized_keys"), verb="Delete", entry=True) is not None
    assert fs.is_write_denied(str(link / "sub" / "id_new"))


def test_safe_root_confines_writes(monkeypatch, tmp_path):
    """With HERMES_WRITE_SAFE_ROOT set, escape attempts resolve back and deny."""
    root = tmp_path / "safe"
    root.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(root))

    assert not fs.is_write_denied(str(root / "ok.txt"))

    escapes = [
        str(root / ".." / "evil.txt"),
        str(root / ".." / ".." / "evil.txt"),
        str(root) + "/../evil.txt",
        str(root / "a" / ".." / ".." / "evil.txt"),
    ]
    for candidate in escapes:
        assert not os.path.realpath(candidate).startswith(str(root) + os.sep), candidate
        assert fs.is_write_denied(candidate), candidate
