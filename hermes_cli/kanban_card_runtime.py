"""K-O2 (plan Phase 1, Task 4) — importability smoke before spawn.

The dispatcher never spawns a worker on a tree that does not compile: a broken
checkout must cost no worker and no retry. :func:`runtime_refusal` is pure
(read-only) and returns a structured refusal when the Python a card will work
on does not compile; the dispatcher turns it into a deduplicated
``runtime_not_importable`` event (file + first error) and skips the claim.

Two call sites, both before a worker can start:

- the pre-claim gate, on the workspace the card declares (for a ``dir`` /
  ``worktree`` code card that is the tree K-A3 cuts into, or the worktree
  itself when the card is already isolated);
- the post-claim re-check, on the isolated worktree immediately before the
  spawn, which also catches a tree that changed between the gate and the claim
  (a snapshot overlay). There the claim exists, so the refusal releases it
  through the host-level spawn-refusal path with ``infrastructure=True``:
  no failure counter, no ``gave_up``, the run is closed and the card returns
  to its lane on the next tick.

Scope: the card's ``Authorized files:`` / ``Snapshot files:`` declarations when
they resolve to Python, else the core modules of the checkout. A card whose
declared scope resolves to no Python is not refused here — a declaration
mismatch is the contract gate's job, not a syntax error's.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from hermes_cli.kanban_card_preflight import parse_contract
from hermes_cli.kanban_card_preflight import split_declared_paths

RUNTIME_NOT_IMPORTABLE = "runtime_not_importable"

# The modules every dispatcher tick imports; the fallback scope for a card
# that declares no file list.
CORE_MODULES = (
    "hermes_cli/kanban_db.py",
    "hermes_cli/kanban.py",
    "hermes_cli/kanban_db_dispatch.py",
)

# A card's declared scope is small by contract; beyond this many files the
# list is treated as "the whole tree" and capped so a tick cannot stall on it.
MAX_CANDIDATES = 500


def _matches(root: Path, pattern: str) -> list[Path]:
    candidate = Path(pattern)
    if candidate.is_absolute():
        if candidate.is_file():
            return [candidate]
        if candidate.is_dir():
            return sorted(candidate.rglob("*.py"))
        return []
    if "**" in pattern:
        return sorted(root.glob(pattern, recursive=True))
    return sorted(root.glob(pattern))


def _scope_patterns(contract: dict) -> tuple[str, ...]:
    """The files the worker will actually have, as declared patterns.

    A ``Base: snapshot`` card runs on HEAD plus its overlay, so the overlaid
    files are the only dirty ones that can reach it — checking the whole
    authorized glob would refuse on unrelated dirty files the worktree never
    gets. Otherwise the authorized files are the scope (and a non-snapshot
    code card is only checked on a clean repo, so repo == worktree).
    """
    if str(contract.get("base") or "").strip().lower() == "snapshot":
        snapshot = split_declared_paths(contract.get("snapshot_files") or "")
        if snapshot:
            return snapshot
    return split_declared_paths(contract.get("authorized_files") or "")


def _candidate_files(contract: dict, root: Path) -> list[Path]:
    """The Python files to compile for *contract* inside *root* (may be empty).

    A declared scope replaces the core-module fallback: an empty or
    non-Python declaration is not a syntax error, so there is nothing to check.
    """
    declared = _scope_patterns(contract)
    if declared:
        found: list[Path] = []
        seen: set[Path] = set()
        for pattern in declared:
            for match in _matches(root, pattern):
                if not match.is_file() or match.suffix != ".py" or match in seen:
                    continue
                seen.add(match)
                found.append(match)
        return found[:MAX_CANDIDATES]
    found = []
    for relative in CORE_MODULES:
        candidate = root / relative
        if candidate.is_file():
            found.append(candidate)
    return found[:MAX_CANDIDATES]


def _compile_error(path: Path) -> Optional[str]:
    """First syntax/compile error in *path*, formatted ``name:line: message``.

    ``None`` when the file compiles (or cannot be read — unreadable is not a
    syntax error and must not block a spawn on a permissions quirk).
    """
    try:
        source = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        compile(source, str(path), "exec")
    except SyntaxError as exc:
        where = f"{path.name}:{exc.lineno}" if exc.lineno else path.name
        return f"{where}: {exc.msg}"
    except ValueError as exc:  # null bytes, etc.
        return f"{path.name}: {exc}"
    return None


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def runtime_refusal(
    body: Optional[str],
    workspace_kind: Optional[str],
    workspace_path: Optional[str | os.PathLike[str]],
    *,
    exists: Optional[Any] = None,
    board_default: str = "",
) -> Optional[dict]:
    """Return a refusal payload when the tree a card would work on does not
    compile, else ``None``. Read-only: nothing is created or modified.

    ``dir``/``worktree`` cards are checked on their workspace; any other kind
    (``scratch``, generated at claim time by the worker) has no pre-existing
    tree to compile, so it is skipped rather than assumed good.
    """
    if exists is None:
        exists = os.path.exists
    kind = str(workspace_kind or "scratch")
    if kind not in ("dir", "worktree"):
        return None
    path = os.fspath(workspace_path) if workspace_path is not None else ""
    root = Path(path or board_default).expanduser()
    if not str(root) or not exists(root):
        return None
    contract = parse_contract(body)
    if contract.get("mode") != "code":
        return None
    root = root.resolve()
    for candidate in _candidate_files(contract, root):
        message = _compile_error(candidate)
        if message is not None:
            return {
                "code": RUNTIME_NOT_IMPORTABLE,
                "file": _relative(candidate, root),
                "path": str(candidate),
                "error": message,
                "workspace_kind": kind,
                "workspace_path": str(root),
            }
    return None