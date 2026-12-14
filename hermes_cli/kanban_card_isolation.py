"""K-A3 — per-card worktree isolation, explicit base, hash-proven repo→install sync.

A code card (``Preflight: code``) that DECLARES a workspace inside a git repo no
longer runs in the shared checkout. The dispatcher gives it a dedicated linked
worktree ``<repo>/.worktrees/<task-id>`` on branch ``wt/<task-id>``, records the
explicit base the branch was cut from on the card (the ``worktree_base`` column
plus a ``worktree_isolated`` event), and the worker context renders repo,
branch/worktree, base and the install path to sync after review.

A source checkout carrying uncommitted diffs can no longer become that base
silently. Either the card DECLARES a snapshot (``Base: snapshot`` with
``Snapshot files:`` — defaulting to its Authorized files), whose declared files
are copied into the worktree with a per-file sha256 proof, or the preflight
refuses the card with ``dirty_base`` naming the dirty paths and the two permitted
fixes (commit/stash the diffs, or declare the snapshot). ``worktree``-kind cards
are already isolated, so only their base is recorded — the source checkout's
dirtiness never gates them.

``sync-install`` copies a reviewed card's files from the repo (or its worktree)
into the live install's editable workspace, proven by sha256 on both sides, and
gated: a ``local-only`` card that has not been reviewed is refused by default.

Every git call is read-only except ``worktree add`` (guarded env, delegated to
``kanban_db_workspace._ensure_git_worktree``) and the snapshot copy, which never
touches the source tree.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from hermes_cli.kanban_card_preflight import parse_contract, split_declared_paths
from utils.git import run_git

# Structured refusal code for a dirty base (same bucket/event as K-A1's codes:
# ``preflight_refused`` + ``DispatchResult.preflight_blocked``).
REFUSE_DIRTY_BASE = "dirty_base"

# ``Base:`` value selecting the declared-snapshot mode.
SNAPSHOT_MODE = "snapshot"

# Dirty paths named in one refusal / isolation event (the count always rides).
_DIRTY_PATH_CAP = 20

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class RepoProbe:
    """Read-only facts about the git repo a card's workspace identifies."""

    repo_root: Path          # main checkout (common-dir parent), never the worktree
    head: str                # full HEAD sha — the base a fresh branch is cut from
    branch: Optional[str]    # current branch, None when detached
    dirty_paths: tuple[str, ...]
    dirty_count: int         # -1 = status unreadable (fails safe toward dirty)
    status_known: bool

    @property
    def dirty(self) -> bool:
        return not self.status_known or self.dirty_count > 0


@dataclass(frozen=True)
class Isolation:
    """The isolated workspace decision recorded on a code card."""

    worktree: Path
    branch: str
    base: str                # explicit base sha, recorded on the card
    repo_root: Path
    mode: str                # "worktree" (created/redirected) | "worktree-kind"
    snapshot: tuple[dict, ...] = ()   # [{path, sha256}] for a declared snapshot


def _git_out(path: Path | str, *args: str, timeout: float = 15, strip: bool = True) -> Optional[str]:
    """Read-only ``git -C path args``; stdout (or None on any failure).

    ``strip=False`` keeps leading whitespace: ``status --porcelain -z`` encodes a
    file's staged/unstaged state in that entry's first two characters, and
    stripping them would misread a modified file as untracked.
    """
    try:
        result = run_git([*args], cwd=str(path), env=None, timeout=timeout)
    except Exception:
        return None  # unusable/missing path, git absent: never raise out of a probe
    if result.returncode != 0:
        return None
    return result.stdout.strip() if strip else result.stdout


def _repo_root_of(path: Path | str) -> Optional[Path]:
    """The MAIN repo root owning *path* (a linked worktree resolves to its repo)."""
    common = _git_out(path, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common:
        common_dir = Path(common).expanduser()
        if common_dir.name == ".git":
            return common_dir.parent
    toplevel = _git_out(path, "rev-parse", "--show-toplevel")
    return Path(toplevel).expanduser().resolve() if toplevel else None


def _dirty_entries(path: Path | str) -> tuple[tuple[str, ...], bool]:
    """``(porcelain paths, status_readable)``; unreadable fails toward dirty."""
    raw = _git_out(path, "status", "--porcelain", "-z", "--untracked-files=normal", strip=False)
    if raw is None:
        return (), False
    raw = raw.rstrip("\r\n\0")
    entries = [chunk for chunk in raw.split("\0") if chunk]
    paths = tuple(
        chunk[3:] if len(chunk) > 3 and chunk[2] == " " else chunk
        for chunk in entries
    )
    return paths, True


def _linked_worktree_roots(path: Path | str) -> tuple[Path, ...]:
    """Registered linked-worktree roots excluding the main checkout itself."""
    raw = _git_out(path, "worktree", "list", "--porcelain")
    if not raw:
        return ()
    roots = []
    for line in raw.splitlines():
        if line.startswith("worktree "):
            try:
                roots.append(Path(line[len("worktree "):].strip()).resolve())
            except OSError:
                continue
    return tuple(roots)


def _is_source_dirt(repo_root: Path, entry: str, linked_roots: tuple[Path, ...]) -> bool:
    """Whether a porcelain entry is dirtiness of the source checkout itself.

    An entry living inside a registered linked worktree is that worktree's
    content, not the source repo's — and neither is the directory that HOLDS
    them: ``<repo>/.worktrees`` shows up as one untracked entry, and counting it
    would refuse every second code card of the same repo as a "dirty base".
    """
    if not linked_roots:
        return True
    try:
        resolved = (repo_root / entry.rstrip("/")).resolve()
    except OSError:
        return True
    for root in linked_roots:
        if (resolved.is_relative_to(root) and resolved != root) or root.is_relative_to(resolved):
            return False
    return True


def probe_repo(path: Path | str | None, *, dirty_cap: int = _DIRTY_PATH_CAP) -> Optional[RepoProbe]:
    """Probe the repo *path* identifies, or None when it identifies none.

    Read-only: ``rev-parse`` + ``status`` + ``worktree list``. An empty repo (no
    commits) has no base to cut a branch from, so it probes as no repo at all
    and the card keeps today's behaviour. A ``status`` that cannot be read makes
    the probe dirty (fail safe).
    """
    if not path:
        return None
    target = Path(path).expanduser()
    repo_root = _repo_root_of(target)
    if repo_root is None:
        return None
    head = _git_out(target, "rev-parse", "HEAD")
    if not head:
        return None  # no commits yet — nothing to base a worktree on
    branch = _git_out(target, "branch", "--show-current") or None
    paths, known = _dirty_entries(target)
    if known:
        linked = tuple(root for root in _linked_worktree_roots(target) if root != repo_root)
        paths = tuple(p for p in paths if _is_source_dirt(repo_root, p, linked))
    return RepoProbe(
        repo_root=repo_root,
        head=head,
        branch=branch,
        dirty_paths=paths[:dirty_cap],
        dirty_count=len(paths) if known else -1,
        status_known=known,
    )


def repo_root_for(path: Path | str | None) -> Optional[Path]:
    """The MAIN repo root owning *path* — the shared-repo identity the
    dispatcher's per-repo single-writer lock keys on (K-O1).

    Light probe: one ``rev-parse --git-common-dir``, no status read, so a
    linked worktree resolves to its main checkout exactly like
    :func:`probe_repo` does. ``None`` when *path* identifies no repo.
    """
    if not path:
        return None
    return _repo_root_of(path)


def declared_base(contract: dict) -> tuple[str, str]:
    """``(mode, ref)`` from the card's ``Base:`` line: ``snapshot``, ``head`` or
    ``sha`` with the declared 40-hex commit; anything else degrades to ``head``."""
    raw = (contract.get("base") or "").strip()
    if raw.lower() == SNAPSHOT_MODE:
        return SNAPSHOT_MODE, ""
    token = raw.split()[0] if raw else ""
    return ("sha", token) if _SHA_RE.match(token) else ("head", "")


def dirty_base_refusal(probe: RepoProbe) -> dict:
    """The structured ``dirty_base`` refusal payload."""
    paths = ", ".join(probe.dirty_paths) or "(none listed)"
    if not probe.status_known:
        detail = (
            f"repo {probe.repo_root} has uncommitted changes that could not be "
            "read (`git status` failed); refusing to base this code card's "
            "worktree on an unknown checkout — commit or stash the diffs, or "
            "declare `Base: snapshot` (+ `Snapshot files:`) on the card"
        )
    else:
        detail = (
            f"repo {probe.repo_root} has {probe.dirty_count} uncommitted "
            f"change(s) ({paths}); a worktree based on HEAD would drop them "
            "silently — commit or stash the diffs (they become the base), or "
            "declare `Base: snapshot` (+ `Snapshot files:`) on the card"
        )
    return {
        "code": REFUSE_DIRTY_BASE,
        "detail": detail,
        "repo_root": str(probe.repo_root),
        "head": probe.head,
        "dirty_count": probe.dirty_count,
    }


def isolation_preflight(
    body: Optional[str],
    workspace_kind: Optional[str],
    workspace_path: Optional[str],
    *,
    board_default: str = "",
    probe: Optional[Any] = None,
) -> Optional[dict]:
    """K-A3 preflight decision, or None when the card may be claimed.

    Only a ``Preflight: code`` card whose DECLARED workspace (or, for a
    ``worktree`` card, the board's default workdir) sits inside a git repo is
    considered — and only for the kinds that would otherwise land in the shared
    checkout. ``worktree`` cards are already isolated. A dirty source is refused
    with ``dirty_base`` unless the card declares a snapshot. ``probe`` is a test
    seam replacing :func:`probe_repo`.
    """
    contract = parse_contract(body)
    if contract["mode"] != "code":
        return None
    kind = str(workspace_kind or "scratch")
    if kind == "worktree":
        return None  # already isolated: the source checkout's state is irrelevant
    declared = (workspace_path or "").strip()
    if not declared:
        return None  # scratch: generated at claim time, no declared repo
    finder = probe or probe_repo
    repo = finder(declared)
    if repo is None:
        return None  # no git repo identifiable — today's behaviour stands
    if not repo.dirty:
        return None
    if declared_base(contract)[0] == SNAPSHOT_MODE:
        return None  # declared snapshot: accepted, overlaid at claim time
    return dirty_base_refusal(repo)


def _expand_snapshot_paths(
    repo_root: Path, entries: Sequence[str],
) -> tuple[tuple[str, Path], ...]:
    """``(relative posix path, absolute source)`` for declared snapshot entries.

    Exact relative paths and globs both resolve inside *repo_root*; absolute
    paths, ``..`` escapes and missing entries are never guessed.
    """
    resolved: list[tuple[str, Path]] = []
    for entry in entries:
        entry = entry.strip().strip("\"'")
        if not entry or entry.startswith(("/", "\\")) or ".." in Path(entry).parts:
            continue
        if any(ch in entry for ch in "*?["):
            for hit in sorted(repo_root.glob(entry)):
                if hit.is_file():
                    resolved.append((hit.relative_to(repo_root).as_posix(), hit))
            continue
        source = repo_root / entry
        if source.is_file():
            resolved.append((Path(entry).as_posix(), source))
    return tuple(resolved)


def overlay_snapshot(
    repo_root: Path, worktree: Path, entries: Sequence[str],
) -> tuple[dict, ...]:
    """Copy the declared snapshot files into *worktree*, sha256-proven per file.

    Returns the proof records also written to the ``worktree_isolated`` event.
    Raises on a containment or hash failure so a broken overlay fails the claim
    instead of handing the worker a silently wrong tree.
    """
    repo_key = str(repo_root.resolve())
    worktree_key = str(worktree.resolve())
    proofs: list[dict] = []
    for rel, source in _expand_snapshot_paths(repo_root, entries):
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        dest = worktree / rel
        if not str(dest.resolve()).startswith(worktree_key):
            raise RuntimeError(f"snapshot entry {rel!r} escapes the worktree")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"snapshot copy of {rel!r} failed its sha256 check")
        proofs.append({"path": rel, "sha256": digest, "source": repo_key})
    return tuple(proofs)


def _merge_base(worktree: Path, branch: str) -> Optional[str]:
    if not branch:
        return None
    return _git_out(worktree, "merge-base", branch, "HEAD")


def resolve_isolation(
    task: Any,
    workspace: Path | str,
    *,
    contract: dict,
    board_default: str = "",
    resolved_branch: Optional[str] = None,
) -> Optional[Isolation]:
    """Decide the isolated workspace for a claimed card, or None to keep it.

    Redirects a ``dir`` (or legacy explicit-``scratch``) code card into
    ``<repo>/.worktrees/<task-id>`` on ``wt/<task-id>``; records the base for an
    already-isolated ``worktree`` card; overlays a declared snapshot. ``None``
    means the card keeps the workspace the caller resolved — no repo identifiable,
    not a code card, no declared path.
    """
    contract = contract or parse_contract(getattr(task, "body", None))
    if contract["mode"] != "code":
        return None
    kind = str(getattr(task, "workspace_kind", None) or "scratch")
    declared = (getattr(task, "workspace_path", None) or "").strip()
    if kind != "worktree" and not declared:
        return None  # scratch: generated at claim time, nothing declared
    repo = probe_repo((declared or board_default) or None)
    if repo is None:
        return None  # no repo identifiable — today's behaviour stands
    base_mode, base_ref = declared_base(contract)
    snapshot_entries = split_declared_paths(
        contract.get("snapshot_files") or contract.get("authorized_files") or ""
    )

    if kind != "worktree":
        if repo.dirty and base_mode != SNAPSHOT_MODE:
            # The preflight refused this; a repo that turned dirty between the
            # gate and the claim fails the claim rather than mix silently.
            raise RuntimeError(dirty_base_refusal(repo)["detail"])
        from hermes_cli import kanban_db_workspace as _kbw  # late: import cycle
        branch = (getattr(task, "branch_name", None) or "").strip() or f"wt/{task.id}"
        target = repo.repo_root / ".worktrees" / task.id
        _kbw._ensure_git_worktree(repo.repo_root, target, branch, base_ref or "HEAD")
        base = base_ref or repo.head
        snapshot = (
            overlay_snapshot(repo.repo_root, target, snapshot_entries)
            if base_mode == SNAPSHOT_MODE else ()
        )
        return Isolation(
            worktree=target, branch=branch, base=base,
            repo_root=repo.repo_root, mode="worktree", snapshot=snapshot,
        )

    # worktree-kind: already isolated by the resolver; record the base.
    branch = (resolved_branch or getattr(task, "branch_name", None) or "").strip()
    base = (
        (getattr(task, "worktree_base", None) or "").strip()
        or _merge_base(Path(workspace), branch)
        or repo.head
    )
    snapshot = (
        overlay_snapshot(repo.repo_root, Path(workspace), snapshot_entries)
        if base_mode == SNAPSHOT_MODE else ()
    )
    return Isolation(
        worktree=Path(workspace), branch=branch, base=base,
        repo_root=repo.repo_root, mode="worktree-kind", snapshot=snapshot,
    )


# --- repo → install sync (after review) --------------------------------------

def install_workspace(project_root: Path | str | None) -> Optional[Path]:
    """The live install's editable workspace for *project_root*, or None.

    Resolves the committed PM environment (``installs/<key>/facts.json``) and
    returns its ``workspace/``. Refuses (None) when the environment cannot be
    resolved, is not a real generation of this install, or a launcher named a
    state folder for this process (``HERMES_INSTALL_STATE_DIR``) — such a
    process must not write the real install.
    """
    if not project_root:
        return None
    try:
        from pm import environments as pm_env
        if pm_env.named_install_state_dir() is not None:
            return None
        root = Path(project_root)
        environment = pm_env.selected_venv(root)
        generations = pm_env.install_state_dir(root) / "environments"
        environment.resolve().relative_to(generations.resolve())
    except Exception:
        return None
    workspace = environment.parent / "workspace"
    try:
        if workspace.resolve() == root.resolve():
            return None  # never sync an install onto its own source tree
    except OSError:
        return None
    return workspace if workspace.is_dir() else None


def sync_gate(task: Any) -> tuple[bool, str]:
    """``(allowed_by_default, reason)`` for syncing *task*'s files to the install.

    A ``local-only`` card that has not been reviewed is refused by default; a
    publication contract or a completed (reviewed) card passes.
    """
    contract = str(getattr(task, "completion_contract", None) or "local-only").strip().lower()
    if contract != "local-only":
        return True, f"completion contract {contract!r} publishes beyond this host"
    status = str(getattr(task, "status", "") or "")
    if status == "done":
        return True, "local-only contract, card completed after review"
    return False, (
        "completion contract is local-only and the card has not been reviewed "
        "(`--force` overrides deliberately)"
    )


@dataclass(frozen=True)
class SyncEntry:
    path: str
    source_sha256: Optional[str]
    install_before: Optional[str]
    install_after: Optional[str]
    action: str            # copied | unchanged | missing | planned


def _sha256(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _sync_entries(
    source_root: Path, install_root: Path, files: Sequence[str], *, apply: bool,
) -> list[SyncEntry]:
    entries: list[SyncEntry] = []
    for rel in files:
        rel = rel.strip()
        source = source_root / rel
        target = install_root / rel
        if not rel or ".." in Path(rel).parts or rel.startswith(("/", "\\")):
            entries.append(SyncEntry(rel, None, None, None, "missing"))
            continue
        if not source.is_file():
            entries.append(SyncEntry(rel, None, _sha256(target) if target.is_file() else None,
                                     None, "missing"))
            continue
        source_hash = _sha256(source)
        install_before = _sha256(target) if target.is_file() else None
        if not apply:
            action = "unchanged" if source_hash == install_before else "planned"
            entries.append(SyncEntry(rel, source_hash, install_before, None, action))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        install_after = _sha256(target)
        if install_after != source_hash:
            # Same contract as overlay_snapshot: a torn/foreign destination is a
            # hard failure, never an entry declared "copied" with a different sha256.
            raise RuntimeError(
                f"sync apply: destination {rel!r} does not match its source sha256 "
                f"(source {source_hash}, install {install_after}) — refusing to "
                f"declare it copied"
            )
        entries.append(SyncEntry(rel, source_hash, install_before, install_after, "copied"))
    return entries


def sync_install_plan(
    source_root: Path, install_root: Path, files: Sequence[str],
) -> list[SyncEntry]:
    """Read-only plan: per-file source/install sha256, nothing written."""
    return _sync_entries(source_root, install_root, files, apply=False)


def sync_install_apply(
    source_root: Path, install_root: Path, files: Sequence[str],
) -> list[SyncEntry]:
    """Copy each file repo→install and verify the destination sha256."""
    return _sync_entries(source_root, install_root, files, apply=True)