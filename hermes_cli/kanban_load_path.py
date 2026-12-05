"""Load-path acceptance: a completion claim must be true of the tree the host loads.

``kanban_complete`` already refuses a PR card whose acceptance evidence is
missing.  It does not otherwise look at *where* the claimed work landed, so a
worker that edits a worktree, a detached copy, a stale clone, or an
uncommitted tree passes every check and a human discovers the gap at runtime.
This module is the sibling check: compare the claim against the tree the
consumer actually imports, and refuse with a reason that names it.

Claims are structured, never inferred from prose:

* ``metadata.commit`` / ``commits`` / ``commit_sha`` / ``sha`` / ``head_sha`` —
  a commit the completion says landed.  For a host-imported tree it must be an
  ancestor of that tree's ``HEAD``, or byte-identical there (a cherry-pick
  mints a new sha for the same change).  For a plain repo card the branch
  carries it: the commit is landed if it is reachable from any ref of the
  card's own checkout, since a repo card delivers a branch or PR, not ``HEAD``.
* ``metadata.changed_files`` / ``files`` — repo-relative paths.  Each must be
  present at a loaded tree and committed there (present in ``HEAD``, no
  working-tree diff).

Loaded trees, in the order they are resolved:

1. A target the card *declares* — a ``load-path: <path>`` line in the card
   body (or ``metadata.load_path``).  This is the only way to land outside the
   default trees (an archive, a downstream repo); there is no silent bypass,
   and a declared target that does not exist is itself a refusal.
2. The Hermes install this tool imports from, plus every plugin tree the host
   loads: ``$HERMES_HOME/plugins/<name>`` and ``<profile home>/plugins/<name>``
   for each profile on the host.
3. The card's own workspace (a repo card gates in its own checkout).

The gate fails open on anything it cannot resolve — an exception, an
unreadable tree, a non-git root — because a wrong refusal blocks legitimate
work.  It refuses only on a claim it positively falsified.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

_LOG = logging.getLogger(__name__)

# ``load-path: /abs/path`` in a card body.  The only declared-target syntax.
_DECLARED = re.compile(
    r"^[ \t>*-]*`?(?:load-path|load_path)[ \t]*:[ \t]*`?([^`\n]+?)`?[ \t]*$",
    re.MULTILINE,
)
_SHA = re.compile(r"[0-9a-f]{7,40}")
_COMMIT_KEYS = ("commit", "commits", "commit_sha", "sha", "head_sha", "loaded_commit", "pushed_commit")
_PATH_KEYS = ("changed_files", "files")
_GIT_TIMEOUT = 15
# An object probe in a partial clone can try to fetch over the network; bound it
# short so a completion never waits on a promisor remote.
_PROBE_TIMEOUT = 4
_INSTALL_ROOT = Path(__file__).resolve().parent.parent
# A path claim must look repo-relative; artifacts (absolute paths), globs and
# URLs are not load-path claims and are never verified here.
_UNCLAIMABLE = re.compile(r"[*?\[\]]")
# Whitespace, punctuation-as-prose and separators: a handoff list that reads
# like a sentence is not a path claim and must never be refused as one.
_PROSE = re.compile(r"[\s()\[\],;:+|=<>\"']")


@dataclass(frozen=True)
class Claim:
    """One falsifiable statement a completion makes about its own work."""

    kind: str  # "path" | "commit"
    value: str


@dataclass(frozen=True)
class LoadRoot:
    """A tree the consumer imports, and how it was resolved."""

    path: str
    kind: str  # "declared" | "install" | "plugin" | "workspace"
    label: str


@dataclass
class Verdict:
    ok: bool
    refusals: list[str] = field(default_factory=list)
    roots: list[LoadRoot] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    note: str = ""

    def receipt(self) -> dict[str, Any]:
        """Event payload: durable, and free of file contents or secrets."""
        return {
            "ok": self.ok,
            "note": self.note,
            "roots": [{"path": r.path, "kind": r.kind, "label": r.label} for r in self.roots],
            "claims": [{"kind": c.kind, "value": c.value} for c in self.claims],
            "refusals": list(self.refusals),
            "recovery": (
                "Land the claimed work in the tree the host loads (or declare the real target "
                "with a `load-path: <path>` line in the card body), then retry kanban_complete. "
                "Nothing was mutated; the card is still in flight."
            ),
        }


# ---------------------------------------------------------------------------
# claims
# ---------------------------------------------------------------------------


def claims_from(metadata: Any) -> list[Claim]:
    """Structured claims in a completion's ``metadata``.  Prose is never scanned."""
    if not isinstance(metadata, dict):
        return []
    claims: list[Claim] = []
    for key in _PATH_KEYS:
        value = metadata.get(key)
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            if not isinstance(item, str):
                continue
            path = item.strip()
            if not path or path.startswith(("/", "~")) or "://" in path:
                continue
            if _UNCLAIMABLE.search(path) or path.startswith("../"):
                continue
            # A handoff list is not always a file list: "plugin(profile clone):
            # src/x.py + tests/y.py" is prose with a colon, not a claim.
            if _PROSE.search(path):
                continue
            claims.append(Claim("path", path.lstrip("./") if path.startswith("./") else path))
    for key in _COMMIT_KEYS:
        value = metadata.get(key)
        if isinstance(value, dict):
            value = value.get("sha") or value.get("commit")
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            if isinstance(item, str) and _SHA.fullmatch(item.strip().lower()):
                claims.append(Claim("commit", item.strip().lower()))

    # One claim per distinct (kind, value), stable order.
    seen: set[tuple[str, str]] = set()
    unique: list[Claim] = []
    for claim in claims:
        key = (claim.kind, claim.value)
        if key not in seen:
            seen.add(key)
            unique.append(claim)
    return unique


def declared_target(body: Optional[str], metadata: Any) -> Optional[str]:
    """The card's explicitly declared landing target, if any."""
    if isinstance(body, str):
        match = _DECLARED.search(body)
        if match and match.group(1).strip():
            return match.group(1).strip()
    if isinstance(metadata, dict):
        value = metadata.get("load_path")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


# ---------------------------------------------------------------------------
# load roots
# ---------------------------------------------------------------------------


def _hermes_home() -> Optional[Path]:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:  # pragma: no cover - constants unavailable
        home = os.environ.get("HERMES_HOME", "").strip()
        return Path(home) if home else None


def _plugin_trees(home: Optional[Path]) -> Iterable[LoadRoot]:
    """Every plugin tree a host on this machine imports: ``<home>/plugins/<name>``."""
    if home is None:
        return
    homes = [home]
    profiles = home / "profiles"
    try:
        if profiles.is_dir():
            homes.extend(sorted(p for p in profiles.iterdir() if p.is_dir()))
    except OSError:
        pass
    seen: set[str] = set()
    for candidate in homes:
        plugins_dir = candidate / "plugins"
        try:
            if not plugins_dir.is_dir():
                continue
            children = sorted(plugins_dir.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or child.name.startswith("."):
                continue
            resolved = str(child.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            label = f"plugin tree the host imports ({candidate.name}/plugins/{child.name})"
            yield LoadRoot(resolved, "plugin", label)


def _git_dirs(root: str) -> tuple[Optional[Path], Optional[Path]]:
    """``(--git-dir, --git-common-dir)`` resolved, or ``(None, None)``."""
    rc1, raw_dir = _git(["rev-parse", "--git-dir"], root)
    rc2, raw_common = _git(["rev-parse", "--git-common-dir"], root)
    if rc1 != 0 or rc2 != 0:
        return None, None
    base = Path(root)
    resolved = []
    for raw in (raw_dir.strip(), raw_common.strip()):
        path = Path(raw)
        resolved.append(Path(path if path.is_absolute() else base / path).resolve())
    return resolved[0], resolved[1]


def _primary_checkout(root: str) -> Optional[str]:
    """The primary checkout of ``root`` if ``root`` is a linked worktree, else ``None``.

    A host imports the primary checkout; a linked worktree is where work is
    staged, never where it is loaded from.
    """
    git_dir, common_dir = _git_dirs(root)
    if git_dir is None or common_dir is None or git_dir == common_dir:
        return None
    return str(common_dir.parent)


def loaded_roots(
    *, workspace: Optional[str], body: Optional[str], metadata: Any,
) -> list[LoadRoot]:
    """The trees this completion may legitimately have landed in, in trust order."""
    declared = declared_target(body, metadata)
    if declared:
        base = Path(workspace) if workspace and not os.path.isabs(declared) else None
        target = Path(declared)
        if base is not None:
            target = base / declared
        return [LoadRoot(str(target), "declared", "declared by the card as its load path")]
    roots: list[LoadRoot] = [
        LoadRoot(str(_INSTALL_ROOT), "install", "the Hermes install this tool imports from"),
    ]
    roots.extend(_plugin_trees(_hermes_home()))
    if workspace:
        checkout = Path(workspace).resolve()
        primary = _primary_checkout(str(checkout))
        # A worktree of a repo the host loads is not itself a load path: the
        # host imports the primary checkout, which is already in ``roots``.
        loaded = {r.path for r in roots}
        if not (primary and str(Path(primary).resolve()) in loaded):
            roots.append(LoadRoot(str(checkout), "workspace", "the card's own workspace checkout"))
    return roots


# ---------------------------------------------------------------------------
# git presence
# ---------------------------------------------------------------------------


def _git(args: list[str], cwd: str, timeout: float = _GIT_TIMEOUT) -> tuple[int, str]:
    env = dict(
        os.environ,
        GIT_OPTIONAL_LOCKS="0",
        GIT_TERMINAL_PROMPT="0",
        # A partial clone (``--filter=blob:none``) lazily fetches a missing
        # object from the promisor remote: `cat-file -e <sha>` then blocks on
        # the network for the whole subprocess timeout. This gate must never
        # touch the network to answer a local question.
        GIT_NO_LAZY_FETCH="1",
    )

    try:
        proc = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            stdin=subprocess.DEVNULL, env=env, check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, ""
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    # Raw stdout: ``git status --porcelain -z`` encodes the status in the first
    # two columns, so stripping would shift a path claim by its leading space.
    return proc.returncode, proc.stdout


def _is_repo(root: str) -> bool:
    return _git(["rev-parse", "--git-dir"], root)[0] == 0


class _TreeState:
    """One git root's answer for every claimed path, in a fixed number of calls.

    A completion can claim dozens of paths; asking git once per path per root
    turns a gate into a stall (400 cards replayed over one board). This batches
    the tree listing and the working-tree status per root.
    """

    def __init__(self, root: str, paths: list[str]):
        self.root = root
        self.tracked: set[str] = set()
        self.dirty: set[str] = set()
        self.is_repo = _git(["rev-parse", "--git-dir"], root)[0] == 0
        if not self.is_repo or not paths:
            return
        rc, out = _git(["ls-tree", "-r", "--name-only", "HEAD", "--", *paths], root)
        if rc == 0:
            self.tracked = {line.strip() for line in out.splitlines() if line.strip()}
        # ``git diff HEAD`` + ``ls-files --others`` rather than ``git status``:
        # status also refresh-scans every untracked directory, which on a big
        # checkout (node_modules) costs seconds per completion.
        dirty: set[str] = set()
        for args in (["diff", "--name-only", "-z", "HEAD", "--", *paths],
                     ["ls-files", "--others", "--exclude-standard", "-z", "--", *paths]):
            rc, out = _git(args, root)
            if rc == 0:
                dirty.update(item.strip() for item in out.split("\0") if item.strip())
        self.dirty = dirty

    def state(self, rel: str) -> str:
        """``landed`` | ``uncommitted`` | ``absent`` | ``unknown``."""
        try:
            exists = (Path(self.root) / rel).exists()
        except OSError:
            return "unknown"
        if not self.is_repo:
            return "landed" if exists else "absent"
        if rel in self.dirty:
            return "uncommitted"
        if rel in self.tracked:
            return "landed" if exists else "uncommitted"
        if exists:
            return "uncommitted"
        # A path deleted by a commit that is in this tree's HEAD landed there too.
        if _git(["log", "-1", "--format=%h", "--", rel], self.root)[1]:
            return "landed"
        return "absent"


def _contains(root: str, sha: str) -> bool:
    return _git(["merge-base", "--is-ancestor", sha, "HEAD"], root)[0] == 0


def _same_content(root: str, sha: str) -> bool:
    """Is every path ``sha`` touches byte-identical at this tree's ``HEAD``?

    A cherry-pick mints a new sha for the same change, so ancestry alone would
    call a landed fix unlanded. Content identity is the question the card is
    actually asking: is the work in the tree the host imports?
    """
    rc, out = _git(["diff-tree", "--no-commit-id", "--name-only", "-r", sha], root)
    paths = [line.strip() for line in out.splitlines() if line.strip()]
    if rc != 0 or not paths:
        return False
    for path in paths:
        claimed = _git(["rev-parse", f"{sha}:{path}"], root)
        loaded = _git(["rev-parse", f"HEAD:{path}"], root)
        if claimed[0] != 0 or loaded[0] != 0 or claimed[1] != loaded[1]:
            return False
    return True


def _reachable_from_a_ref(root: str, sha: str) -> bool:
    """Is ``sha`` on any branch or tag of this repo?  A repo card delivers a
    branch/PR, so the branch — not the current ``HEAD`` — is its landing point.
    A host-imported tree (plugin, install) has no such latitude: it imports
    ``HEAD``, which is why this rule is only applied to workspace roots.
    """
    rc, out = _git(["for-each-ref", "--contains", sha, "--count=1",
                    "refs/heads", "refs/remotes", "refs/tags"], root)
    return rc == 0 and bool(out.strip())


def _pr_backed(metadata: Any) -> bool:
    """Does the handoff carry a pull-request URL?  A PR is verified evidence of
    its own head commit (the PR gate re-reads the head sha from GitHub), so an
    object this host cannot find is not a fabrication when the PR names it.
    """
    if not isinstance(metadata, dict):
        return False
    for key in ("published_pr", "pr", "pr_url", "pull_request", "upstream_pr"):
        value = metadata.get(key)
        if isinstance(value, str) and "://" in value and "/pull/" in value:
            return True
    return False


def _worktrees_of(root: str) -> list[str]:
    """Sibling worktrees of a git root — where 'committed, not loaded' work hides."""
    rc, out = _git(["worktree", "list", "--porcelain"], root)
    if rc != 0:
        return []
    return [
        line.split(" ", 1)[1].strip()
        for line in out.splitlines()
        if line.startswith("worktree ") and line.split(" ", 1)[1].strip() != root
    ]


def _refusal(claimed: str, root: str, why: str) -> str:
    return f"claimed {claimed} is not in the tree the host loads ({root}) — {why}"


def _target(checked: list[LoadRoot]) -> LoadRoot:
    """The root a refusal names: the card's own checkout when it has one."""
    return next((r for r in checked if r.kind == "workspace"), checked[0])


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------


def verify(
    *, workspace: Optional[str], body: Optional[str], metadata: Any,
) -> Verdict:
    """Compare a completion's structured claims against the loaded trees."""
    claims = claims_from(metadata)
    if not claims:
        return Verdict(ok=True, note="no load-path claims in metadata")
    if not workspace and not declared_target(body, metadata):
        return Verdict(ok=True, note="no workspace or declared load path to compare against",
                       claims=claims)
    roots = loaded_roots(workspace=workspace, body=body, metadata=metadata)
    verdict = Verdict(ok=True, roots=roots, claims=claims)
    existing = [r for r in roots if r.kind == "declared"]
    if existing and not Path(existing[0].path).exists():
        verdict.ok = False
        verdict.refusals.append(
            _refusal("the card's declared load-path", existing[0].path,
                     "the declaration is explicit but that tree does not exist")
        )
        return verdict
    checked: list[LoadRoot] = [r for r in roots if Path(r.path).exists()]
    if not checked:
        return Verdict(ok=True, note="no load path resolved on this host", roots=roots, claims=claims)
    # Without the card's own checkout there is no second tree to compare a
    # missing artifact against, so only a loaded tree that *positively*
    # falsifies the claim can refuse. Store that in the receipt, not the verdict.
    evidence_gone = bool(workspace) and not Path(workspace).exists()
    # An "absent everywhere" refusal needs a tree that could have carried it:
    # the card's own checkout, or a target it declared. A scratch directory is
    # not evidence about any repo, so silence there is not a refusal.
    ws_repo = False
    if workspace and Path(workspace).exists():
        ws_path = str(Path(workspace).resolve())
        ws_repo = _is_repo(ws_path) or bool(_primary_checkout(ws_path))
    comparable = ws_repo or any(root.kind == "declared" for root in roots)
    if evidence_gone:
        verdict.note = "the card's workspace is gone; only positive falsification from a loaded tree counts"
    paths = [c.value for c in claims if c.kind == "path"]
    # Only a tree that holds at least one claimed path (or is the card's own
    # checkout) can say anything about them; a host with 40 plugin trees must
    # not spawn 40 git processes per completion to learn that.
    path_roots = [
        root for root in checked
        if root.kind in ("workspace", "declared")
        or any((Path(root.path) / path).exists() for path in paths)
    ] if paths else []
    trees = {root.path: _TreeState(root.path, paths) for root in path_roots}
    # A commit claim can only live in the card's own repo or one that holds a
    # claimed path; anything else is a probe the gate does not need.
    commit_probes: list[LoadRoot] = []
    if any(c.kind == "commit" for c in claims):
        seen_probe: set[str] = set()
        candidates = list(path_roots)
        if workspace and Path(workspace).exists():
            resolved_ws = str(Path(workspace).resolve())
            # Only if loaded_roots counted it: a worktree of a loaded repo is
            # not a load path, and must not become a probe either.
            if any(str(Path(r.path).resolve()) == resolved_ws for r in checked):
                candidates.append(LoadRoot(resolved_ws, "workspace",
                                           "the card's own workspace checkout"))
        for root in candidates:
            key = str(Path(root.path).resolve())
            if key not in seen_probe:
                seen_probe.add(key)
                commit_probes.append(root)

    for claim in claims:
        if claim.kind == "path":
            states = [(root, trees[root.path].state(claim.value)) for root in path_roots]
            if any(state == "landed" for _, state in states):
                continue
            dirty = next((root for root, state in states if state == "uncommitted"), None)
            if dirty is not None:
                verdict.ok = False
                verdict.refusals.append(
                    _refusal(claim.value, dirty.path,
                             "the file is there but the working tree is not committed")
                )
                continue
            # Absent everywhere: name the tree where the work actually sits, if
            # it is a worktree of a loaded repo (the 'committed, not loaded' shape).
            hidden = next(
                (f"{wt} (a worktree of {root.path})" for root in checked
                 for wt in _worktrees_of(root.path)
                 if (Path(wt) / claim.value).exists()),
                None,
            )
            if hidden is None and (evidence_gone or not comparable):
                continue
            verdict.ok = False
            verdict.refusals.append(
                _refusal(claim.value, _target(checked).path,
                         f"no loaded tree contains it now; the work is in {hidden}" if hidden
                         else "no loaded tree contains it now")
            )
        else:
            # Probe only the repos that could hold this commit: the card's own
            # checkout plus the repos that hold a claimed path. Probing every
            # tree on the host is both pointless and, on a partial clone
            # (`blob:none`), a network fetch that can block for the timeout.
            probes = commit_probes or checked
            holders, unknown = [], []
            for root in probes:
                if not _is_repo(root.path):
                    continue
                rc, _out = _git(["cat-file", "-e", f"{claim.value}^{{commit}}"], root.path, timeout=_PROBE_TIMEOUT)
                if rc == 0:
                    holders.append(root)
                elif rc == 124:
                    unknown.append(root)
            if not holders:
                if evidence_gone or unknown or not comparable or _pr_backed(metadata):
                    continue  # the commit is evidenced elsewhere, or we could not look locally
                verdict.ok = False
                verdict.refusals.append(
                    _refusal(claim.value, _target(checked).path,
                             "no loaded tree has that commit object")
                )
                continue
            if any(_contains(root.path, claim.value) for root in holders):
                continue
            if any(_same_content(root.path, claim.value) for root in holders):
                continue  # cherry-picked: same change, new sha, present in the loaded HEAD
            if any(root.kind == "workspace" and _reachable_from_a_ref(root.path, claim.value)
                   for root in holders):
                continue  # a repo card delivers a branch; the branch carries it
            verdict.ok = False
            verdict.refusals.append(
                _refusal(claim.value, holders[0].path,
                         "the commit exists in that repo but the loaded HEAD does not contain it")
            )
    return verdict


def describe(verdict: Verdict) -> str:
    """One-line summary for an event payload or a tool error."""
    if verdict.ok:
        return verdict.note or "all claims present at the load path"
    return "; ".join(verdict.refusals)


def _dump(value: Any) -> str:  # pragma: no cover - debugging aid
    return json.dumps(value, default=str, sort_keys=True)
