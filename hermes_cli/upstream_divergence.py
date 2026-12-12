# house: t_04714e3c — ledger library shared by the CI guard and hermes update's pre-merge check
"""The divergence ledger: house code upstream must not silently overwrite (card t_04714e3c).

Evan's ruling 2026-12-06: ``hermes update`` merges upstream (NousResearch/hermes-agent)
into elight main, and agents only ever look when git reports a TEXT conflict. The danger
is the CLEAN merge: upstream rewrites a function the house improved, git sees no overlap,
the house intent dies silently and lands in production unreviewed.

The ledger (``.upstream/divergence.yaml``) names every region of divergence with the
reason it differs (``intent``) and the card that made it (``card``). Each entry carries a
``house: <card-id>`` marker comment at the divergence point in the code itself, so the
ledger and the tree must agree or the gate fails (drift check). Entries with
``status: house-deleted`` invert the promise: the house deleted the path on purpose, so
no marker is required — the guard instead refuses any tree where the path reappears.

This module answers four questions and nothing else:

* which ledger entries are in a change's blast radius (``intersect``),
* do markers and ledger entries still match (``drift_problems``),
* is a ``house-deleted`` path back in the tree (``deleted_path_problems``),
* may a merge of ``ref`` proceed without review (``premerge_verdict`` — only when it
  touches ZERO ledger paths).

Stdlib only, like ``pr_pipeline``: the CI step runs it with the image's own python before
the venv exists, and the updater imports it in production checkouts. A git failure during
a verdict is never a yes: callers treat "cannot decide" as "do not merge" (fail closed).
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LEDGER_REL_PATH = ".upstream/divergence.yaml"
#: Label or body annotation a PR touching a ledger path must carry (the branch name
#: prefix ``upstream-sync/`` is the third way in — an upstream-sync PR is expected to
#: touch ledger paths; that is its whole job).
ANNOTATION = "upstream-touched"
UPSTREAM_SYNC_PREFIX = "upstream-sync/"

#: A divergence marker at the point of divergence. Accepted comment shapes: ``#``
#: (python/shell/yaml), ``//`` (ts/js), ``<!--`` (markdown).
MARKER_RE = re.compile(r"(?:#|//|<!--)\s*house:\s*(?P<card>t_[0-9a-f]{8})")
#: A PR body line that annotates the PR: ``Annotation: upstream-touched`` (case-insensitive)
#: or the bare token ``upstream-touched`` on its own line.
ANNOTATION_BODY_RE = re.compile(
    rf"^\s*(?:annotation\s*:\s*)?{re.escape(ANNOTATION)}\s*$", re.IGNORECASE | re.MULTILINE
)

#: Local git is sub-second on every call this module makes; a fetch negotiates
#: with the remote and can legitimately take minutes on a large pack. The fetch
#: budget is separate because a timed-out fetch fails the gate CLOSED, so the
#: timer must not be armed too tight (card t_97702c9c).
GIT_TIMEOUT_S = 120
GIT_FETCH_TIMEOUT_S = 300


class LedgerError(ValueError):
    """The ledger is missing required shape. A broken ledger must fail the gate closed."""


#: ``Entry.status`` values. ``""`` is the normal class: a path the house keeps, marked
#: in-tree. ``house-deleted`` is the inverse class (card t_f19ab9cf): a path the house
#: DELETED on purpose — it carries no marker (a deleted path cannot hold one) and the
#: guard refuses any tree where the path reappears (``deleted_path_problems``).
ENTRY_STATUSES = frozenset({"", "house-deleted"})
HOUSE_DELETED = "house-deleted"


@dataclass(frozen=True)
class Entry:
    """One ledger row: a path (file, or directory ending in ``/``) the house diverges on."""

    path: str
    card: str
    intent: str
    area: str = ""
    date: str = ""
    status: str = ""

    def covers(self, rel_path: str) -> bool:
        """True when ``rel_path`` is this entry's file, or lives under its directory."""
        if self.path.endswith("/"):
            return rel_path.startswith(self.path)
        return rel_path == self.path


def load_ledger(root: Path | str) -> list[Entry] | None:
    """Parse the ledger, or ``None`` when the checkout has none (upstream users, tests).

    Hand-edited by design: the intent lines are prose a human reviews, and the drift
    check ties every row to a code marker, so a typo fails CI loudly rather than being
    regenerated away. Only the flat subset the ledger format uses is parsed.
    """
    path = Path(root) / LEDGER_REL_PATH
    if not path.is_file():
        return None
    return parse_ledger(path.read_text(encoding="utf-8-sig"))


def parse_ledger(text: str) -> list[Entry]:
    """Parse the ledger's flat ``entries:``-of-mappings subset. Raises LedgerError."""
    entries: list[Entry] = []
    current: dict[str, str] | None = None
    in_entries = False
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith(" "):
            # top-level key; only `entries:` carries anything the guard reads
            in_entries = stripped == "entries:"
            if in_entries:
                continue
            if stripped.startswith("version:"):
                value = stripped.partition(":")[2].strip()
                if value != "1":
                    raise LedgerError(f"unsupported ledger version: {value!r}")
            continue
        if not in_entries:
            continue
        if stripped.startswith("- "):
            if current is not None:
                entries.append(_entry_from(current))
            current = {}
            stripped = stripped[2:].strip()
            if not stripped:
                continue
        if current is None or ":" not in stripped:
            raise LedgerError(f"ledger line outside an entry: {raw!r}")
        key, _, value = stripped.partition(":")
        current[key.strip()] = _unquote(value.strip())
    if current is not None:
        entries.append(_entry_from(current))
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        key = (entry.path, entry.card)
        if key in seen:
            raise LedgerError(f"duplicate ledger entry: {entry.path} [{entry.card}]")
        seen.add(key)
    return entries


def _entry_from(fields: dict[str, str]) -> Entry:
    missing = [k for k in ("path", "card", "intent") if not fields.get(k)]
    if missing:
        raise LedgerError(f"ledger entry missing field(s): {', '.join(missing)}")
    if not re.fullmatch(r"t_[0-9a-f]{8}", fields["card"]):
        raise LedgerError(f"ledger entry card is not a card id: {fields['card']!r}")
    status = fields.get("status", "")
    if status not in ENTRY_STATUSES:
        raise LedgerError(
            f"ledger entry {fields['path']} has unknown status {status!r} "
            f"(allowed: '', 'house-deleted')"
        )
    return Entry(
        path=fields["path"],
        card=fields["card"],
        intent=fields["intent"],
        area=fields.get("area", ""),
        date=fields.get("date", ""),
        status=status,
    )


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def scan_markers(
    root: Path | str, *, git_cmd: Sequence[str] = ("git",)
) -> dict[tuple[str, str], list[int]]:
    """Every ``house: <card>`` marker in tracked files: {(file, card): [line numbers]}.

    Tracked files only (``git grep``): an untracked scratch marker must not shape a gate
    verdict, and the whole tree scan gets one bounded subprocess instead of a python walk
    (the tree is ~28k files).
    """
    pat = r"(#|//|<!--)[ \t]*house:[ \t]*(t_[0-9a-f]{8})"
    try:
        proc = subprocess.run(
            [*git_cmd, "grep", "-n", "-I", "-E", "-e", pat],
            cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=GIT_TIMEOUT_S, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LedgerError(f"marker scan failed: {exc}") from exc
    if proc.returncode not in (0, 1):  # 1 simply means "no matches"
        raise LedgerError(f"marker scan failed: git grep rc={proc.returncode} {proc.stderr.strip()}")
    found: dict[tuple[str, str], list[int]] = {}
    for line in proc.stdout.splitlines():
        file_part, _, rest = line.partition(":")
        line_no, _, text = rest.partition(":")
        match = MARKER_RE.search(text)
        if not match or not line_no.isdigit():
            continue
        found.setdefault((file_part, match.group("card")), []).append(int(line_no))
    return found


def drift_problems(ledger: list[Entry], markers: dict[tuple[str, str], list[int]]) -> list[str]:
    """Marker/ledger disagreements. Either direction fails: a marker nobody promised to
    keep (it will be deleted without a thought), or a promise the code no longer keeps.

    ``house-deleted`` entries are exempt from the forward requirement: a deleted path
    cannot carry a marker, and their anti-resurrection check is ``deleted_path_problems``.
    The reverse direction (a marker with no entry) stays unconditional."""
    problems: list[str] = []
    for entry in ledger:
        if entry.status == HOUSE_DELETED:
            continue
        if not any(file == entry.path or _under(file, entry) for (file, card) in markers
                   if card == entry.card):
            problems.append(
                f"ledger entry {entry.path} [{entry.card}] has no `house: {entry.card}` "
                f"marker at its divergence point (intent: {entry.intent})"
            )
    for (file, card), lines in sorted(markers.items()):
        if not any(e.card == card and (e.path == file or _under(file, e)) for e in ledger):
            problems.append(
                f"marker at {file}:{lines[0]} (card {card}) has no ledger entry "
                f"— add the intent line to {LEDGER_REL_PATH} or remove the marker"
            )
    return problems


def _under(file: str, entry: Entry) -> bool:
    return entry.path.endswith("/") and file.startswith(entry.path)


def deleted_path_problems(
    ledger: list[Entry], root: Path | str, *, git_cmd: Sequence[str] = ("git",)
) -> list[str]:
    """``house-deleted`` entries whose path is back in the tracked tree (card t_f19ab9cf).

    The counterpart of the marker check for the inverse class: upstream must not
    resurrect what the house deliberately deleted (GitHub Actions, after the fork moved
    its CI to Woodpecker). Tracked files are the right census — a clean merge re-adds
    files INTO the index, so ``git ls-files`` sees the resurrection the moment it is
    committed, with no dependency on the working tree being dirty. A git failure raises
    (fail closed): a guard that cannot look must not report a clean tree.
    """
    problems: list[str] = []
    for entry in ledger:
        if entry.status != HOUSE_DELETED:
            continue
        files = _git_lines([*git_cmd, "ls-files", "--", entry.path], root)
        if files:
            problems.append(
                f"{entry.path} is house-deleted [{entry.card}] but "
                f"{len(files)} file(s) are tracked under it again "
                f"(intent: {entry.intent}) — delete the resurrected files; "
                f"never annotate-and-ship a house-deleted path"
            )
    return problems


def intersect(ledger: list[Entry], files: list[str]) -> dict[str, list[Entry]]:
    """Ledger entries inside a set of touched paths, keyed by the touched file.

    A directory entry reports the files inside it; the intent is printed once per file so
    the reviewer sees WHAT is at risk before approving, not just "ledger paths touched".
    """
    hits: dict[str, list[Entry]] = {}
    for touched in files:
        for entry in ledger:
            if entry.covers(touched):
                hits.setdefault(touched, []).append(entry)
    return hits


def changed_files(
    root: Path | str, base: str, head: str, *, git_cmd: Sequence[str] = ("git",)
) -> list[str]:
    """Paths changed between two revisions (``base..head`` two-dot).

    Only honest when ``base`` is an ancestor of ``head``; otherwise the reversed
    commits that ``base`` carries appear as if ``head`` had made them. That is the
    wrong view for a PR verdict — see ``pr_changed_files``.
    """
    return _git_lines([*git_cmd, "diff", "--name-only", f"{base}..{head}"], root)


def pr_changed_files(
    root: Path | str, base: str, head: str, *, git_cmd: Sequence[str] = ("git",)
) -> list[str]:
    """Paths the PR ITSELF changed: ``base...head`` three-dot — since the merge base,
    exactly GitHub's own "Files changed" view (card t_327591bb).

    A parked PR keeps its merge-base with main while main moves on; two-dot
    ``base..head`` then reports main's newer commits reversed, and an untouched PR
    inherits main's ledger-path touches — the ratchet that parked PRs #180 #189 #206
    #237 #37. With merge-base semantics an additive merge fold (head contains main)
    passes by construction — the fold commit adds no files of its own — and only a
    head that rewrites a ledger path in its own diff still trips the annotation gate.
    """
    return _git_lines([*git_cmd, "diff", "--name-only", f"{base}...{head}"], root)


def _git_result(
    argv: list[str], root: Path | str, *, timeout: int = GIT_TIMEOUT_S
) -> subprocess.CompletedProcess[str]:
    """Run git and hand back the result. Raises LedgerError only when git could
    not run at all; the caller judges the return code."""
    try:
        return subprocess.run(
            argv, cwd=str(root), capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LedgerError(f"{argv[1]} failed: {exc}") from exc


def has_revision(root: Path | str, revision: str, *, git_cmd: Sequence[str] = ("git",)) -> bool:
    """Is ``revision`` resolvable to a commit object in this checkout?"""
    proc = _git_result([*git_cmd, "cat-file", "-e", f"{revision}^{{commit}}"], root)
    if proc.returncode == 0:
        return True
    if proc.returncode in (1, 128):  # the honest "not a valid object name" answers
        return False
    raise LedgerError(f"cat-file failed: {proc.stderr.strip()}")


def ensure_revision(
    root: Path | str, revision: str, *, remote: str = "origin",
    git_cmd: Sequence[str] = ("git",),
) -> None:
    """Make ``revision`` resolvable in this checkout, fetching it when absent.

    Why this exists (card t_97702c9c): the CI clone carries the PR ref plus its
    history and never main's newer tip, yet GitHub's PR record reports that tip
    as the base. Any ``git diff base...head`` then died ``fatal: Invalid revision
    range`` and the guard failed closed on clean PRs — every open PR went red at
    once when main merged (pipelines 480/481/482, PR #252 in 513/532). The base is
    fetchable: GitHub serves fetch-by-sha for commits reachable from a ref
    (``uploadpack.allowReachableSHA1InWant``), and hosts that refuse sha-want are
    covered by fetching main's ref, which carries the tip whenever GitHub has
    re-synced ``base.sha``. When neither route brings the object, raise: a
    measurement that cannot be made stays fail closed.
    """
    if has_revision(root, revision, git_cmd=git_cmd):
        return
    detail = ""
    for argv in (
        [*git_cmd, "fetch", "--no-tags", remote, revision],
        [*git_cmd, "fetch", "--no-tags", remote,
         "+refs/heads/main:refs/remotes/origin/main"],
    ):
        proc = _git_result(argv, root, timeout=GIT_FETCH_TIMEOUT_S)
        if has_revision(root, revision, git_cmd=git_cmd):
            return
        detail = proc.stderr.strip() or detail
    raise LedgerError(
        f"cannot resolve base {revision[:10]} in this clone: it is not part of the "
        f"PR branch history and `git fetch {remote} {revision[:10]}` did not bring "
        f"it ({detail or 'the fetch produced no error text'}). A branch behind "
        f"main is normal (the diff is judged from the merge base); a base that "
        f"cannot be fetched is not — check CI network/credentials, or update the "
        f"branch (gh pr update-branch) so the PR contains the base"
    )


def base_position_note(
    root: Path | str, base: str, head: str, *, git_cmd: Sequence[str] = ("git",)
) -> str:
    """Advisory one-liner when the PR branch does not contain ``base``.

    Never a verdict — it cannot change the exit code. ``pr_changed_files`` answers
    the ledger question from the merge base regardless, which is exactly GitHub's
    own "Files changed" view for the PR. The note exists because devs could not
    reproduce CI locally: their full clone has the base object, CI's single-ref
    clone did not (card t_97702c9c) — silence would hide that the branch is
    behind. Measurement trouble returns ``""``: an advisory line must never
    create a red.
    """
    proc = _git_result([*git_cmd, "merge-base", "--is-ancestor", base, head], root)
    if proc.returncode == 1:  # 0 = contained; 1 = resolved but not an ancestor; >1 = cannot say
        return (
            f"note: PR branch does not contain base {base[:10]} (behind main); "
            f"judging the PR's own changes since the merge base (GitHub's Files "
            f"changed view). Clear this with a branch update: gh pr update-branch"
        )
    return ""


def merge_side_files(
    root: Path | str, ref: str, *, git_cmd: Sequence[str] = ("git",), head: str = "HEAD"
) -> list[str]:
    """Files the merge of ``ref`` brings in: everything ``ref`` changed since the common
    ancestor (``head...ref`` three-dot).

    Deliberately a superset of the actual merged hunks: a file BOTH sides changed the
    same way counts as touched even though the merge resolves it to a no-op. Over-
    reporting only buys a review of a harmless merge; under-reporting is how a clean
    merge kills house intent silently — the exact failure this guard exists for. It is
    also the only view that survives a conflicted merge, where no merged tree exists to
    diff.
    """
    return _git_lines([*git_cmd, "diff", "--name-only", f"{head}...{ref}"], root)


def premerge_verdict(
    root: Path | str, ref: str, *, git_cmd: Sequence[str] = ("git",), head: str = "HEAD"
) -> tuple[bool, dict[str, list[Entry]], str]:
    """May ``ref`` merge into ``head`` without review? Only with ZERO ledger paths inside.

    Returns ``(ok, at_risk, note)`` and never raises: measurement trouble arrives as
    ok=False with the reason in ``note``. ``ok=True`` with no ledger at all — checkouts
    that never adopted it (upstream users, sandbox tests) keep the old behaviour; once
    the house adopted it, an unreadable ledger or git failure returns ok=False (fail
    closed — the merge is what ships unreviewed code).
    """
    try:
        ledger = load_ledger(root)
    except LedgerError as exc:
        return False, {}, f"{LEDGER_REL_PATH} unreadable: {exc} — refusing to merge blind"
    if ledger is None:
        return True, {}, f"no {LEDGER_REL_PATH} in this checkout — divergence guard inactive"
    try:
        files = merge_side_files(root, ref, git_cmd=git_cmd, head=head)
    except LedgerError as exc:
        return False, {}, f"cannot measure the merge against {ref}: {exc}"
    hits = intersect(ledger, files)
    return (not hits), hits, ""


def render_at_risk(hits: dict[str, list[Entry]]) -> list[str]:
    """Human-readable risk lines: every ledger path in the blast radius with its intent."""
    out: list[str] = []
    for file in sorted(hits):
        for entry in hits[file]:
            area = f" ({entry.area})" if entry.area else ""
            out.append(f"  - {file} [{entry.card}]{area}")
            out.append(f"      house intent: {entry.intent}")
    return out


def pr_allows(pr: dict, *, labels_key: str = "labels", body_key: str = "body",
              head_key: str = "head") -> bool:
    """Does a PR record carry the escape hatch? Label, body annotation, or sync branch."""
    labels = {str(item.get("name", "")) for item in pr.get(labels_key) or [] if isinstance(item, dict)}
    if ANNOTATION in labels:
        return True
    branch = str(((pr.get(head_key) or {}).get("ref")) if isinstance(pr.get(head_key), dict)
                 else pr.get(head_key) or "")
    if branch.startswith(UPSTREAM_SYNC_PREFIX):
        return True
    return bool(ANNOTATION_BODY_RE.search(pr.get(body_key) or ""))


def _git_lines(argv: list[str], root: Path | str) -> list[str]:
    try:
        proc = subprocess.run(argv, cwd=str(root), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LedgerError(f"{argv[1]} failed: {exc}") from exc
    if proc.returncode != 0:
        raise LedgerError(f"{' '.join(argv[1:3])} failed: {proc.stderr.strip()}")
    return [line for line in proc.stdout.splitlines() if line.strip()]
