# house: t_04714e3c — CI step failing PRs that touch ledger paths without acknowledging it
"""Gate: a PR over divergence-ledger paths must carry the ``upstream-touched`` annotation.

Card t_04714e3c (Evan's ruling 2026-12-06). Upstream merges into elight main arrive as
``hermes update``'s merge; the ledger (``.upstream/divergence.yaml``) marks the regions
where the house is deliberately better than upstream. This step decides, mechanically:

* a PR touching a ledger path must carry the ``upstream-touched`` label or a body
  annotation line (or come from an ``upstream-sync/`` branch) — else FAIL, printing each
  at-risk path WITH its ledger intent line, so the reviewer reads WHY before approving;
* drift either way fails: a ``# house:`` marker with no ledger entry, or a ledger entry
  whose marker disappeared (both mean the guard no longer describes the tree);
* a ``house-deleted`` ledger entry whose path is tracked again fails the build, naming
  the path, card, file count, and intent (card t_f19ab9cf: the fork deleted GitHub
  Actions; a merge that resurrects them must die here, not in review);
* ``--pre-merge REF`` answers the updater's question — may REF merge unreviewed? Exit 0
  yes, exit 3 no (a distinct code so the updater never confuses "no" with "broken").

Verdicts read the live PR through ``hermes_cli/pr_pipeline``; a failed lookup FAILS the
step (fail closed — same rule as the rollback-plan gate, pipelines 273/296 taught us
that a gate skipping on network trouble gates nothing). No PR (a push/manual build of a
commit with no open PR) still gets the drift check: markers must match the ledger on
main too. Stdlib only: the step runs before any venv is guaranteed.

Usage::

    python scripts/check_upstream_divergence.py [--ci] [--repo owner/name] [--pr N]
    python scripts/check_upstream_divergence.py --pre-merge upstream/main [--dry-run]
    python scripts/check_upstream_divergence.py --drift | --list

Exit codes: 0 pass (or pre-merge OK), 1 fail, 3 pre-merge blocked by ledger paths.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hermes_cli import pr_pipeline
from hermes_cli import upstream_divergence as ud


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="divergence-ledger CI guard (t_04714e3c)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ci", action="store_true", help="gate the current PR (default)")
    mode.add_argument("--drift", action="store_true", help="only check markers vs ledger")
    mode.add_argument("--list", action="store_true", help="print the ledger and exit")
    mode.add_argument("--pre-merge", metavar="REF",
                      help="may REF merge into HEAD without review? 0 yes / 3 no / 1 broken")
    parser.add_argument("--dry-run", action="store_true",
                        help="with --pre-merge: print the at-risk paths, never merge (merging "
                             "is never this script's job — the updater reads the verdict)")
    parser.add_argument("--repo-dir", default=None, help="checkout root (default: this script's repo)")
    parser.add_argument("--repo", default=None, help="owner/name (default: CI_REPO/origin)")
    parser.add_argument("--pr", type=int, default=None, help="PR number (default: CI env/sha)")
    parser.add_argument("--sha", default=None, help="commit to map to a PR (default: CI_COMMIT_SHA/HEAD)")
    args = parser.parse_args(argv)
    root = Path(args.repo_dir).resolve() if args.repo_dir else REPO_ROOT

    if args.pre_merge:
        return _premerge(root, args)
    try:
        ledger = ud.load_ledger(root)
    except ud.LedgerError as exc:
        print(f"✗ divergence ledger unreadable: {exc}")
        return 1
    if ledger is None:
        print(f"no {ud.LEDGER_REL_PATH} here — divergence guard inactive")
        return 0
    if args.list:
        for entry in ledger:
            print(f"{entry.path} [{entry.card}] {entry.area}: {entry.intent}")
        return 0
    problems = ud.drift_problems(ledger, ud.scan_markers(root))
    if problems:
        print("✗ divergence ledger and code markers disagree:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    try:
        deleted = ud.deleted_path_problems(ledger, root)
    except ud.LedgerError as exc:
        print(f"✗ deleted-path guard cannot run: {exc}")
        return 1
    if deleted:
        print("✗ house-deleted paths are back in the tracked tree:")
        for problem in deleted:
            print(f"  - {problem}")
        return 1
    if args.drift:
        print(f"✓ drift: {len(ledger)} ledger entries, all marked or house-deleted-clean")
        return 0
    return _ci(root, args, ledger)


def _premerge(root: Path, args: argparse.Namespace) -> int:
    """The updater's pre-merge question, printed for a human dry run too (acceptance)."""
    ok, hits, note = ud.premerge_verdict(root, args.pre_merge)
    if note:
        print(f"divergence guard: {note}")
    if ok:
        print(f"✓ auto-merge allowed: merging {args.pre_merge} touches zero ledger paths")
        return 0
    print(f"✗ merge of {args.pre_merge} needs review — {len(hits)} ledger path(s) in the blast radius:")
    for line in ud.render_at_risk(hits):
        print(line)
    if args.dry_run:
        print("(dry run: nothing merged; a merge here must become an upstream-sync/ PR)")
    return 3


def _ci(root: Path, args: argparse.Namespace, ledger: list[ud.Entry]) -> int:
    """Gate the current PR: blast radius against the ledger, annotation, risk printout."""
    try:
        repo = pr_pipeline.resolve_repo(args.repo, cwd=str(root))
        sha = pr_pipeline.commit_sha(args.sha, cwd=str(root))
        pr = _find_pr(root, repo, args.pr, sha)
    except pr_pipeline.PipelineError as exc:
        print(f"✗ cannot decide the divergence gate: {exc}")
        return 1
    if pr is None:
        print("✓ divergence guard: commit has no open pull request (drift checked, nothing gated)")
        return 0
    number = int(pr["number"])
    base_sha = str((pr.get("base") or {}).get("sha") or "")
    if not base_sha:
        print("✗ divergence gate: PR record carries no base sha — cannot measure the diff")
        return 1
    # The CI clone has the PR ref and its history, not main's newer tip (card
    # t_97702c9c): fetch the base first, or every behind-main branch dies at the
    # diff with `Invalid revision range` before this gate states a verdict.
    try:
        ud.ensure_revision(root, base_sha)
    except ud.LedgerError as exc:
        print(f"✗ divergence gate: {exc}")
        return 1
    note = ud.base_position_note(root, base_sha, sha)
    if note:
        print(note)
    try:
        touched = ud.pr_changed_files(root, base_sha, sha)
    except ud.LedgerError as exc:
        print(f"✗ divergence gate: cannot diff the PR against its merge base: {exc}")
        return 1
    hits = ud.intersect(ledger, touched)
    if not hits:
        print(f"✓ divergence guard: PR #{number} touches zero ledger paths ({len(touched)} files reviewed)")
        return 0
    print(f"divergence ledger: {len(hits)} path(s) in PR #{number}'s blast radius:")
    for line in ud.render_at_risk(hits):
        print(line)
    if ud.pr_allows(pr):
        print(f"✓ annotated '{ud.ANNOTATION}': reviewer has been shown what is at risk")
        return 0
    print(f"✗ a PR over ledger paths must acknowledge upstream exposure: add the "
          f"'{ud.ANNOTATION}' label, an '{ud.ANNOTATION}' line to the PR body, or merge "
          f"through a '{ud.UPSTREAM_SYNC_PREFIX}...' branch")
    return 1


def _find_pr(root: Path, repo: str, pr_number: int | None, sha: str) -> dict | None:
    """Full PR record (body + labels + base), found by number or by the commit it heads.

    ``open_prs_for_commit`` already returns full ``pulls/{n}`` objects — labels and body
    included, which are exactly the fields this gate decides on. A lookup that fails
    raises (PipelineError): fail closed, like every other ship gate.
    """
    gh = pr_pipeline.GitHub()
    if pr_number is not None:
        return gh.pull_request(repo, pr_number)
    env_pr = os.environ.get("CI_PULL_REQUEST", "").strip()
    if env_pr.isdigit():
        return gh.pull_request(repo, int(env_pr))
    prs = gh.open_prs_for_commit(repo, sha)
    return max(prs, key=lambda pr: int(pr["number"])) if prs else None


if __name__ == "__main__":
    sys.exit(main())
