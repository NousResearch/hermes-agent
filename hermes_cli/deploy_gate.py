# house: t_c5701324 — pre-merge deploy gate: no go verdict / no green CI at head = no merge
"""Pre-merge gate for the deployer seat (card t_c5701324, docs/ops/deploy-runbook.md).

The board hand-off (reviewer posts ``[<profile>] VERDICT: go`` then reassigns the card to
``ops``) makes the ops worker the merge authority. Before it touches the merge button it runs
this command, which refuses — in writing, with evidence — unless all four hold:

1. the card's latest verdict line, authored by the reviewer profile, is ``go``;
2. CI is green at the PR's CURRENT head commit — both GitHub CI sources are read
   and the worse wins: commit statuses (Woodpecker) AND Actions check-runs
   (Evan's standing rule: green CI on the PR's final head; a stale green does not
   survive a pushed fix; silence in both sources is never green);
3. the PR body carries a ``## Rollback`` section with concrete steps — or, for an irreversible
   data migration, the ``IRREVERSIBLE DATA MIGRATION`` marker plus the four labelled fields
   (data store, backup command, backup lands, restore command);
4. origin's base branch still sits INSIDE the reviewed branch: the gate fetches the PR's base
   branch in a checkout of the PR's repo (``--repo-dir``, default: the current directory) and
   requires the fetched tip to be an ANCESTOR of the PR head. Ancestor means the merge product
   equals the reviewed bytes (a branch that already folded current main passes); anything else
   means main moved since review and the merge would ship a product nobody reviewed — refuse
   with ``[gate] main drifted <base>..<tip> since review`` (card t_a4978d29, receipts
   hermes-reconciler#27 and ops-scripts#23). Pure ancestry, no overlap heuristic.

Usage (any machine that can reach GitHub and the board's sqlite file)::

    python -m hermes_cli.deploy_gate --repo elight/hermes-agent --pr 134 --task t_c5701324

Exit codes: ``0`` merge-go, ``2`` refused (do not merge; post the reasons on the card),
``3`` cannot decide (GitHub or board unreadable — treat exactly like a refusal, fail closed).

The command mutates nothing: it reads the board database through the same ``kanban_db`` seam
the board CLI uses, and GitHub over HTTPS. Every printed evidence line belongs in the card
comment, so the deploy is auditable after the fact.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from hermes_cli import pr_pipeline

EXIT_GO = 0
EXIT_REFUSED = 2
EXIT_UNDECIDED = 3

# A merge re-merges: if origin/<base> moved past the point the PR branch contains, GitHub
# merges a base+head product that nobody reviewed. Two review chains were voided this way
# (hermes-reconciler#27: 22 commits of main landed under a stale verdict; ops-scripts#23:
# 14 commits with zero file overlap — STILL an unreviewed product). The rule is therefore
# pure ancestry, never an overlap heuristic: overlap predicts conflict, not review status.
GIT_FETCH_TIMEOUT_S = 120
GIT_LOCAL_TIMEOUT_S = 30
# GitHub branch names accepted as a fetch refspec; anything else is a malformed payload.
_BASE_REF_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_HEAD_SHA_OK = re.compile(r"^[0-9a-fA-F]{7,40}$")


@dataclass
class Report:
    """Outcome of one gate run: a verdict plus the evidence/reasons to post on the card."""

    ok: bool
    undecided: bool
    reasons: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DriftVerdict:
    """One main-drift probe answer.

    ``main_tip`` is the freshly fetched tip of the PR's base branch;
    ``reviewed_base`` is ``merge-base(main_tip, pr_head)`` — the last main content the
    branch already contains, i.e. the base the reviewed bytes were reviewed against.
    """

    ancestor: bool
    main_tip: str
    reviewed_base: str


# house: t_a4978d29 — merge-time main-drift probe: refuse to merge a base+head product
# nobody reviewed (ledger row: hermes_cli/deploy_gate.py, .upstream/divergence.yaml)
class MainDriftProbe:
    """Read-only git probe for the main-drift rule.

    Mutates nothing beyond the checkout's refs under ``refs/gate/``: one ``git fetch``
    pulls the PR's base branch tip and the exact PR head (``refs/pull/<n>/head`` — the
    canonical GitHub spelling, which also carries forked heads), then local reads answer
    the ancestry. Every git runs with ``stdin=DEVNULL`` and a timeout, and any git that
    cannot run, or any fact it cannot establish, raises ``PipelineError`` so the gate
    lands on UNDECIDED (exit 3) — a drift check that skips on trouble gates nothing.

    ``run`` is the seam the offline tests script; production uses ``subprocess.run``.
    """

    def __init__(self, *, repo_dir: str = ".", run: Callable[..., Any] = subprocess.run) -> None:
        self._dir = repo_dir
        self._run = run

    def probe(self, *, repo: str, pr_number: int, base_ref: str, head: str) -> DriftVerdict:
        """Is the freshly fetched ``origin/<base_ref>`` tip an ancestor of ``head``?

        ``head`` is the sha GitHub just reported; if ``refs/pull/<n>/head`` disagrees,
        the branch moved mid-run and no read-based verdict about the reviewed head holds
        — that is ``PipelineError`` (cannot decide, rerun), never a guess.
        """
        if not base_ref or not _BASE_REF_OK.match(base_ref) or ".." in base_ref:
            raise pr_pipeline.PipelineError(
                f"PR base ref {base_ref!r} is not a usable branch name: cannot choose the "
                f"branch to compare {repo} against"
            )
        if not _HEAD_SHA_OK.match(head or ""):
            raise pr_pipeline.PipelineError(f"PR head {head!r} is not a commit sha")
        self._assert_checkout_of(repo)
        # _git raises PipelineError on any non-zero exit, so a failed fetch is
        # cannot-decide with git's own stderr in the reason — never a silent pass.
        self._git(
            "fetch", "--quiet", "origin",
            f"+refs/heads/{base_ref}:refs/gate/base",
            f"+refs/pull/{pr_number}/head:refs/gate/pr-head",
            timeout=GIT_FETCH_TIMEOUT_S,
        )
        main_tip = self._rev_parse("refs/gate/base")
        fetched_head = self._rev_parse("refs/gate/pr-head")
        if fetched_head.lower() != head.lower():
            raise pr_pipeline.PipelineError(
                f"PR head moved during the gate run: GitHub reported {head[:10]}, origin "
                f"has {fetched_head[:10]} at refs/pull/{pr_number}/head — rerun the gate "
                f"against the new head (CI must be green on the head that merges)"
            )
        ancestor = self._git("merge-base", "--is-ancestor", main_tip, fetched_head,
                             ok_rc=(0, 1))
        reviewed_base = self._git("merge-base", main_tip, fetched_head).stdout.strip()
        if not _HEAD_SHA_OK.match(reviewed_base):
            raise pr_pipeline.PipelineError(
                f"merge-base of {main_tip[:10]} and {fetched_head[:10]} answered "
                f"{reviewed_base!r}: unrelated histories cannot be merge-gated"
            )
        return DriftVerdict(
            ancestor=ancestor.returncode == 0, main_tip=main_tip, reviewed_base=reviewed_base
        )

    def _assert_checkout_of(self, repo: str) -> None:
        """The probe must run over a clone of the PR's repo — the wrong origin would
        judge the wrong main, and a wrong GO is the exact failure this gate exists to
        prevent. The URL comes from plumbing ``git config --get`` — the CONFIGURED value,
        immune to local ``url.<base>.insteadOf`` rewrites that ``git remote get-url``
        applies and reports back mangled (measured, card t_a4978d29 test scene). The slug
        is parsed by the same helper ``pr_pipeline.resolve_repo`` uses, so both answers
        speak ``owner/name``. All through the ``run`` seam: hermetic for offline tests."""
        proc = self._git("config", "--get", "remote.origin.url")
        slug = pr_pipeline._slug_from_url(proc.stdout or "")
        if slug is None:
            raise pr_pipeline.PipelineError(
                f"the checkout at {self._dir!r} has no GitHub origin to vouch for {repo} "
                f"(remote.origin.url {proc.stdout.strip()!r}) — run the gate from a "
                f"checkout of the PR's repo (--repo-dir)"
            )
        if slug.lower() != repo.lower():
            raise pr_pipeline.PipelineError(
                f"{self._dir!r} is a clone of {slug}, not {repo}: its origin's main is the "
                f"wrong main — run the gate from a checkout of the PR's repo (--repo-dir)"
            )

    def _rev_parse(self, ref: str) -> str:
        sha = self._git("rev-parse", "--verify", ref).stdout.strip()
        if not sha:
            raise pr_pipeline.PipelineError(f"git rev-parse --verify {ref} answered empty")
        return sha

    def _git(self, *args: str, timeout: float = GIT_LOCAL_TIMEOUT_S,
             ok_rc: tuple[int, ...] = (0,)) -> Any:
        proc: Any
        try:
            proc = self._run(
                ["git", "-C", self._dir, *args],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                stdin=subprocess.DEVNULL, timeout=timeout, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise pr_pipeline.PipelineError(
                f"git {args[0] if args else ''} failed to run in {self._dir!r}: {exc}"
            ) from exc
        if proc.returncode not in ok_rc:
            raise pr_pipeline.PipelineError(
                f"git {' '.join(args)} exited {proc.returncode} in {self._dir!r}: "
                f"{(proc.stderr or proc.stdout or '').strip()[:300]}"
            )
        return proc


def evaluate(
    *,
    repo: str,
    pr_number: int,
    task_id: str,
    profile: str,
    gh: Any,
    comments: Iterable[Any],
    drift: Any,
) -> Report:
    """Pure gate logic; ``gh`` is a ``pr_pipeline.GitHub`` (or test stand-in),
    ``comments`` the card's comments in ascending time order
    (``kanban_db.list_comments``), and ``drift`` a ``MainDriftProbe`` (or test stand-in)
    answering the merge-time main-drift rule — there is no default for ``drift`` on
    purpose: a gate that silently skips the drift probe would be the hole this closed."""
    report = Report(ok=False, undecided=False)
    verdict = pr_pipeline.verdict_from_comments(comments, profile)
    report.evidence.append(f"card {task_id}: latest {profile} verdict = {verdict!r}")
    if verdict is None:
        report.reasons.append(
            f"no `[...] VERDICT: go` line authored by `{profile}` on card {task_id}: the "
            f"reviewer hand-off has not happened, so there is nothing to deploy"
        )
    elif verdict != "go":
        report.reasons.append(
            f"the card's latest verdict is {verdict!r}, not go: the reviewer said stop"
        )

    try:
        pr = gh.pull_request(repo, pr_number)
    except pr_pipeline.PipelineError as exc:
        report.undecided = True
        report.reasons.append(f"cannot read PR {repo}#{pr_number}: {exc}")
        return report

    head = (pr.get("head") or {}).get("sha") or ""
    report.evidence.append(pr_pipeline.summarize_pull(pr))
    if pr.get("state") != "open":
        report.reasons.append(
            f"PR #{pr_number} is {pr.get('state')}, not open: the deployer merges open "
            f"reviewed PRs; if it already merged, deploy main directly per the runbook"
        )
    if not head:
        report.reasons.append(f"PR #{pr_number} carries no head sha: cannot verify CI or merge")
        return _finalize(report)

    try:
        ci_state, non_green, ci_sources = gh.ci_state_at_head(repo, head)
    except pr_pipeline.PipelineError as exc:
        report.undecided = True
        report.reasons.append(f"cannot read CI status at {head[:10]}: {exc}")
        return report
    report.evidence.append(
        f"CI at {head}: {ci_state}"
        + (f" [{'; '.join(ci_sources)}]" if ci_sources else "")
        + (f" (non-green: {', '.join(non_green)})" if non_green else "")
    )
    if ci_state != "success":
        report.reasons.append(
            f"CI is not green at the PR's final head {head[:10]} (state={ci_state}"
            + (f", non-green: {', '.join(non_green)})" if non_green else ")")
            + " — Evan's standing rule: never merge without green CI on the final head"
        )

    _check_main_drift(report, pr=pr, repo=repo, pr_number=pr_number, probe=drift)
    if report.undecided:
        return report

    report.reasons.extend(pr_pipeline.check_rollback_section(pr.get("body") or ""))
    return _finalize(report)


def _check_main_drift(report: Report, *, pr: dict, repo: str, pr_number: int,
                      probe: Any) -> None:
    """Append the merge-time main-drift verdict (rule 4; card t_a4978d29).

    Fresh ancestry of the fetched base tip to the PR head is the only pass condition:
    only then does GitHub's merge product equal the reviewed bytes. A probe that cannot
    answer marks the report undecided — the caller returns early — because a drift check
    that skips on trouble gates nothing, exactly the doctrine this whole gate exists.
    """
    base_ref = str((pr.get("base") or {}).get("ref") or "")
    head = str((pr.get("head") or {}).get("sha") or "")
    try:
        verdict = probe.probe(repo=repo, pr_number=pr_number, base_ref=base_ref, head=head)
    except pr_pipeline.PipelineError as exc:
        report.undecided = True
        report.reasons.append(f"cannot probe main drift for {repo}#{pr_number}: {exc}")
        return
    if verdict.ancestor:
        report.evidence.append(
            f"origin/{base_ref} tip {verdict.main_tip} is an ancestor of head {head}: "
            f"the merge product equals the reviewed bytes"
        )
        return
    report.evidence.append(
        f"main drifted {verdict.reviewed_base}..{verdict.main_tip} since review"
    )
    report.reasons.append(
        f"origin/{base_ref} moved {verdict.reviewed_base}..{verdict.main_tip} past the "
        f"reviewed base, so the merge product is a base+head re-merge nobody reviewed "
        f"(receipts: hermes-reconciler#27, ops-scripts#23): fold current origin/"
        f"{base_ref} into the branch, get CI green at the new head, and get a fresh "
        f"review — pure ancestry, an overlap between the ranges never rescues a stale base"
    )


def _finalize(report: Report) -> Report:
    report.ok = bool(not report.reasons and not report.undecided)
    return report


def _board_comments(board: str | None, task_id: str) -> list[Any]:
    """The card's comments via the board's own DB seam (ascending time order)."""
    from hermes_cli import kanban_db, kanban_db_connect  # late: keeps --help/tests DB-free

    with kanban_db_connect.connect_closing(board=board) as conn:
        return list(kanban_db.list_comments(conn, task_id))


def main(argv: list[str] | None = None, *, gh: Any = None,
         comments_fn: Callable[[str | None, str], Iterable[Any]] | None = None,
         drift_probe: Any = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hermes_cli.deploy_gate",
        description="Refuse a merge unless the card says go, CI is green at the PR head, the "
                    "PR body carries a concrete ## Rollback plan, and origin's base branch "
                    "is still an ancestor of the PR head (no unreviewed merge product).",
    )
    parser.add_argument("--repo", help="owner/name (default: resolve from CI env or origin)")
    parser.add_argument("--pr", type=int, required=True, help="pull request number to merge")
    parser.add_argument("--task", required=True, help="kanban card id carrying the go verdict")
    parser.add_argument("--board", help="kanban board slug (default: this profile's pinned board)")
    parser.add_argument("--repo-dir", default=".",
                        help="checkout of the PR's repo used to fetch origin and probe main "
                             "drift (default: the current directory — cd into the checkout)")
    parser.add_argument("--reviewer-profile", default="principal-engineer",
                        help="profile whose VERDICT lines count (default: principal-engineer)")
    args = parser.parse_args(argv)

    try:
        repo = pr_pipeline.resolve_repo(args.repo)
    except pr_pipeline.PipelineError as exc:
        print(f"[gate] UNDECIDED: {exc}")
        return EXIT_UNDECIDED

    github = gh if gh is not None else pr_pipeline.GitHub()
    read_comments = comments_fn if comments_fn is not None else _board_comments
    probe = drift_probe if drift_probe is not None else MainDriftProbe(repo_dir=args.repo_dir)
    try:
        comments = list(read_comments(args.board, args.task))
    except Exception as exc:  # health: allow BLE001 -- fail-closed seam: ANY board read failure must land on UNDECIDED (exit 3), never a traceback that an operator might read as "just rerun it"
        print(f"[gate] UNDECIDED: cannot read card {args.task} comments: {exc}")
        return EXIT_UNDECIDED

    report = evaluate(
        repo=repo, pr_number=args.pr, task_id=args.task,
        profile=args.reviewer_profile, gh=github, comments=comments, drift=probe,
    )
    for line in report.evidence:
        print(f"[gate] {line}")
    if report.undecided:
        for reason in report.reasons:
            print(f"[gate] cannot decide: {reason}")
        print("[gate] DO NOT MERGE (fail closed): make GitHub and the board readable, rerun.")
        return EXIT_UNDECIDED
    if not report.ok:
        for reason in report.reasons:
            print(f"[gate] refuse: {reason}")
        print("[gate] REFUSED: do not merge; post these reasons on the card.")
        return EXIT_REFUSED
    print(f"[gate] MERGE GO: {repo}#{args.pr} may be merged and deployed by ops; "
          f"post this run's evidence lines on card {args.task}.")
    return EXIT_GO


if __name__ == "__main__":
    sys.exit(main())
