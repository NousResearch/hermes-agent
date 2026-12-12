#!/usr/bin/env python3
"""Resolve which branch this build's diff must be judged against: the PR's base branch.

Card t_d1ee6fe9 (2026-12-08). The fast-lane gate used to always diff against ``main``.
Every fork-sync PR targets ``nmm`` (the branch that absorbs upstream), and against
``main`` its diff is the whole nmm-vs-main payload: the health ratchet reads all
fork-side payload as new code and fails PRs that are green on every nmm-based lane
(PR #205 pipeline 378; PR #202 pipelines 368/376). The fix is to judge a PR against
the branch it actually targets, and this script answers that question for the gate's
``check`` step, printing exactly one branch name on stdout.

Resolution order (first hit wins):

1. A real ``pull_request`` event carrying ``CI_TARGET_BRANCH``: the forge's own word,
   trusted directly. (Measured 2026-12-08: on this server EVERY build — including
   every PR head build — arrives as a ``manual`` event from the llmbox poller, so
   this leg is future-proofing for a webhook, not the live path.)
2. The open PR whose head commit is the commit under build, read through
   ``hermes_cli/pr_pipeline`` (the same lookup rollback-plan and divergence-guard
   already rely on). Its ``base.ref`` is the target — ``nmm`` for fork-sync PRs,
   ``main`` for everything else.
3. No PR at this commit (a push to main, a branch build with no PR): ``main`` — the
   fast-lane behavior from before this script existed.

A failed lookup falls back to ``main`` with a warning, NOT to a refusal. That is
deliberate and differs from rollback-plan's fail-closed rule: those gates decide
whether to SHIP, so "cannot decide" must mean "do not ship". This gate picks which
base to judge against; on a GitHub hiccup it reverts to the pre-existing behavior
(diff against main), which still judges every changed file — just with the older,
stricter-for-nmm-PRs base. A transient 403 can therefore never turn "judged" into
"ungated"; the failure mode it can produce is a false red on an nmm PR, never a
false green anywhere. (Pipelines 273/296/403 flakes: the shared box IP exhausts
GitHub's unauthenticated 60/h window — the gate step injects GH_TOKEN via
``from_secret`` for exactly that reason, and pr_pipeline still fails closed on it.)

Run locally: python scripts/ci_gate_target.py [--repo owner/name] [--sha SHA]
Exit: 0 always for decided outcomes (the verdict is stdout, one branch name);
a non-zero exit means the script itself broke, which fails the gate loudly.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The path bootstrap above must precede this import: scripts/ is not a package.
from hermes_cli import pr_pipeline

DEFAULT_BASE = "main"

# A base ref goes into a git refspec on a shell command line; a branch name from the
# API is not allowed to discover that. GitHub refnames that reach this script are the
# same-repo refs listed here; anything else falls back to main with a warning.
_SAFE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")


def _is_safe_ref(ref: str) -> bool:
    return bool(_SAFE_REF.fullmatch(ref)) and ".." not in ref and not ref.endswith(".lock")


def _pr_base_ref(pr: Mapping[str, Any], repo: str) -> str | None:
    """The base branch of one PR record, or None when it is untrustworthy for a refspec.

    Cross-repo PRs (base lives in a fork, not in ``origin``) return None: fetching
    ``refs/heads/<base>`` from this repo's origin would fetch an unrelated branch or
    nothing, and an unrelated base is exactly the empty-merge-base FATAL the gate
    refuses to guess about. Falling back to main is the honest answer there.
    """
    base = pr.get("base") or {}
    if ((base.get("repo") or {}).get("full_name") or "") != repo:
        return None
    ref = (base.get("ref") or "").strip()
    if not ref or not _is_safe_ref(ref):
        return None
    return ref


def resolve_target(*, env: Mapping[str, str], github: Any, repo: str, sha: str,
                   warn: Any) -> tuple[str, str]:
    """(base branch to judge against, human-readable reason). Never raises for a
    decided outcome: every lookup failure resolves to DEFAULT_BASE with a warning."""
    event = (env.get("CI_EVENT") or "").strip().lower()
    ci_target = (env.get("CI_TARGET_BRANCH") or "").strip()
    if event == "pull_request" and ci_target:
        if _is_safe_ref(ci_target):
            return ci_target, "CI_TARGET_BRANCH from the pull_request event"
        warn(f"CI_TARGET_BRANCH {ci_target!r} is not a safe ref; ignoring the event value")
    elif event != "pull_request" and ci_target:
        # Measured: manual/push builds carry CI_TARGET_BRANCH as the SOURCE branch
        # (or not at all) — never a PR target. Trusting it would judge a fork-sync
        # branch build against itself. It is ignored here; the PR lookup decides.
        warn(f"CI_TARGET_BRANCH {ci_target!r} seen on a {event or 'unknown'} event; "
             f"ignored — resolving the target through the PR lookup instead")

    try:
        pulls = github.open_prs_for_commit(repo, sha)
    except pr_pipeline.PipelineError as exc:
        warn(f"PR lookup failed ({exc}); falling back to {DEFAULT_BASE} — the pre-2026-12 "
             f"gate behavior. nmm-targeted PRs may read false-red until GitHub answers again")
        return DEFAULT_BASE, "PR lookup failed; fallback"

    bases: dict[int, str] = {}
    for pr in pulls:
        try:
            number = int(pr.get("number", 0))
        except (TypeError, ValueError):
            number = 0
        ref = _pr_base_ref(pr, repo)
        if ref is None:
            warn(f"PR #{pr.get('number')}: cross-repo or unsafe base ref; not usable as a "
                 f"diff base (falling back to {DEFAULT_BASE} if no other PR decides)")
            continue
        bases[number] = ref
    if not bases:
        return DEFAULT_BASE, "no open PR at this commit (or none with a usable base)"
    if len(set(bases.values())) > 1:
        number = min(bases)
        warn(f"head commit is open against several bases {sorted(set(bases.values()))}; "
             f"using the base of PR #{number} (lowest number, deterministic)")
        return bases[number], f"PR #{number} base (multi-target head)"
    number = min(bases)
    return bases[number], f"PR #{number} base branch"


def main(argv: list[str] | None = None, *, github: Any = None,
         env: Mapping[str, str] | None = None) -> int:
    env_map: Mapping[str, str] = os.environ if env is None else env
    parser = argparse.ArgumentParser(
        prog="ci_gate_target",
        description="Print the branch this build's diff must be judged against "
                    "(the PR's base branch; main when there is no PR).",
    )
    parser.add_argument("--repo", help="owner/name (default: CI_REPO or the origin remote)")
    parser.add_argument("--sha", help="commit under judgment (default: CI_COMMIT_SHA or HEAD)")
    args = parser.parse_args(argv)

    def warn(text: str) -> None:
        print(f"ci_gate_target: WARN: {text}", file=sys.stderr)

    gh = github if github is not None else pr_pipeline.GitHub(env=env_map)
    # resolve_repo/commit_sha may themselves fail (no origin URL, no git): they raise
    # PipelineError, which is a decidable fallback for a base CHOOSER — same rule as
    # the lookup failure above.
    try:
        repo = pr_pipeline.resolve_repo(args.repo, env=env_map, cwd=str(REPO_ROOT))
        sha = pr_pipeline.commit_sha(args.sha, env=env_map, cwd=str(REPO_ROOT))
    except pr_pipeline.PipelineError as exc:
        warn(f"cannot resolve repo/commit ({exc}); falling back to {DEFAULT_BASE}")
        print(DEFAULT_BASE)
        return 0

    target, reason = resolve_target(env=env_map, github=gh, repo=repo, sha=sha, warn=warn)
    print(f"ci_gate_target: {target} — {reason}", file=sys.stderr)
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
