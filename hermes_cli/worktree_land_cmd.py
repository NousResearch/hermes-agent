"""``hermes worktree land``: which branches to land, and the report for a person or as JSON.

Design and mechanism: ``hermes_cli/worktree_land.py``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from typing import Any

from agent.i18n import t
from hermes_cli.worktree_land import Candidate, LandError, Lane, LeftOut, Report, land

_SHOWN_LINES = 15


def _subagent_branches(lane: Lane) -> tuple[list[Candidate], list[LeftOut]]:
    """This conversation's worktree children in this repository: what can be landed, and what cannot and why."""
    from agent.subagents.resumable import conversation_worktrees
    from gateway.session_context import get_session_env
    session_id = get_session_env("HERMES_SESSION_ID").strip()
    if not session_id:
        raise LandError("--subagents works inside a Hermes chat; elsewhere, name the branches "
                        "(`git branch --list 'hermes-subagent/*'`)")
    found, left = [], []
    for row in conversation_worktrees(session_id):
        tree: dict[str, Any] = row["worktree"]
        branch, sid = str(tree.get("branch") or ""), str(row.get("subagent_id") or "")
        if not branch or not _same_repository(lane, str(tree.get("repo_root") or "")):
            continue
        archive = str(tree.get("archive") or "").rsplit("/", 1)[-1]
        edits = (f"hermes worktree restore {archive}" if archive and tree.get("pruned") else str(tree.get("path") or "")
                 ) if tree.get("dirty") else ""
        if not row["finished"]:
            left.append(LeftOut(branch, "unfinished", subagent_id=sid, detail=str(row.get("outcome") or "")))
        elif tree.get("commits") or tree.get("inspection_failed"):
            if lane.commit_of(f"refs/heads/{branch}"):
                found.append(Candidate(branch, subagent_id=sid, uncommitted=edits))
            else:
                left.append(LeftOut(branch, "gone", subagent_id=sid))
        elif edits:
            left.append(LeftOut(branch, "uncommitted", subagent_id=sid, uncommitted=edits))
    if not found and not left:
        raise LandError("no subagent of this conversation left work in a worktree of this repository")
    return found, left


def _same_repository(lane: Lane, other: str) -> bool:
    if not os.path.isdir(other):
        return False
    common = lane.git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=other, ok=None).stdout.strip()
    return os.path.realpath(common) == os.path.realpath(lane.state_dir.parent)


def _tail(text: str) -> str:
    return "\n".join(f"      {line}" for line in text.splitlines()[-_SHOWN_LINES:])


def _print_report(report: Report) -> None:
    short = report.base_commit[:12]
    if report.status == "base_red":
        print(t("cli.worktree.land.base_red", base=report.base, commit=short, check=report.check))
        print(_tail(report.base_output))
        if report.folders_left_out:
            print(t("cli.worktree.land.folders_left_out", folders=", ".join(report.folders_left_out)))
        return
    total = len(report.landed) + len(report.left_out)
    if report.branch:
        print(t("cli.worktree.land.landed", count=len(report.landed), total=total, branch=report.branch,
                check=report.check))
    else:
        print(t("cli.worktree.land.up_to_date" if report.status == "up_to_date" else "cli.worktree.land.none"))
    for row in report.landed:
        print(f"  ✓ {row['branch']}")
        if row["uncommitted"]:
            print("      " + t("cli.worktree.land.uncommitted_note", where=row["uncommitted"]))
    for name in report.already_in:
        print(f"  = {name}: " + t("cli.worktree.land.already_in"))
    for left in report.left_out:
        owner = f" [{left.subagent_id}]" if left.subagent_id else ""
        print(f"  ✗ {left.branch}{owner}: " + _reason(left))
        if left.output:
            print(_tail(left.output))
        if left.uncommitted and left.kind != "uncommitted":
            print("      " + t("cli.worktree.land.uncommitted_note", where=left.uncommitted))
    if report.checks_run:
        print(t("cli.worktree.land.checks_run", count=report.checks_run))
    if report.checks_reused:
        print(t("cli.worktree.land.checks_reused", count=report.checks_reused))
    if report.branch:
        print(t("cli.worktree.land.take", branch=report.branch, base=short))


def _reason(left: LeftOut) -> str:
    kind = "conflict_git" if left.kind == "conflict" and not left.files else left.kind
    kind = "stale_conflict" if left.kind == "stale_base" and left.files else kind
    kind = "together_all" if left.kind == "together" and len(left.clashes_with) > 1 else kind
    return t(f"cli.worktree.land.{kind}", files=", ".join(left.files), others=", ".join(left.clashes_with) or "?",
             detail=left.detail, where=left.uncommitted)


def cmd_land(args) -> int:
    """Exit 0 when every branch is in, 1 otherwise."""
    def say(key: str, values: dict) -> None:
        if not args.json:
            text = "[{n}/{total}] {branch}".format(**values) if key == "trying" else t(
                f"cli.worktree.land.{key}_step", **values)
            print(text, file=sys.stderr, flush=True)

    try:
        if args.check_timeout <= 0 or not args.check.strip():
            raise LandError("--check needs a command and --check-timeout a positive number of seconds")
        if not args.branches and not args.subagents:
            raise LandError("name the branches to land, or pass --subagents")
        # Not *repo_root*, the main checkout: inside a linked worktree the base is that tree's own HEAD.
        lane = Lane(args.repo or os.getcwd(), args.check, args.check_timeout, say)
        branches, left = _subagent_branches(lane) if args.subagents else ([], [])
        named = {b.branch for b in branches}
        branches += [Candidate(name) for name in dict.fromkeys(args.branches) if name not in named]
        report = land(lane, args.base, branches, left)
    except LandError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}) if args.json else f"✗ {exc}")
        return 1
    if args.json:
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    else:
        _print_report(report)
    return 0 if report.status in ("landed", "up_to_date") else 1
