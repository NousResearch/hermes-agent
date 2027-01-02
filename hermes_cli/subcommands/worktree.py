"""``hermes worktree`` subcommand parser."""

from __future__ import annotations


def build_worktree_parser(subparsers) -> None:
    """Attach the ``worktree`` subcommand to ``subparsers``."""
    worktree_parser = subparsers.add_parser(
        "worktree", help="Audit and reclaim accumulated git worktrees and merged branches",
        description="Audit, reclaim and restore the .worktrees/ trees Hermes sessions "
            "accumulate. Idle trees with uncommitted changes or unpushed commits are "
            "archived to refs/hermes/archive/<tree> before removal "
            "(worktrees.archive_dirty); `restore` brings one back. In-use trees are "
            "never touched. See: "
            "https://hermes-agent.nousresearch.com/docs/user-guide/git-worktrees")
    worktree_subparsers = worktree_parser.add_subparsers(dest="worktree_action")
    worktree_list = worktree_subparsers.add_parser(
        "list", aliases=["ls", "audit"],
        help="Classify every tree: age, size, verdict, reason (default action)")
    worktree_list.add_argument("--repo", help="Repo root (default: current repo)")
    worktree_list.add_argument(
        "--json", action="store_true",
        help="Machine-readable audit output (trees, external trees, branches)")
    worktree_list.add_argument(
        "--older-than", type=float, metavar="DAYS", dest="older_than",
        help="Treat reapable trees younger than DAYS as keep")
    worktree_prune = worktree_subparsers.add_parser(
        "prune", help="Remove safe trees and delete fully-merged local branches")
    worktree_prune.add_argument("--repo", help="Repo root (default: current repo)")
    worktree_prune.add_argument(
        "--json", action="store_true",
        help="Machine-readable result (actions taken/planned, preserved trees)")
    worktree_prune.add_argument(
        "--older-than", type=float, metavar="DAYS", dest="older_than",
        help="Only reap trees idle for at least DAYS days (safety gates still apply)")
    worktree_prune.add_argument(
        "--dry-run", action="store_true", help="Show the plan without changing anything")
    worktree_prune.add_argument(
        "--trees-only", action="store_true",
        help="Only remove worktrees; leave local branches alone")
    worktree_prune.add_argument(
        "--branches-only", action="store_true",
        help="Only delete merged local branches; leave worktrees alone")
    worktree_prune.add_argument(
        "--emergency", action="store_true",
        help="Disk full: in every repo with Hermes worktrees, delete reinstallable dependency "
             "folders (node_modules, .venv, caches) from idle trees, then prune trees (no --json)")

    worktree_restore = worktree_subparsers.add_parser(
        "restore", help="Recreate an archived worktree (tracked, staged and untracked files)")
    worktree_restore.add_argument("name", help="Archive name or tree name (see `hermes worktree list`)")
    worktree_restore.add_argument("--path", help="Restore here instead of the original path")
    worktree_restore.add_argument("--repo", help="Repo root (default: current repo)")

    worktree_land = worktree_subparsers.add_parser(
        "land", help="Merge finished branches one by one on a new branch, testing each combined result",
        description="Merge finished branches one at a time on a new hermes-land/<commit> branch and run --check "
            "after each. A branch that conflicts or turns the check red is taken out again and reported with the "
            "reason; the others go on. Your checkout, main and every remote stay untouched, and no branch is "
            "deleted. If a run is killed, the same command continues it. Exit code 0 means every branch is in.")
    worktree_land.add_argument("branches", nargs="*", metavar="BRANCH", help="Branches to land, in this order")
    worktree_land.add_argument(
        "--subagents", action="store_true",
        help="Land the finished worktree branches of this conversation's subagents (inside a Hermes chat)")
    worktree_land.add_argument(
        "--check", required=True, metavar="CMD",
        help="Shell command that must pass; it runs in a clean checkout outside the "
             "repository, so include the install step, e.g. 'npm ci && npm test'")
    worktree_land.add_argument("--base", default="HEAD", help="Start from this commit or branch (default: HEAD)")
    worktree_land.add_argument(
        "--check-timeout", type=float, default=1800, metavar="SECONDS", dest="check_timeout",
        help="A check running longer than this counts as red (default 1800)")
    worktree_land.add_argument("--json", action="store_true", help="Machine-readable report")
    worktree_land.add_argument("--repo", help="Checkout to read branches and HEAD from (default: current folder)")

    def _dispatch_worktree(_args):
        from hermes_cli.worktree_cmd import cmd_worktree

        # argparse aliases set dest to the literal typed string ("ls"/"audit").
        action = getattr(_args, "worktree_action", None)
        if action in ("ls", "audit"):
            _args.worktree_action = "list"
        return cmd_worktree(_args)

    worktree_parser.set_defaults(func=_dispatch_worktree)
