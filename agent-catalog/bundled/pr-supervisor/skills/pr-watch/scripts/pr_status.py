"""Read a local worktree and a bounded page of open PRs. Never change either."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


FIELDS = (
    "number,url,title,headRefName,headRefOid,baseRefName,updatedAt,"
    "isDraft,reviewDecision,mergeable,statusCheckRollup"
)


def run(args, path):
    """Only return stdout on success. CLI errors can contain private URLs."""
    try:
        result = subprocess.run(
            args,
            cwd=path,
            env={**os.environ, "GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{args[0]} timed out after 30 seconds") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{args[0]} exited with status {exc.returncode}") from exc
    except OSError as exc:
        raise RuntimeError(
            f"could not start {args[0]}; check installation and path"
        ) from exc
    return result.stdout


def snapshot(path, repo, limit):
    report = {
        "repo": repo,
        "local": None,
        "pulls": None,
        "possibly_truncated": None,
        "errors": [],
    }
    try:
        # Avoid index refresh writes, filesystem monitors and recursive submodule checks.
        status = run(
            [
                "git",
                "--no-optional-locks",
                "-c",
                "core.fsmonitor=false",
                "status",
                "--porcelain=v1",
                "--branch",
                "--ignore-submodules=all",
                "--untracked-files=normal",
            ],
            path,
        )
        branch, *changes = (
            status.decode("utf-8", errors="replace").rstrip("\n").split("\n")
        )
        if not branch.startswith("## "):
            raise RuntimeError("git did not return a branch status")
        report["local"] = {
            "branch_status": branch.removeprefix("## "),
            "change_entries": len(changes),
        }
    except RuntimeError as exc:
        report["errors"].append(str(exc))
    try:
        output = run(
            [
                "gh",
                "pr",
                "list",
                "--repo",
                repo,
                "--state",
                "open",
                "--limit",
                str(limit),
                "--json",
                FIELDS,
            ],
            path,
        )
        pulls = json.loads(output)
        if not isinstance(pulls, list) or any(not isinstance(p, dict) for p in pulls):
            raise ValueError
        report["pulls"] = pulls
        report["possibly_truncated"] = len(pulls) >= limit
    except RuntimeError as exc:
        report["errors"].append(str(exc))
    except ValueError:
        report["errors"].append("gh did not return a valid PR list")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path", type=Path, default=Path.cwd(), help="trusted worktree"
    )
    parser.add_argument(
        "--repo", required=True, help="GitHub base repository: OWNER/REPO"
    )
    parser.add_argument(
        "--limit", type=int, default=50, help="open PRs to request (1 to 100)"
    )
    args = parser.parse_args()
    if not args.path.is_dir():
        parser.error("--path must be an existing directory")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", args.repo):
        parser.error("--repo must be OWNER/REPO")
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100")
    report = snapshot(args.path, args.repo, args.limit)
    print(json.dumps(report, indent=2))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
