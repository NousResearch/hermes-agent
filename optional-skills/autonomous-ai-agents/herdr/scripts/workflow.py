"""Route a Herdr task plan to local coding CLIs and review isolated changes."""

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys

from coordinate import Herdr, HerdrError, public_row, validate_name, validate_text

# Cursor and Grok may draw from the same subscription. Never treat them as
# independent quota pools. Each fallback is another local CLI, never an API.
ROUTES = {
    "implement": ("claude", "grok", "codex", "agy"),
    "parallel": ("grok", "claude", "codex", "agy"),
    "review": ("codex", "claude", "agy", "grok"),
    "research": ("agy", "codex", "claude", "grok"),
}
EDIT = {"implement", "parallel"}
LIMIT = re.compile(
    r"(?:you(?:'ve| have)? (?:hit|reached) (?:your |the )?(?:[\w-]+ ){0,3}(?:usage|session|rate|weekly|daily) limit"
    r"|(?:usage|session|rate|weekly|daily) limit (?:reached|exceeded|exhausted)"
    r"|(?:insufficient_quota|resource_exhausted|quota exceeded|out of (?:usage|credits)))\b", re.IGNORECASE
)


def git(cwd, *args):
    result = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True,
                            text=True, check=False, timeout=90, stdin=subprocess.DEVNULL)
    if result.returncode:
        raise ValueError(f"git {args[0]} failed. Check the local repository.")
    return result.stdout.strip()


def route(role, unavailable, explicit=None):
    for kind in ([explicit] if explicit else ROUTES[role]):
        pool = "grok" if kind == "cursor" else kind
        if pool in unavailable:
            continue
        if kind == "grok" and not explicit and not shutil.which("grok"):
            kind = "cursor"
        if shutil.which("cursor-agent" if kind == "cursor" else kind):
            return kind
    raise ValueError(f"No available local CLI for {explicit or role}")


def plan(items, unavailable):
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty JSON array")
    jobs = []
    for item in items:
        if not isinstance(item, dict) or set(item) - {"role", "cwd", "prompt", "kind"}:
            raise ValueError("Use role, cwd, prompt and optionally kind")
        role = validate_name(item.get("role"))
        if role not in ROUTES:
            raise ValueError(f"Unknown role {role}")
        kind = validate_name(item["kind"]) if "kind" in item else None
        if kind and kind not in (*ROUTES[role], "cursor"):
            raise ValueError("Only local subscription CLIs are eligible")
        cwd = Path(validate_text(item.get("cwd"), "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise ValueError("Each cwd must be an existing absolute directory")
        job = dict(role=role, kind=route(role, unavailable, kind),
                   cwd=str(cwd.resolve()), prompt=validate_text(item.get("prompt"), "prompt"))
        if role in EDIT:
            root = Path(git(cwd, "rev-parse", "--show-toplevel"))
            job.update(repo=str(root), base=git(root, "rev-parse", "--verify", "HEAD"),
                       source_dirty=bool(git(root, "status", "--porcelain")))
        jobs.append(job)
    return jobs


def prepare(job, name):
    job["name"] = validate_name(name)
    if job["role"] in EDIT:
        repo = Path(job["repo"])
        branch = f"herdr/{name}"
        path = repo.parent / f"{repo.name}-worktrees" / name
        subdir = Path(job["cwd"]).relative_to(repo.resolve())
        git(repo, "worktree", "add", "-b", branch, str(path), job["base"])
        job.update(branch=branch, worktree=str(path), cwd=str(path / subdir))
        if not Path(job["cwd"]).is_dir():
            raise ValueError(f"Directory absent at committed base. Worktree retained on {branch}")


def request(job):
    mode = ("Edit only this worktree. Leave changes uncommitted. Test and report edits and remaining work."
            if job["role"] in EDIT else "Read-only. Do not edit files. Cite sources or file and line evidence.")
    return dict(name=job["name"], kind=job["kind"], cwd=job["cwd"],
                read_only=job["role"] not in EDIT,
                prompt=f"{mode} Do not delegate, push, deploy, purchase credits or enable paid fallback.\n{job['prompt']}")


def assess(job, row):
    job["result"] = public_row(row)
    # A transcript can include quoted error messages. Never let it launch another
    # worker by itself or cause automatic replay of a possibly delivered prompt.
    if LIMIT.search("\n".join(row.get("output", "").splitlines()[-14:])):
        job["state"] = "check_quota"
    elif row.get("status") == "blocked" or row.get("wait_status") == "blocked":
        job["state"] = "blocked"
    elif (row.get("error") or row.get("inspection_error") or row.get("delivery") != "settled"
          or row.get("status") not in ("idle", "done") or not row.get("output", "").strip()):
        job["state"] = "inspect"
    else:
        job["state"] = "settled"


def dispatch(client, jobs):
    for job in jobs:
        job["state"] = "pending"
    rows = client.run([request(job) for job in jobs])
    for job, row in zip(jobs, rows):
        assess(job, row)


def execute(client, jobs, unavailable):
    client.agents()  # fail before allocating worktrees if the named session is offline
    prefix = "h" + secrets.token_hex(4)
    for i, job in enumerate(jobs):
        prepare(job, f"{prefix}-{i+1}")
    dispatch(client, jobs)
    reviews = []
    for job in jobs:
        if job["state"] == "check_quota":
            pool = "grok" if job["kind"] == "cursor" else job["kind"]
            try:
                job["suggested_kind"] = route(job["role"], unavailable | {pool})
            except ValueError:
                pass
        if "worktree" not in job or job["state"] != "settled":
            continue
        tree, base = job["worktree"], job["base"]
        job["changes"] = git(tree, "status", "--short")
        if not job["changes"] and git(tree, "rev-parse", "HEAD") == base:
            job["state"] = "no_changes"
            continue
        try:
            reviewer = route("review", unavailable | {job["kind"]})
        except ValueError:
            job["state"] = "needs_reviewer"
            continue
        job["review"] = dict(name=job["name"] + "-review", role="review", kind=reviewer, cwd=tree,
                             prompt=f"Review all changes since {base}, including untracked files. "
                                    "Report actionable issues, test gaps and a verdict. Original scope follows.\n"
                                    + job["prompt"])
        reviews.append(job["review"])
    if reviews:
        dispatch(client, reviews)


def public_job(job):
    # Whitelist fields, including nested reviews, for previews, failures and runs.
    info = {k: job[k] for k in ("name", "role", "kind", "branch", "base", "source_dirty",
                                 "state", "result", "suggested_kind") if k in job}
    if "worktree" in job:
        info["worktree_name"] = Path(job["worktree"]).name
    if "review" in job:
        info["review"] = public_job(job["review"])
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--session", default="hermes-dev")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--skip", choices=["claude", "codex", "grok", "agy"], action="append", default=[])
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 3600:
        parser.error("Timeout must be 1–3600 seconds")
    report = {"session": args.session, "preview": args.preview}
    try:
        if any(os.getenv(k) for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")):
            raise ValueError("Clear Git directory/index overrides before scheduling worktrees")
        client = Herdr(args.session, args.timeout, 120)
        unavailable = set(args.skip)
        jobs = plan(json.loads(args.plan.read_text(encoding="utf-8")), unavailable)
        report["jobs"] = jobs
        if not args.preview:
            execute(client, jobs, unavailable)
    except (OSError, subprocess.TimeoutExpired):
        report["error"] = "Local file or Git operation failed. Inspect before retrying."
    except (ValueError, HerdrError) as exc:
        report["error"] = str(exc)
    if "jobs" in report:
        report["jobs"] = [public_job(job) for job in jobs]
    print(json.dumps(report, ensure_ascii=False))
    if "error" in report:
        return 1
    return int(not args.preview and any(job["state"] != "settled" or
                                       job.get("review", {}).get("state", "settled") != "settled"
                                       for job in jobs))


if __name__ == "__main__":
    sys.exit(main())
