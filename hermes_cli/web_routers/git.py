"""Git dashboard routes — the remote half of the desktop coding rail + review pane.

The desktop runs these as Electron-local git; over a remote gateway that's the wrong
filesystem, so they are mirrored here with the same auth gate + path hardening as
/api/fs. Logic lives in ``hermes_cli.web_git``; these are thin executor-offloaded
wrappers (git/gh can block).
"""

import asyncio
import json
import logging
import os
import shutil
import time
import weakref
from functools import partial
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from hermes_cli import github_pr_preview as _github_pr_preview
from hermes_cli import web_git as _web_git
from hermes_cli._subprocess_compat import bounded_probe_run
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.web_deps import late
from hermes_cli.web_routers._common import config_scoped_to_thread
from hermes_cli.web_routers.files import _is_local_sensitive_path
from hermes_cli.web_server_files import _fs_path, _hosted_fs_path_allowed, _hosted_fs_read_guard
from hermes_cli.web_models import (
    GitBranchSwitchBody,
    GitCommitBody,
    GitFileBody,
    GitPrListBody,
    GitReviewWriteBody,
    GitWorktreeAddBody,
    GitWorktreeRemoveBody,
)

router = APIRouter()
_log = logging.getLogger(__name__)

# Late-bound so a test's monkeypatch on the owning module wins at call time.


async def _git_op(fn, *args):
    """Run a (blocking) git op off the event loop; map a failed mutation to 400, a worktree the
    disk has no room for to 507 (the client may retry with ``ignoreDiskSpace``)."""
    try:
        # The request's profile scope rides the hop: worktree_add reads that profile's config.
        return await asyncio.to_thread(fn, *args)
    except ConfigBackendUnavailable as exc:  # a SystemExit: no `except Exception` stops it
        raise HTTPException(status_code=503, detail=f"Hermes could not read its settings: {exc}") from None
    except _web_git.WorktreeLowDisk as exc:
        raise HTTPException(status_code=507, detail={
            "code": "worktree_low_disk",
            "message": f"{exc} Free some disk space, or create the worktree anyway.",
            **exc.shortfall.as_detail(),
        }) from None
    except _web_git.RepoProgramsFound as exc:
        raise HTTPException(status_code=409, detail={"code": "review_programs", "message": str(exc), **exc.found}) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc) or "git operation failed")


def _session_backend(session_id: Optional[str], profile: Optional[str]) -> str:
    """Where *session_id*'s commands run, from the session's own record: the terminal policy its gateway froze
    for it, in *profile*'s store, or the one its latest turn in this process was bound to. "" when neither is
    known. *profile*'s settings never answer for a session: they may have changed since."""
    if not session_id:
        return ""
    from hermes_cli.web_routers.sessions import _profile_store
    from terminal_backends.terminal_scope import known_terminal_backend
    from tui_gateway import server as in_process
    if (live := in_process._sessions.get(session_id)) is not None:
        return known_terminal_backend(live)
    try:
        with _profile_store(profile, read_only=True) as store:
            policy = store.bindings.receipt(session_id).policy
        return str(json.loads(policy["terminal_json"]).get("TERMINAL_ENV") or "").strip().lower()
    except Exception:  # health: allow BLE001 -- whatever hides the record, the answer is "not known"
        _log.debug("no terminal policy for session %s", session_id, exc_info=True)
        return ""


async def _review_write(fn, body: GitReviewWriteBody, *args, profile: Optional[str]):
    """:func:`_git_op` for a review-pane write (``hermes_cli.web_git.review_programs``)."""
    cwd = _git_path(body.path)

    def write():
        backend = _session_backend(body.session_id, body.session_profile or profile)
        return fn(cwd, *args, backend=backend, programs=body.programs)
    return await _git_op(write)


def _git_path(path: str) -> str:
    return str(_fs_path(path))


@router.get("/api/git/status")
async def git_status_route(path: str):
    return await _git_op(_web_git.repo_status, _git_path(path))


# Cached `gh auth status` for the desktop composer's GitHub suggestion pill. The gh-CLI
# skills are the GitHub integration (a hosted MCP needs a per-host OAuth app), so the pill
# offers `/github-auth`, only to users who aren't already authenticated.
_GH_AUTH_TTL_S = 300.0
_gh_auth_cache: Optional[tuple] = None  # (monotonic_ts, payload)
_gh_auth_probe_task: Optional[asyncio.Task] = None
_gh_auth_probe_started = 0.0  # monotonic start of _gh_auth_probe_task


def _probe_gh_auth() -> dict:
    gh = shutil.which("gh")
    if not gh:
        return {"available": False, "authenticated": False}
    try:
        # Exits 0 when at least one host is logged in; DEVNULL stdin guards against any prompt.
        proc = bounded_probe_run([gh, "auth", "status"], timeout=10)
        return {"available": True, "authenticated": bool(proc and proc.returncode == 0)}
    except Exception:
        return {"available": True, "authenticated": False}


def _clear_gh_auth_probe_task(completed_task: asyncio.Task) -> None:
    """Release a completed shared probe even if all requesters disconnected."""
    global _gh_auth_probe_task
    if _gh_auth_probe_task is completed_task:
        _gh_auth_probe_task = None


@router.get("/api/git/gh-auth")
async def gh_auth_status_route(refresh: bool = False):
    """``{"available", "authenticated"}`` for the `gh` CLI; cached 5 min
    (``refresh=true`` bypasses so the pill withdraws right after a login)."""
    global _gh_auth_cache, _gh_auth_probe_task, _gh_auth_probe_started
    asked = time.monotonic()
    if not refresh and _gh_auth_cache and asked - _gh_auth_cache[0] < _GH_AUTH_TTL_S:
        return _gh_auth_cache[1]
    while True:
        if _gh_auth_probe_task is None or _gh_auth_probe_task.done():
            _gh_auth_probe_task = asyncio.create_task(asyncio.to_thread(_probe_gh_auth))
            _gh_auth_probe_started = time.monotonic()
            _gh_auth_probe_task.add_done_callback(_clear_gh_auth_probe_task)
        probe_task, started = _gh_auth_probe_task, _gh_auth_probe_started
        # Shield the shared probe: disconnecting one requester must not cancel the
        # probe that other refreshes/cache misses are awaiting.
        payload = await asyncio.shield(probe_task)
        # A refresh must not accept a probe that started before it was asked for (it may predate
        # `gh auth login`, and its answer would then be cached for the full TTL): wait that one out,
        # then start or join the next. Still only one `gh` runs at a time.
        if not refresh or started >= asked:
            break
    _gh_auth_cache = (time.monotonic(), payload)
    return payload


# PR previews share the default executor with every other dashboard route, and a visible message
# can hold dozens of PR links. At most this many lookups hold a worker thread at once, so a slow
# or unreachable GitHub never starves the rest of the dashboard.
GITHUB_PR_MAX_CONCURRENT = 4
# One semaphore per event loop: an asyncio primitive is bound to the loop that first waits on it.
_github_pr_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _github_pr_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slots = _github_pr_slots.get(loop)
    if slots is None:
        slots = asyncio.Semaphore(GITHUB_PR_MAX_CONCURRENT)
        _github_pr_slots[loop] = slots
    return slots


@router.get("/api/git/github-pr")
async def github_pr_preview_route(
    owner: str = "", repo: str = "", number: str = "", profile: Optional[str] = None
):
    """Live state + hover-card metadata for a GitHub pull-request link in chat.

    Public and private repositories (the requesting profile's ``GH_TOKEN``/``GITHUB_TOKEN`` or the
    ``gh`` login), resolved inside that profile's home + secret scope; cached and coalesced per
    profile in ``hermes_cli.github_pr_preview``. 400 on a malformed reference, 404 when
    the PR does not exist or the credentials cannot see it, 429 when GitHub rate-limits or the
    preview budget is spent (with no earlier preview to answer from), 502 when GitHub cannot answer.
    """
    try:
        _github_pr_preview.validate_pr_ref(owner, repo, number)
        async with _github_pr_semaphore():
            return await config_scoped_to_thread(
                profile, lambda: _github_pr_preview.get_pr_preview(owner, repo, number)
            )
    except _github_pr_preview.PrPreviewError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


@router.get("/api/git/worktrees")
async def git_worktrees_route(path: str):
    return {"worktrees": await _git_op(_web_git.worktree_list, _git_path(path))}


@router.get("/api/git/branches")
async def git_branches_route(path: str):
    return {"branches": await _git_op(_web_git.branch_list, _git_path(path))}


@router.get("/api/git/base-branches")
async def git_base_branches_route(path: str):
    return {"branches": await _git_op(_web_git.base_branch_list, _git_path(path))}


@router.get("/api/git/review/list")
async def git_review_list_route(path: str, scope: str = "uncommitted", base: Optional[str] = None):
    return await _git_op(_web_git.review_list, _git_path(path), scope, base)


def _within(target: Path, root: Path) -> bool:
    return Path(os.path.normcase(target)).is_relative_to(os.path.normcase(root))


def _diff_target(file: str, cwd: str, request: Request) -> str:
    """A diff reads the file, so it follows the /api/fs read policy for credential paths and
    stays inside the repository holding ``cwd`` (``cwd`` itself off a repo). ``_fs_path``
    resolves symlinks, so an in-repo link to a file outside the repository is refused too, and a
    credential store relocated into the repository (``~/.ssh -> <repo>/keys``) is refused by where
    it resolves, not only by name."""
    target = _fs_path(file, cwd=cwd)
    _hosted_fs_read_guard(target, request)
    if _is_local_sensitive_path(target):
        raise HTTPException(status_code=403, detail="Access to sensitive files is not allowed")
    root = Path(_web_git.repo_root(cwd) or cwd).resolve()
    if not _within(target, root):
        raise HTTPException(status_code=403, detail="Path is outside the repository")
    return str(target)


@router.get("/api/git/review/diff")
async def git_review_diff_route(
    path: str, file: str, request: Request,
    scope: str = "uncommitted", base: Optional[str] = None, staged: bool = False
):
    cwd = _git_path(path)
    target = await asyncio.to_thread(_diff_target, file, cwd, request)
    return {"diff": await _git_op(_web_git.review_diff, cwd, target, scope, base, staged)}


@router.get("/api/git/file-diff")
async def git_file_diff_route(path: str, file: str, request: Request):
    cwd = _git_path(path)
    target = await asyncio.to_thread(_diff_target, file, cwd, request)
    return {"diff": await _git_op(_web_git.file_diff_vs_head, cwd, target)}


@router.get("/api/git/review/commit-context")
async def git_commit_context_route(path: str, request: Request):
    cwd = _git_path(path)
    root = _hosted_fs_read_guard(Path(cwd), request)
    allowed = partial(_hosted_fs_path_allowed, root) if root is not None else None
    return await _git_op(_web_git.review_commit_context, cwd, allowed)


@router.get("/api/git/review/rev-parse")
async def git_rev_parse_route(path: str, ref: Optional[str] = None):
    return {"sha": await _git_op(_web_git.review_rev_parse, _git_path(path), ref)}


@router.get("/api/git/review/ship-info")
async def git_ship_info_route(path: str):
    return await _git_op(_web_git.review_ship_info, _git_path(path))


@router.post("/api/git/review/pr-list")
async def git_pr_list_route(body: GitPrListBody):
    return await _git_op(_web_git.review_pr_list, _git_path(body.path), body.branches, body.numbers)


@router.post("/api/git/review/stage")
async def git_stage_route(body: GitFileBody, profile: Optional[str] = None):
    return await _review_write(_web_git.review_stage, body, body.file, profile=profile)


@router.post("/api/git/review/unstage")
async def git_unstage_route(body: GitFileBody, profile: Optional[str] = None):
    return await _review_write(_web_git.review_unstage, body, body.file, profile=profile)


@router.post("/api/git/review/revert")
async def git_revert_route(body: GitFileBody, profile: Optional[str] = None):
    return await _review_write(_web_git.review_revert, body, body.file, profile=profile)


@router.post("/api/git/review/commit")
async def git_commit_route(body: GitCommitBody, profile: Optional[str] = None):
    return await _review_write(_web_git.review_commit, body, body.message, body.push, profile=profile)


@router.post("/api/git/review/push")
async def git_push_route(body: GitReviewWriteBody, profile: Optional[str] = None):
    return await _review_write(_web_git.review_push, body, profile=profile)


@router.post("/api/git/review/create-pr")
async def git_create_pr_route(body: GitReviewWriteBody, profile: Optional[str] = None):
    return await _review_write(_web_git.review_create_pr, body, profile=profile)


@router.post("/api/git/worktree/add")
async def git_worktree_add_route(body: GitWorktreeAddBody):
    options = {
        key: value
        for key, value in body.model_dump(
            include={"name", "branch", "base", "existingBranch", "ignoreDiskSpace"}).items()
        if value
    }
    return await _git_op(_web_git.worktree_add, _git_path(body.path), options)


@router.post("/api/git/worktree/remove")
async def git_worktree_remove_route(body: GitWorktreeRemoveBody):
    return await _git_op(
        _web_git.worktree_remove, _git_path(body.path), _git_path(body.worktreePath), body.force
    )


@router.post("/api/git/branch/switch")
async def git_branch_switch_route(body: GitBranchSwitchBody):
    return await _git_op(_web_git.branch_switch, _git_path(body.path), body.branch)
