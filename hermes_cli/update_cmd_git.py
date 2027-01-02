"""Git plumbing for ``hermes update``: fork/upstream sync, trampoline-git detection, lockfile/EOL churn cleanup, orphan rescue refs, parked-branch assessment, fetch-failure classification.

Split out of ``update_cmd.py``, which re-imports every name so ``hermes_cli.update_cmd.<name>``
still resolves/monkeypatches. Origin helpers are imported lazily per function (no cycle;
test patches on ``update_cmd`` stay effective).
"""

import logging
import os
import shlex
from contextlib import nullcontext, suppress
import subprocess
import sys
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from typing import NoReturn, Optional

from hermes_cli._subprocess_compat import NO_LAZY_FETCH_ENV, noninteractive_git_env, windows_hide_flags
from hermes_cli.git_credentials import is_rate_limited, retry_git_with_credentials
from hermes_cli.update_cmd_common import _record_stop

logger = logging.getLogger("hermes_cli.update_cmd")  # log-record parity with the origin module

_ORPHAN_RESCUE_REFS_TO_KEEP = 10
_ORPHAN_RESCUE_REF_MAX_AGE_DAYS = 30

# creationflags is folded in here so every ``**_GIT_TEXT_KW`` spawn (rev-parse label,
# fork-bomb probe, EOL churn normalization) hides its console under the console-less
# desktop backend (#117781).
_GIT_TEXT_KW = dict(capture_output=True, text=True, encoding="utf-8", errors="replace",
                   creationflags=windows_hide_flags())
_BAR = "=" * 68
_UPSTREAM_ADD_CMD = "git remote add upstream https://github.com/NousResearch/hermes-agent.git"


def _git_ok(git_cmd, args, cwd, **kw) -> bool:
    """True when ``_git_run`` exits 0; any exception counts as failure."""
    return _git_stdout(git_cmd, args, cwd, **kw) is not None


def _git_run(git_cmd, args, cwd=None, *, check=False, env=None):
    """Run ``git_cmd + args`` and return the CompletedProcess.

    The updater's git runner: capture all output and decode as UTF-8 regardless of the
    Windows ANSI code page (#52649). ``check=True`` raises on non-zero exit. The spawn
    always hides its console window (#117781). ``env`` replaces the child's environment.
    """
    from hermes_cli.update_custody import run_git

    # THE custody policy (R2): stash push / reset --hard keep the update's lock fd, fetch does not.
    return run_git(
        git_cmd, list(args),
        cwd=cwd,
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        check=check,
        creationflags=windows_hide_flags(),
        env=env,
    )


def _git_fetch(git_cmd, args, remote: str, cwd=None):
    """The fetch ``git_cmd + args`` from ``remote`` via ``_git_run(network=True)``. GitHub
    rate-limits anonymous git by IP (HTTP 429) and git only offers a stored credential after a
    401, so a throttled fetch is retried with the user's own GitHub credential (#105857),
    through the same runner."""
    from hermes_cli.update_cmd import _git_run, _no_prompt_git_kwargs
    result = _git_run(git_cmd, args, cwd=cwd, network=True)
    if result.returncode == 0 or not is_rate_limited(result.stderr):
        return result
    url = _git_run(git_cmd, ["remote", "get-url", remote], cwd=cwd).stdout.strip()
    return retry_git_with_credentials(
        git_cmd + args, url, result, env=_no_prompt_git_kwargs()["env"], retry_on_rate_limit=True,
        run=lambda _argv, env, **_kw: _git_run(git_cmd, args, cwd=cwd, network=True, env=env))


def _git_stdout(git_cmd, args, cwd, **kw) -> Optional[str]:
    """Stripped stdout of a successful ``_git_run``; ``None`` on non-zero exit or any exception."""
    from hermes_cli.update_cmd import _git_run
    with suppress(Exception):
        result = _git_run(git_cmd, args, cwd, **kw)
        if result.returncode == 0:
            return result.stdout.strip()
    return None


def _prune_orphan_rescue_refs(
    git_cmd, cwd, branch, keep=_ORPHAN_RESCUE_REFS_TO_KEEP, max_age_days=_ORPHAN_RESCUE_REF_MAX_AGE_DAYS
) -> None:
    """Expire old rescue refs (``refs/hermes-update-backups/<kind>-<branch>-<ts>-<sha>``).

    ``<kind>`` is ``orphan`` (no common ancestor), ``diverged`` (local commits on the target
    branch) or ``detached`` (commits made on a detached HEAD the update moved off). All are written
    before the update moves HEAD and all pin objects, so they expire on the same terms; each kind
    keeps its own ``keep`` newest.

    Each ref pins a possibly multi-GB snapshot against ``git gc``, so a repeatedly corrupted install would
    grow ``.git`` unbounded. Keep the ``keep`` newest AND drop any older than ``max_age_days`` by the
    ``YYYYMMDD-HHMMSS`` stamp (unparseable names left alone); names sort chronologically so
    ``for-each-ref`` order is creation order. Best-effort, never blocks.

    A rescue ref pins every object reachable from that commit against ``git gc`` — and in the incident shape
    those objects include a full working-tree snapshot (the autostash orphan commit), which can be multi-GB
    when the tree holds large stray files. See #87694.
    """
    from hermes_cli.update_cmd_git import _git_run
    with suppress(OSError):
        stale: set[str] = set()
        for kind in ("orphan", "diverged", "detached"):
            prefix = f"refs/hermes-update-backups/{kind}-{branch}-"
            list_result = _git_run(
                git_cmd, ["for-each-ref", "--format=%(refname)", "--sort=refname", f"{prefix}*"], cwd)
            if list_result.returncode != 0:
                continue
            refs = [line.strip() for line in list_result.stdout.splitlines() if line.strip()]
            stale |= set(refs[:-keep] if keep > 0 else refs)
            if max_age_days > 0:
                cutoff = datetime.now(UTC) - timedelta(days=max_age_days)
                for ref in refs:
                    with suppress(ValueError):
                        stamp = datetime.strptime(ref[len(prefix):][:15], "%Y%m%d-%H%M%S")
                        if stamp.replace(tzinfo=UTC) < cutoff:
                            stale.add(ref)
        for ref in sorted(stale):
            _git_run(git_cmd, ["update-ref", "-d", ref], cwd)


def _park_detached_head(git_cmd, cwd, branch) -> None:
    """Keep commits made on a detached HEAD reachable before the update moves HEAD off it.

    Such commits belong to no branch: once HEAD moves, only the expiring reflog still reaches them,
    and nothing in the output would name them. When HEAD is detached at a commit no ref contains
    (the autostash's ``refs/stash`` does not count: it is dropped after the update), write
    ``refs/hermes-update-backups/detached-<branch>-<ts>-<sha12>`` (the divergence rescue refs'
    scheme and expiry) and name it. When that write fails, refuse (``sys.exit(1)``) rather than
    orphan the work. Attached HEADs and already-reachable commits are left alone.
    """
    from hermes_cli.update_cmd import _git_run
    if _git_run(git_cmd, ["symbolic-ref", "-q", "HEAD"], cwd).returncode == 0:
        return  # on a branch
    head = _git_run(git_cmd, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"], cwd)
    sha = (head.stdout or "").strip()
    if head.returncode != 0 or not sha:
        return
    contains = _git_run(git_cmd, ["for-each-ref", "--contains", sha, "--format=%(refname)"], cwd)
    holders = [r for r in (contains.stdout or "").split() if r != "refs/stash"]
    if contains.returncode == 0 and holders:
        return  # already reachable from a branch, tag, remote or backup ref
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    rescue_ref = f"refs/hermes-update-backups/detached-{branch}-{stamp}-{sha[:12]}"
    if _git_run(git_cmd, ["update-ref", rescue_ref, sha], cwd).returncode != 0:
        print(f"✗ HEAD is detached at {sha[:12]}, which no branch or tag contains, and backing it up "
              f"to {rescue_ref} failed.")
        print(f"  Update stopped so those commits are not orphaned. Keep them with: "
              f"git -C {cwd} branch <name> {sha[:12]}")
        _record_stop("detached_head")
        sys.exit(1)
    count = (_git_run(git_cmd, ["rev-list", "--count", sha, "--not", "--branches", "--tags", "--remotes"],
                      cwd).stdout or "").strip()
    print(f"  ⚠ {count or 'Some'} commit(s) made on the detached HEAD are on no branch — backed up to "
          f"{rescue_ref} before moving HEAD. This backup expires after {_ORPHAN_RESCUE_REF_MAX_AGE_DAYS} days.")
    print(f"    List them with: git log {rescue_ref} --not --branches --tags --remotes")
    _prune_orphan_rescue_refs(git_cmd, cwd, branch)


def _branch_head_label(git_cmd=None, cwd=None) -> str | None:
    """``"<branch> @ <short-sha>"`` for the checkout (``detached`` when not on a branch), or None. Never raises.

    Appended to summary lines so a checkout parked on a stale branch is visible."""
    from hermes_cli.update_cmd import _m
    from hermes_cli.update_custody import run_git
    try:
        cmd = list(git_cmd) if git_cmd else ["git"]
        root = cwd if cwd is not None else _m().PROJECT_ROOT

        def _rev_parse(*args):
            return run_git(cmd, ["rev-parse", *args], cwd=root, **_GIT_TEXT_KW)

        branch, sha = _rev_parse("--abbrev-ref", "HEAD"), _rev_parse("--short", "HEAD")
        branch_name, sha_text = branch.stdout.strip(), sha.stdout.strip()
        if branch.returncode != 0 or sha.returncode != 0 or not sha_text or not branch_name:
            return None
        return f"{'detached' if branch_name == 'HEAD' else branch_name} @ {sha_text}"
    except Exception:
        return None


def _branch_head_suffix(git_cmd=None, cwd=None) -> str:
    """`` [<branch> @ <sha>]`` suffix for summary lines ("" when unknown)."""
    label = _branch_head_label(git_cmd, cwd)
    return f" [{label}]" if label else ""


def _assess_parked_branch_switch(git_cmd: list[str], cwd: Path, current_branch: str, target_branch: str) -> tuple[bool, str]:
    """Decide whether a parked feature branch may be auto-switched back to the update target.

    - (True, "") — tree clean and every parked commit is in ``origin/<target>`` (no ``git cherry +``).
    - (True, "unmerged:<n>") — tree clean but commits not in target; switching is safe (checkout keeps
      committed work) but caller must print a LOUD notice. Non-interactive callers (desktop, gateway
      /update, cron) can't resolve a skip, so a clean checkout must reach target.
    - (False, "disabled"|"dirty"|"unverifiable") — caller must NOT touch the branch. Dirty is the
      genuinely unsafe case: uncommitted work riding an autostash across branches.
    A config read failure must not disable the safety checks: fall through with the default."""
    from hermes_cli.update_cmd_git import _git_run
    try:
        from hermes_cli.config import load_config
        _update_cfg = (load_config() or {}).get("updates", {})
        if isinstance(_update_cfg, dict) and not bool(_update_cfg.get("auto_switch_parked_branch", True)):
            return False, "disabled"
    except Exception as exc:
        logger.debug("Could not read updates.auto_switch_parked_branch: %s", exc)
    status = _git_run(git_cmd, ["status", "--porcelain"], cwd)
    if status.returncode != 0:
        return False, "unverifiable"
    if status.stdout.strip():
        return False, "dirty"
    # Count parked-only commits from the commit graph first: rev-list needs no trees,
    # so a treeless (tree:0) partial clone answers from local objects. `git cherry`'s
    # patch-id walk needs upstream-side trees and lazy-fetches them in many promisor
    # batches; one failed batch failed the whole verification and skipped a clean
    # checkout (#124767).
    ahead = _git_run(git_cmd, ["rev-list", "--count", f"origin/{target_branch}..HEAD"], cwd)
    if ahead.returncode != 0 or not ahead.stdout.strip().isdigit():
        return False, "unverifiable"
    ahead_count = int(ahead.stdout.strip())
    if ahead_count == 0:
        return True, ""
    # Git before 2.44 ignores GIT_NO_LAZY_FETCH, so on a partial clone cherry still lazy-fetches
    # without bound (git 2.43 on WSL hung here, #124767). Its patch-ids need blobs a partial clone
    # keeps on the remote, so it rarely refines anything there: settle for the commit count.
    promisor = _git_run(git_cmd, ["config", "--get-regexp", r"^(remote\..*\.promisor|extensions\.partialclone)$"], cwd)
    if any(line.split()[-1].lower() != "false" for line in promisor.stdout.splitlines()):
        return True, f"unmerged:{ahead_count}"
    # The patch-id refinement must never fetch: on a tree:0 clone `git cherry` lazy-fetches
    # a tree batch per commit and, with nothing bounding it, one such walk wrote 332 packs /
    # 180 GiB over 7 h on Windows (#131444). With lazy fetch off a missing object fails the
    # command fast and the commit count below stands in.
    cherry = _git_run(git_cmd, ["cherry", f"origin/{target_branch}"], cwd,
                      env={**noninteractive_git_env(), **NO_LAZY_FETCH_ENV})
    if cherry.returncode != 0:
        # Patch-equivalence only refines the count for rebase/squash-merged branches;
        # a partial clone whose lazy fetch failed must not block a clean checkout,
        # so degrade to the conservative commit count instead of "unverifiable".
        return True, f"unmerged:{ahead_count}"
    unmerged = [line for line in cherry.stdout.splitlines() if line.startswith("+")]
    return True, f"unmerged:{len(unmerged)}" if unmerged else ""


_PARKED_SKIP_WHY = {
    "dirty": "the working tree has uncommitted changes",
    "disabled": "updates.auto_switch_parked_branch is set to false in config.yaml",
}


def _print_parked_branch_skip_warning(git_cmd: list[str], cwd: Path, current_branch: str, target_branch: str, reason: str) -> None:
    """LOUD block: why the update was skipped on a parked branch, behind-count, fix commands."""
    behind = None
    with suppress(Exception):
        behind_text = _git_stdout(git_cmd, ["rev-list", f"HEAD..origin/{target_branch}", "--count"], cwd)
        if behind_text:
            behind = int(behind_text)
    why = _PARKED_SKIP_WHY.get(reason, f"the branch state could not be verified against origin/{target_branch}")
    print(f"\n{_BAR}\n⚠ CODE UPDATE SKIPPED — checkout is parked on '{current_branch}'")
    print(f"  Not auto-switching to {target_branch}: {why}.")
    if behind is not None and behind > 0:
        print(f"  This checkout is {behind} commit(s) BEHIND origin/{target_branch} — the code you are running is stale.")
    print(
        f"\n  To resolve, inspect the branch and switch back yourself:\n"
        f"    git -C {cwd} status\n"
        f"    git -C {cwd} checkout {target_branch} && hermes update\n"
        f"  (commit or stash your work on the branch first if you want to keep it)\n{_BAR}"
    )


def _print_parked_branch_kept_notice(current_branch: str, target_branch: str, unmerged_count: str) -> None:
    """LOUD notice when a clean parked branch with unmerged commits is auto-switched.

    Non-interactive callers can't resolve a skip, so we proceed — but the unmerged work
    (still safe on its branch) must be impossible to miss."""
    print(
        f"\n{_BAR}\n"
        f"⚠ Checkout was parked on '{current_branch}' with "
        f"{unmerged_count} commit(s) not merged into origin/{target_branch}.\n"
        f"  Switching to {target_branch} so the update can proceed — your "
        f"commit(s) are safe on '{current_branch}'.\n\n"
        f"  To pick the work back up later:\n    git checkout {current_branch}\n{_BAR}"
    )


OFFICIAL_REPO_URLS = {
    "https://github.com/NousResearch/hermes-agent.git",
    "git@github.com:NousResearch/hermes-agent.git",
    "https://github.com/NousResearch/hermes-agent",
    "git@github.com:NousResearch/hermes-agent",
}
OFFICIAL_REPO_URL = "https://github.com/NousResearch/hermes-agent.git"
SKIP_UPSTREAM_PROMPT_FILE = ".skip_upstream_prompt"


def _get_origin_url(git_cmd: list[str], cwd: Path) -> Optional[str]:
    """Get the URL of the origin remote, or None if not set."""
    return _git_stdout(git_cmd, ["remote", "get-url", "origin"], cwd)


def _is_fork(origin_url: Optional[str]) -> bool:
    """Check if the origin remote points to a fork (not the official repo)."""
    if not origin_url:
        return False
    from hermes_cli.source_releases import OFFICIAL_REPOSITORY, github_repository

    # A token-bearing https origin (`https://user:token@github.com/NousResearch/hermes-agent`) is official.
    repository = github_repository(origin_url)
    if repository:
        return repository.lower() != OFFICIAL_REPOSITORY.lower()

    def _norm(url: str) -> str:
        url = url.rstrip("/")
        return url.removesuffix(".git")

    return _norm(origin_url) not in {_norm(official) for official in OFFICIAL_REPO_URLS}


def _has_upstream_remote(git_cmd: list[str], cwd: Path) -> bool:
    """Check if an 'upstream' remote already exists."""
    return _git_ok(git_cmd, ["remote", "get-url", "upstream"], cwd)


def _add_upstream_remote(git_cmd: list[str], cwd: Path) -> bool:
    """Add the official repo as the 'upstream' remote. Returns True on success."""
    return _git_ok(git_cmd, ["remote", "add", "upstream", OFFICIAL_REPO_URL], cwd)


def _count_commits_between(git_cmd: list[str], cwd: Path, base: str, head: str) -> int:
    """Count commits on `head` that are not on `base`. Returns -1 on error."""
    with suppress(Exception):
        count = _git_stdout(git_cmd, ["rev-list", "--count", f"{base}..{head}"], cwd)
        if count is not None:
            return int(count)
    return -1


def _should_skip_upstream_prompt() -> bool:
    """Check if user previously declined to add upstream."""
    from hermes_constants import get_hermes_home
    return (get_hermes_home() / SKIP_UPSTREAM_PROMPT_FILE).exists()


def _mark_skip_upstream_prompt():
    """Create marker file to skip future upstream prompts."""
    with suppress(Exception):
        from hermes_constants import get_hermes_home
        (get_hermes_home() / SKIP_UPSTREAM_PROMPT_FILE).touch()


def _sync_fork_with_upstream(git_cmd: list[str], cwd: Path) -> bool:
    """Push updated main to origin (sync fork); True on success."""
    return _git_ok(git_cmd, ["push", "origin", "main", "--force-with-lease"], cwd, network=True)


def _offer_upstream_remote(git_cmd: list[str], cwd: Path, *, assume_yes: bool, input_fn) -> bool:
    """Prompt to add ``upstream`` and add it; False when the user declined, the run is non-interactive, or add failed.

    ``--yes`` means "don't block", not "mutate my remotes", so a non-interactive skip is NOT persisted."""
    from hermes_cli.update_cmd import _add_upstream_remote, _mark_skip_upstream_prompt
    print(
        "\nℹ Your fork is not tracking the official Hermes repository.\n"
        "  This means you may miss updates from NousResearch/hermes-agent.\n"
    )
    if assume_yes or (input_fn is None and not (sys.stdin.isatty() and sys.stdout.isatty())):
        print(f"  Skipping upstream setup (non-interactive run).\n  Add it later with: {_UPSTREAM_ADD_CMD}")
        return False
    if input_fn is not None:
        response = input_fn("Add official repo as 'upstream' remote? [y/N]", "n").strip().lower()
    else:
        try:
            response = input("Add official repo as 'upstream' remote? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt, UnicodeDecodeError):
            print()
            response = "n"
    if response not in {"", "y", "yes"}:
        print(f"  Skipped. Run '{_UPSTREAM_ADD_CMD}' to add later.")
        _mark_skip_upstream_prompt()
        return False
    print("→ Adding upstream remote...")
    if not _add_upstream_remote(git_cmd, cwd):
        print("  ✗ Failed to add upstream remote. Skipping upstream sync.")
        return False
    print("  ✓ Added upstream: https://github.com/NousResearch/hermes-agent.git")
    return True


def _git_error_suffix(cp) -> str:
    detail = (cp.stderr or cp.stdout or "").strip()
    return f": {detail.splitlines()[0]}" if detail else f" (exit {cp.returncode})"


def _restore_or_park_autostash(git_cmd, auto_stash_ref, gw_input_fn, _windows_gateway_resume) -> None:
    if auto_stash_ref is None:
        return
    from hermes_cli.update_cmd import _clear_pending_autostash, _m, _moves_for
    root = _m().PROJECT_ROOT
    # Only restore onto a clean tracked tree: _apply_stash_step calls reset --hard on conflict.
    if _git_stdout(git_cmd, ["status", "--porcelain", "--untracked-files=no"], root) == "":
        _m()._restore_stashed_changes(
            git_cmd, root, auto_stash_ref, prompt_user=False,
            input_fn=gw_input_fn, checkout_move=_moves_for(_windows_gateway_resume))
    else:
        _park_autostash(auto_stash_ref, _clear_pending_autostash)


def _local_landing_refusal(
    git_cmd, root, local: str, pinned: str, *, branch: str | None = None,
) -> tuple[str, subprocess.CompletedProcess[str] | None]:
    """Return ``(local_to_checkout, refusal)`` before arming a CP0 switch to *branch*.

    Refuses unverifiable merge config or any distinct *local* commit that fails compatibility,
    except when *local* is proven strictly behind a verified *pinned* commit ID with
    ``incompatible_saved_state``: then returns ``(pinned, None)`` so CP0 checks out *pinned*
    detached without modifying the shared local branch ref or checking out the stale commit.
    """
    if branch and (local or pinned) and (config_err := _unverifiable_merge_config(git_cmd, root, branch)):
        from hermes_cli.update_state_compat import STATE_COMPAT_UNVERIFIED_STOP
        return local, subprocess.CompletedProcess([STATE_COMPAT_UNVERIFIED_STOP], 1, "", config_err)
    if not local or local == pinned:
        return local, None
    from hermes_cli._early_recovery import is_object_id
    from hermes_cli.update_state_compat import STATE_COMPAT_UNVERIFIED_STOP, state_compat_refusal_for_git_ref
    try:
        refused = state_compat_refusal_for_git_ref(git_cmd, root, local)
    except (subprocess.SubprocessError, OSError) as exc:
        return local, subprocess.CompletedProcess(
            [STATE_COMPAT_UNVERIFIED_STOP], 1, "",
            f"✗ Refusing branch switch: could not verify saved-state compatibility of {local[:12]}: {exc}")
    if not refused:
        return local, None
    stop, reason = refused
    if stop == "incompatible_saved_state" and is_object_id(pinned):
        try:
            behind = _git_run(git_cmd, ["merge-base", "--is-ancestor", local, pinned], root)
        except (subprocess.SubprocessError, OSError):
            behind = None
        if behind is not None and behind.returncode == 0:
            return pinned, None
    return local, subprocess.CompletedProcess([stop], 1, "", reason)


def _settle_switch_failure(root: Path, pre) -> bool:
    """Settle a failed CP0 checkout; disarm obligations when whole, else owe restore to *pre*."""
    from hermes_cli import update_cmd_commit as _commit
    if _commit.settle_failed_tree_move(root):
        _commit.disarm_commit_obligations()
        return True
    _commit.owe_restore_of(root, pre)
    return False


def _preserved_detached_head(git_cmd, root: Path, target: str) -> str | None:
    """Return detached ``HEAD`` OID when it already contains *target* and passes saved-state compatibility."""
    from hermes_cli._early_recovery import is_object_id
    from hermes_cli.update_cmd import _git_run as _cmd_git_run
    from hermes_cli.update_state_compat import state_compat_refusal_for_git_ref
    try:
        if _cmd_git_run(git_cmd, ["symbolic-ref", "-q", "HEAD"], root).returncode != 1:
            return None
        resolved = _cmd_git_run(git_cmd, ["rev-parse", "-q", "--verify", "HEAD^{commit}"], root)
        head = (resolved.stdout or "").strip() if resolved.returncode == 0 else ""
        if not is_object_id(head):
            return None
        if _cmd_git_run(git_cmd, ["merge-base", "--is-ancestor", target, head], root).returncode != 0:
            return None
        if state_compat_refusal_for_git_ref(git_cmd, root, head) is not None:
            return None
    except (subprocess.SubprocessError, OSError):
        return None
    return head


def _run_branch_switch_attempts(
    git_cmd, root: Path, branch: str, local: str, local_target: str, pinned: str, *, pre, stash,
) -> subprocess.CompletedProcess[str]:
    """Run CP0 branch-switch attempts under the interrupted-pull marker and armed obligations."""
    from hermes_cli import update_cmd_commit as _commit
    from hermes_cli._early_recovery import interrupted_pull_marker, is_object_id
    from hermes_cli.update_cmd import _ARM_REFUSED, _REF_MOVED, _git_run as _cmd_git_run, _landed_off_target
    # Existing incompatible-behind local branch: keep the verified target detached rather than
    # advancing a shared branch ref after a non-atomic worktree check or falling back to checkout -B.
    detach_target = bool(local and local_target != local)
    if detach_target:
        if not is_object_id(local_target):
            return subprocess.CompletedProcess(
                _REF_MOVED, 1, "", f"refusing to check out '{branch}' detached without a verified commit ID")
        if preserved := _preserved_detached_head(git_cmd, root, local_target):
            print(
                f"  ℹ Local '{branch}' ({local[:10]}) is behind and incompatible with saved state; "
                f"kept checkout detached at {preserved[:10]} without modifying '{branch}'.")
            return subprocess.CompletedProcess([], 0, "", "")
        attempts = [(["checkout", "--detach", "--no-guess", local_target], local_target)]
    else:
        attempts = [
            (["checkout", "--no-guess", branch], local_target),
            (["checkout", "-B", branch, pinned or f"origin/{branch}"], pinned),
        ]
    result = None
    for args, target in attempts:
        if not target:
            if args is attempts[0][0]:
                continue  # no local branch: only the -B form can land on it
            _commit.disarm_commit_obligations()  # an earlier attempt's arm, its move settled
            return _cmd_git_run(git_cmd, args)  # unresolvable: git fails before touching the tree
        # Owe what this attempt lands on: a stop before CP1 must be dischargeable at *target*
        # (CP1 retargets the obligation before its own move).
        if refused := _commit.arm_commit_point(git_cmd, root, target, pre=pre, target=target, stash=stash):
            return subprocess.CompletedProcess(_ARM_REFUSED, 1, "", refused)
        try:
            result = _cmd_git_run(git_cmd, args)
        except KeyboardInterrupt:
            raise
        except BaseException:
            _settle_switch_failure(root, pre)
            raise
        if result.returncode == 0 and (landed := _landed_off_target(git_cmd, target, merged=False)) is not None:
            # The branch moved between its resolution and the checkout: the tree is whole at a commit
            # the debt does not name. Settled like a failed move: the debt follows the landed HEAD.
            print(f"  ✗ The branch moved to {landed[:10]} after {target[:10]} was selected.")
            _settle_switch_failure(root, pre)
            return subprocess.CompletedProcess(_REF_MOVED, 1, result.stdout, (
                f"'{branch}' moved to {landed[:10]} during the switch; re-run `hermes update`"))
        if result.returncode == 0:
            interrupted_pull_marker(root).unlink(missing_ok=True)  # git exited 0: whole at *target*
            if detach_target:
                print(
                    f"  ℹ Local '{branch}' ({local[:10]}) is behind and incompatible with saved state; "
                    f"kept checkout detached at {target[:10]} without modifying '{branch}'.")
            return result
        if not _settle_switch_failure(root, pre):
            return result  # torn and unrestorable now: the marker stays for the next launch
    # Back at *pre*: handed back at the run's start commit, else re-owed for the HEAD it is on.
    _commit.disarm_commit_obligations()
    assert result is not None
    return result


def _prospective_merge_tree(
    git_cmd, root, pre_pull_sha: str, target_sha: str, compat_paths: tuple[str, ...],
) -> tuple[str | None, str | None]:
    """Return ``(tree_oid, None)`` to inspect, ``(None, None)`` on fast-forward/same SHA, or ``(None, error)``."""
    from hermes_cli._early_recovery import is_object_id
    if pre_pull_sha == target_sha:
        return None, None
    try:
        ancestry = _git_run(git_cmd, ["merge-base", "--is-ancestor", pre_pull_sha, target_sha], root)
    except (subprocess.SubprocessError, OSError) as exc:
        return None, f"✗ Refusing in-place merge: could not verify ancestry: {exc}"
    if ancestry.returncode == 0:
        return None, None  # pure fast-forward to target_sha (already checked)
    if ancestry.returncode != 1:
        return None, f"✗ Refusing in-place merge: could not verify ancestry{_git_error_suffix(ancestry)}"
    try:
        merged = _git_run(
            git_cmd,
            ["merge-tree", "--write-tree", "-z", "--name-only", "--no-messages", pre_pull_sha, target_sha],
            root,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return None, f"✗ Refusing in-place merge: could not compute merge tree: {exc}"
    if merged.returncode not in (0, 1):
        return None, f"✗ Refusing in-place merge: could not compute merge tree{_git_error_suffix(merged)}"
    tree, *rest = (merged.stdout or "").split("\0")
    tree = tree.strip()
    if merged.returncode == 1:
        conflicted = set(filter(None, rest))
        if not conflicted or any(
            c == p or p.startswith(f"{c}/") or c.startswith(f"{p}/") for c in conflicted for p in compat_paths
        ):
            return None, "✗ Refusing in-place merge: merge conflicts affect saved-state compatibility declarations."
    if not is_object_id(tree):
        return None, "✗ Refusing in-place merge: git merge-tree returned no valid tree object."
    return tree, None


_SAFE_MERGE_OPTIONS = frozenset({"", "--ff", "--ff-only", "--no-ff"})


def _unverifiable_merge_config(git_cmd, root, cur_branch: str | None) -> str | None:
    """Return an error when git config can change the tree a ``git merge`` lands on."""
    if cur_branch is None:
        return "✗ Refusing merge: could not determine the current branch for merge configuration checks."
    checks: tuple[tuple[str, frozenset[str]], ...] = (("pull.twohead", frozenset({""})),)
    if cur_branch:
        checks = ((f"branch.{cur_branch}.mergeOptions", _SAFE_MERGE_OPTIONS), *checks)
    for key, allowed in checks:
        try:
            cfg = _git_run(git_cmd, ["config", "--get-all", "--", key], root)
        except (subprocess.SubprocessError, OSError) as exc:
            return f"✗ Refusing merge: could not read git config {key}: {exc}"
        if cfg.returncode == 1:
            continue
        if cfg.returncode != 0:
            return f"✗ Refusing merge: could not read git config {key}{_git_error_suffix(cfg)}"
        if any(line.strip() not in allowed for line in (cfg.stdout or "").splitlines()):
            return (
                f"✗ Refusing merge: git config {key!r} is set; "
                "cannot verify that git merge will land on the checked tree."
            )
    return None


def _refuse_incompatible_in_place_merge(
    git_cmd, root, pre_pull_sha: str | None, target_sha: str, branch: str,
) -> None:
    """Before arming CP1, check merge config for any branch merge and the prospective merge tree on custom branches."""
    from hermes_cli._early_recovery import is_object_id
    from hermes_cli.update_cmd import _record_stop as _cmd_record_stop
    from hermes_cli.update_state_compat import (
        STATE_COMPAT_UNVERIFIED_STOP,
        _SCHEMA_DDL_RELPATH,
        _STATE_COMPAT_RELPATH,
        state_compat_refusal_for_git_ref,
    )

    def _fail(stop: str, message: str) -> NoReturn:
        print(message)
        _cmd_record_stop(stop)
        sys.exit(1)

    try:
        cur = _git_run(git_cmd, ["branch", "--show-current"], root)
    except (subprocess.SubprocessError, OSError) as exc:
        _fail(STATE_COMPAT_UNVERIFIED_STOP, f"✗ Refusing in-place merge: could not read current branch: {exc}")
    if cur.returncode != 0:
        _fail(STATE_COMPAT_UNVERIFIED_STOP,
              f"✗ Refusing in-place merge: could not read current branch{_git_error_suffix(cur)}")
    cur_branch = (cur.stdout or "").strip()
    # A strategy override can retain the old tree even on a same-branch or detached fast-forward.
    if config_err := _unverifiable_merge_config(git_cmd, root, cur_branch):
        _fail(STATE_COMPAT_UNVERIFIED_STOP, config_err)
    if not cur_branch or cur_branch == branch:
        return
    if not pre_pull_sha or not is_object_id(pre_pull_sha):
        _fail(STATE_COMPAT_UNVERIFIED_STOP, "✗ Refusing in-place merge: could not resolve current HEAD commit.")
    tree, err = _prospective_merge_tree(
        git_cmd, root, pre_pull_sha, target_sha, (_STATE_COMPAT_RELPATH, _SCHEMA_DDL_RELPATH))
    if err is not None:
        _fail(STATE_COMPAT_UNVERIFIED_STOP, err)
    if tree is None:
        return
    try:
        refused = state_compat_refusal_for_git_ref(git_cmd, root, tree)
    except (subprocess.SubprocessError, OSError) as exc:
        _fail(STATE_COMPAT_UNVERIFIED_STOP,
              f"✗ Refusing in-place merge: could not verify merged tree compatibility: {exc}")
    if refused:
        _fail(*refused)


def _refuse_incompatible_no_move_head(
    git_cmd, checked_sha: str | None, plan, gw_input_fn, _windows_gateway_resume,
) -> None:
    """Before a no-move completion, verify local HEAD when it differs from *checked_sha*."""
    from hermes_cli._early_recovery import is_object_id
    from hermes_cli.update_cmd import (
        _m, _record_stop as _cmd_record_stop, _resume_paused_gateways_at_exit,
    )
    root = _m().PROJECT_ROOT
    head = _git_stdout(git_cmd, ["rev-parse", "-q", "--verify", "HEAD^{commit}"], root)
    if head and is_object_id(head) and head == checked_sha:
        return
    from hermes_cli.update_state_compat import STATE_COMPAT_UNVERIFIED_STOP, state_compat_refusal_for_git_ref
    if not head or not is_object_id(head):
        stop = STATE_COMPAT_UNVERIFIED_STOP
        reason = "✗ Refusing update: could not resolve current HEAD commit for compatibility check."
    else:
        try:
            refused = state_compat_refusal_for_git_ref(git_cmd, root, head)
        except (subprocess.SubprocessError, OSError) as exc:
            refused = (
                STATE_COMPAT_UNVERIFIED_STOP,
                f"✗ Refusing update: could not verify saved-state compatibility of {head[:12]}: {exc}",
            )
        if not refused:
            return
        stop, reason = refused
    print(reason)
    try:
        _restore_or_park_autostash(git_cmd, plan.auto_stash_ref, gw_input_fn, _windows_gateway_resume)
    finally:
        # record_stop_reason is last-write-wins: preserve the compatibility stop if stash restore exits/fails.
        _cmd_record_stop(stop)
        _resume_paused_gateways_at_exit(_windows_gateway_resume, None)
    sys.exit(1)


def _exit_compat_branch_switch(
    git_cmd, stop: str, detail: str, auto_stash_ref, gw_input_fn, _windows_gateway_resume,
) -> NoReturn:
    from hermes_cli.update_cmd import _record_stop as _cmd_record_stop
    print(detail)
    try:
        _restore_or_park_autostash(git_cmd, auto_stash_ref, gw_input_fn, _windows_gateway_resume)
    finally:
        # record_stop_reason is last-write-wins: preserve the compatibility stop if stash restore exits/fails.
        _cmd_record_stop(stop)
    sys.exit(1)


class UpstreamTargetBroken(Exception):
    """The fork sync's upstream target failed a pre-move check: refused before its move."""

    def __init__(self, sha: str, path: str, error: str, *, stop_class: str | None = None) -> None:
        super().__init__(error if stop_class else f"upstream/main ({sha[:10]}) has a syntax error in {path}")
        self.sha, self.path, self.error, self.stop_class = sha, path, error, stop_class


def _park_autostash(stash_ref: str, clear_fn) -> None:
    print(f"  ℹ️  Local changes preserved in stash (ref: {stash_ref})")
    print("  Restore manually with: git stash apply")
    clear_fn()


def _refuse_early_upstream_broken(
    git_cmd, broken, *, auto_stash_ref, gw_input_fn, pre_sync_sha, moved_from_sha,
    rollback_branch, _windows_gateway_resume,
) -> NoReturn:
    from hermes_cli import update_cmd_commit as _commit
    from hermes_cli.update_cmd import (
        _clear_pending_autostash, _git_run as _cmd_git_run, _m, _record_stop as _cmd_record_stop,
        _resume_paused_gateways_at_exit, _roll_back_broken_update, _upstream_broken_header,
    )
    stop = getattr(broken, "stop_class", None)
    stayed_detached = False
    if stop and rollback_branch == "HEAD" and moved_from_sha and moved_from_sha == pre_sync_sha:
        root = _m().PROJECT_ROOT
        with suppress(subprocess.SubprocessError, OSError):
            stayed_detached = (
                _cmd_git_run(git_cmd, ["symbolic-ref", "-q", "HEAD"], root).returncode == 1
                and _git_stdout(git_cmd, ["rev-parse", "-q", "--verify", "HEAD^{commit}"], root) == moved_from_sha
            )
    if stop and (moved_from_sha is None or stayed_detached):
        print(broken.error)
        try:
            _restore_or_park_autostash(git_cmd, auto_stash_ref, gw_input_fn, _windows_gateway_resume)
        finally:
            if stayed_detached:
                with suppress(subprocess.SubprocessError, OSError):
                    _commit.disarm_commit_obligations()
            # record_stop_reason is last-write-wins: set the compatibility stop even if stash restore exits.
            _cmd_record_stop(stop)
            _resume_paused_gateways_at_exit(_windows_gateway_resume, None)
        sys.exit(1)
    if auto_stash_ref is not None:
        _park_autostash(auto_stash_ref, _clear_pending_autostash)
    target_pre = moved_from_sha if (stop and moved_from_sha is not None) else pre_sync_sha
    _roll_back_broken_update(
        git_cmd, target_pre, broken.path, "" if stop else broken.error,
        rollback_branch=rollback_branch if stop else None,
        header=_upstream_broken_header(broken), _windows_gateway_resume=_windows_gateway_resume,
        stop_class=stop or "target_syntax_error")


def _check_upstream_target_compat(git_cmd, cwd: Path, target: str) -> None:
    """Raise ``UpstreamTargetBroken`` when *target* fails compat or merge-config verification."""
    from hermes_cli.update_state_compat import STATE_COMPAT_UNVERIFIED_STOP, state_compat_refusal_for_git_ref
    label = f"upstream/main ({target[:12]})"
    if compat_refused := state_compat_refusal_for_git_ref(git_cmd, cwd, target):
        stop_class, compat_reason = compat_refused
        raise UpstreamTargetBroken(target, label, compat_reason, stop_class=stop_class)
    if config_err := _unverifiable_merge_config(git_cmd, cwd, _git_stdout(git_cmd, ["branch", "--show-current"], cwd)):
        raise UpstreamTargetBroken(target, label, config_err, stop_class=STATE_COMPAT_UNVERIFIED_STOP)


def _sync_with_upstream_if_needed(git_cmd: list[str], cwd: Path, *, assume_yes: bool = False, input_fn=None,
                                  checkout_move=None) -> bool:
    """Offer to add ``upstream``, compare origin/main vs upstream/main, ff-pull when strictly behind, then push origin.

    Returns True only when origin/main was actually verified against upstream/main; False when the check never
    happened, so the caller never reports "up to date" on an origin-only compare. Fetches only upstream/main:
    a bare fetch drags in thousands of auto-generated branches. ``UpstreamTargetBroken`` when the
    upstream commit fails the startup syntax check: nothing moved, the caller rolls the update back.

    ``checkout_move(target)`` is the caller's context for the one tree write (the merge): the
    paused gateways' tree gate is bound to *target* before git writes a file.

    See #97052.
    """
    from hermes_cli.update_cmd import _count_commits_between, _has_upstream_remote, _no_prompt_git_kwargs, _should_skip_upstream_prompt
    from hermes_cli.update_cmd_check import tracking_refspec
    from hermes_cli.update_custody import run_git
    if not _has_upstream_remote(git_cmd, cwd) and (
        _should_skip_upstream_prompt() or not _offer_upstream_remote(git_cmd, cwd, assume_yes=assume_yes, input_fn=input_fn)
    ):
        return False
    print("\n→ Fetching upstream...")
    fetch_args = ["fetch", "upstream", tracking_refspec("upstream", "main"), "--quiet"]
    if _git_fetch(git_cmd, fetch_args, "upstream", cwd=cwd).returncode != 0:
        print("  ✗ Failed to fetch upstream. Skipping upstream sync.")
        return False
    # One commit for the whole sync (m2): the short `upstream/main` also names a local branch of
    # that name, so the count and the merge could each see a different commit.
    upstream = _git_stdout(git_cmd, ["rev-parse", "-q", "--verify", "refs/remotes/upstream/main^{commit}"], cwd)
    origin_ahead = _count_commits_between(git_cmd, cwd, upstream, "refs/remotes/origin/main") if upstream else -1
    upstream_ahead = _count_commits_between(git_cmd, cwd, "refs/remotes/origin/main", upstream) if upstream else -1
    if origin_ahead < 0 or upstream_ahead < 0:
        print("  ✗ Could not compare branches. Skipping upstream sync.")
        return False
    if origin_ahead > 0:
        print(
            f"\nℹ Your fork has {origin_ahead} commit(s) not on upstream.\n"
            "  Skipping upstream sync to preserve your changes.\n"
            "  If you want to merge upstream changes, run:\n    git pull upstream main"
        )
        return True
    if upstream_ahead == 0:
        print("  ✓ Fork is up to date with upstream")
        return True
    print(f"\n→ Fork is {upstream_ahead} commit(s) behind upstream\n→ Pulling from upstream...")
    # A tree move like the pull itself: the marker and the owed tail are armed before git writes,
    # and the just-fetched ref is merged (a second `git pull` fetch could move past the marker's target).
    from hermes_cli import update_cmd_commit as _commit
    from hermes_cli._early_recovery import interrupted_pull_marker, is_object_id
    pre = _git_stdout(git_cmd, ["rev-parse", "HEAD"], cwd)
    if not is_object_id(pre):
        # The marker's ``pre`` is what a killed move is restored to: never arm ``pre=``.
        print("  ✗ Could not resolve HEAD. Skipping upstream sync.")
        return False
    target = upstream  # the counted commit is the marker's target and the merge's (m2)
    # Judged BEFORE the move, like the origin target's preflight: the marker goes on git's exit 0,
    # so a broken target must never land on the strength of the caller's later guard (review G1).
    from hermes_cli.update_cmd import _UPDATE_CRITICAL_FILES
    if broken := _commit.target_syntax_error(git_cmd, cwd, target, _UPDATE_CRITICAL_FILES):
        raise UpstreamTargetBroken(target, *broken)
    assert target is not None  # guarded by upstream_ahead < 0 return above
    _check_upstream_target_compat(git_cmd, cwd, target)
    refused = _commit.arm_commit_point(git_cmd, cwd, _commit.debt_sha_for_move(pre, target), pre=pre,
                                       target=target, stash=None)
    try:
        # The fetch above already brought upstream/main: a local fast-forward (no network, so no
        # credential helper is started under the checkout lock fd a mutator inherits) to the
        # very commit counted above.
        if refused:
            raise subprocess.CalledProcessError(1, "merge", stderr=refused)  # no marker, no move
        with (checkout_move or _no_move)(upstream):
            run_git(git_cmd, ["merge", "--ff-only", upstream], cwd=cwd, check=True, **_no_prompt_git_kwargs())
    except (OSError, subprocess.SubprocessError) as exc:  # CustodyRefused is an OSError; a timeout too
        if refused or _commit.settle_failed_tree_move(cwd):
            # Back at ``pre``; that is still new code when the origin pull moved first, and disarm
            # then owes the restart for it instead of ``target`` (it hands obligations back only at
            # the run's start commit).
            _commit.disarm_commit_obligations()
        else:
            _commit.owe_restore_of(cwd, pre)  # torn under its marker: the restore lands on ``pre``
        print("  ✗ Failed to pull from upstream. You may need to resolve conflicts manually.")
        if detail := (getattr(exc, "stderr", None) or ("" if isinstance(exc, subprocess.CalledProcessError) else str(exc))):
            print(f"    ({detail})")
        return False
    interrupted_pull_marker(cwd).unlink(missing_ok=True)  # git exited 0: whole at what it landed on
    if (landed := _git_stdout(git_cmd, ["rev-parse", "-q", "--verify", "HEAD"], cwd)) != upstream:
        # Not the commit the debt was armed for (O3's check, here): owed for the HEAD it is on, or
        # handed back at the run's start commit; the caller's HEAD check refuses the update.
        _commit.disarm_commit_obligations()
        print(f"  ✗ HEAD is on {(landed or '?')[:10]} after the upstream merge, not {(upstream or '?')[:10]}.")
        return False
    print("  ✓ Updated from upstream")
    # The fork push waits for a validated update: ``_push_synced_fork`` after the syntax guard.
    return True


def _push_synced_fork(git_cmd: list[str], cwd: Path) -> None:
    """Publish an upstream sync to the fork's main once the update is validated.

    Pushes only when local HEAD is on main, equals upstream/main, and is strictly ahead of
    origin/main, i.e. this run (or an earlier one whose push failed) fast-forwarded main from
    upstream.
    """
    head = _git_stdout(git_cmd, ["rev-parse", "HEAD"], cwd)
    # Full ref names: a local branch called upstream/main or origin/main must not answer (m2).
    upstream = _git_stdout(git_cmd, ["rev-parse", "-q", "--verify", "refs/remotes/upstream/main^{commit}"], cwd)
    origin = _git_stdout(git_cmd, ["rev-parse", "-q", "--verify", "refs/remotes/origin/main^{commit}"], cwd)
    if not head or head != upstream or head == origin:
        return
    # Never force-push a stale local main when HEAD stayed detached (e.g. behind incompatible main).
    if _git_stdout(git_cmd, ["symbolic-ref", "-q", "HEAD"], cwd) != "refs/heads/main":
        return
    if origin and not _git_ok(git_cmd, ["merge-base", "--is-ancestor", origin, head], cwd):
        return
    print("→ Syncing fork...")
    if _sync_fork_with_upstream(git_cmd, cwd):
        print("  ✓ Fork synced with upstream")
    else:
        print(
            "  ℹ Got updates from upstream but couldn't push to fork (no write access?)\n"
            "    Your local repo is updated, but your fork on GitHub may be behind."
        )


def _has_http_code(stderr: str, *codes: str) -> bool:
    return any(f"HTTP {code}" in stderr or f"returned error: {code}" in stderr for code in codes)


def _damaged_checkout_message(root: Path) -> str:
    """The repair for a checkout git rejects: the installer pointed at THIS checkout (a bare one-liner
    would rebuild the default directory and leave a ``--dir`` install broken)."""
    if sys.platform == "win32":
        quoted = "'" + str(root).replace("'", "''") + "'"
        repair = ("& ([scriptblock]::Create((irm https://hermes-agent.nousresearch.com/install.ps1)))"
                  f" -InstallDir {quoted}")
    else:
        repair = f"curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash -s -- --dir {shlex.quote(str(root))}"
    return (f"✗ This Hermes checkout's git data is damaged (git no longer recognizes {root / '.git'}),"
            " so it cannot be updated in place.\n"
            "  Run the installer again to repair it; it moves the damaged checkout aside and keeps"
            f" your config and chats:\n    {repair}")


def _checkout_rejected_by_git(stderr: str, git_cmd, root: Path) -> bool:
    """The fetch failed because git cannot open *root* itself, not because of its remote.

    git prints the same ``fatal: not a git repository`` for a remote whose ``.git`` is broken, so the
    stderr line alone is not proof: the checkout must also fail to resolve as its own top level.
    """
    if not any(line.startswith("fatal: not a git repository") for line in stderr.splitlines()):
        return False
    top = _git_run(git_cmd, ["rev-parse", "--show-toplevel"], cwd=root)
    return top.returncode != 0 or os.path.normcase(os.path.realpath(top.stdout.strip())) != os.path.normcase(
        os.path.realpath(root))


def _enclosing_repo_of_checkout(git_cmd, root: Path) -> Optional[str]:
    """The other repository git resolves *root* to, or None when git sees *root* itself (or cannot run).

    With a damaged ``.git`` git walks up to the nearest enclosing repository (a git-managed home
    directory), and every stash, reset and clean would then run on the user's files there (#146032).
    """
    top = _git_run(git_cmd, ["rev-parse", "--show-toplevel"], cwd=root)
    found = top.stdout.strip()
    if top.returncode != 0 or not found:
        return None
    same = os.path.normcase(os.path.realpath(found)) == os.path.normcase(os.path.realpath(root))
    return None if same else found


#: Printed last when an update stops because GitHub never answered. The Desktop hand-off scripts
#: (scripts/desktop-update/) match "GitHub couldn't be reached" to show it in the update window
#: instead of a bare "Update failed (exit 1)": a retry minutes later is the whole fix.
GITHUB_UNREACHABLE_NOTICE = ("Update failed: GitHub couldn't be reached. There may be an outage, or your"
                             " internet connection isn't working. Try again later.")

# curl's and ssh's own sentences for "nothing answered". ``unable to access`` alone is not one: git wraps
# a 403, a bad certificate and a proxy refusal in it too, and trying again later fixes none of those.
_NO_ANSWER_TEXT = (
    "Could not resolve host", "Failed to connect to", "Couldn't connect to server", "Could not connect to server",
    "Connection timed out", "Operation timed out", "Operation too slow", "Connection reset by peer",
    "Connection was reset", "Connection was aborted",  # Git for Windows
    "Empty reply from server", "Network is unreachable", "No route to host",
    "timed out after",  # _git_run's own NETWORK_GIT_TIMEOUT_SECONDS text
)

# Ordered (predicate, diagnosis): curl reports HTTP errors as ``unable to access '<url>': ... error: 429``,
# so rate-limit/outage checks must run BEFORE the generic "unable to access" check. An anonymous fetch
# answered with HTTP 401 ("could not read Username") is GitHub during an outage (or a renamed/private
# repo), not a user credentials problem.
_FETCH_FAILURE_RULES = (
    (is_rate_limited,
     "✗ GitHub is rate limiting requests or having an outage (HTTP 429) — try again in 5 minutes."),
    (lambda s: "timed out after" in s,  # _git_run's own NETWORK_GIT_TIMEOUT_SECONDS text
     "✗ GitHub did not answer in time — a stalled connection or an outage."),
    (lambda s: _has_http_code(s, "500", "502", "503", "504"),
     "✗ GitHub appears to be having an outage — try again in a few minutes (https://www.githubstatus.com)."),
    (lambda s: "Could not resolve host" in s or "unable to access" in s,
     "✗ Network error — cannot reach the remote repository."),
    (lambda s: "could not read Username" in s or "terminal prompts disabled" in s,
     "✗ GitHub rejected the anonymous fetch (asked for a login) — this usually means a GitHub outage;"
     " try again in a few minutes (https://www.githubstatus.com). If it persists, check"
     " `git remote -v` points at a public repo."),
    (lambda s: "Authentication failed" in s,
     "✗ Authentication failed — check your git credentials or SSH key."),
    # SSH auth failures never say "Authentication failed" — OpenSSH prints its own
    # "Permission denied (publickey)"/"Host key verification failed" and git wraps
    # it as "Could not read from remote repository", which otherwise fell through
    # to the generic message below and left an SSH-remote user with no idea their
    # key (or lack of one) was the cause (#82169).
    (lambda s: "Permission denied (publickey)" in s or "Host key verification failed" in s,
     "✗ SSH authentication failed — check your SSH key is added to GitHub, or switch"
     " `origin` to HTTPS: `git remote set-url origin https://github.com/NousResearch/hermes-agent.git`."),
)


def _classify_fetch_failure(stderr: str) -> str:
    """Map git-fetch stderr to a one-line diagnosis (caller also prints the raw first line)."""
    return next((message for matches, message in _FETCH_FAILURE_RULES if matches(stderr)), "✗ Failed to fetch updates from origin.")


def github_unreachable(failure) -> bool:
    """Whether a failure means GitHub did not answer: a timeout, no route/DNS, or a GitHub-side outage.

    ``failure`` is git stderr or an exception; a wrapped exception is judged by its cause chain
    (source_releases re-raises a git timeout as ``ValueError(...) from exc``). A rate limit, a
    rejected credential, a refused request or a local error is not "unreachable": each has its own fix.
    """
    import socket
    import ssl
    import urllib.error

    seen = set()
    while failure is not None and id(failure) not in seen:
        seen.add(id(failure))
        if isinstance(failure, str):
            if is_rate_limited(failure):
                return False
            # An anonymous fetch answered with a login prompt is GitHub during an outage (rules above).
            return (_has_http_code(failure, "500", "502", "503", "504") or "could not read Username" in failure
                    or any(text in failure for text in _NO_ANSWER_TEXT))
        if isinstance(failure, subprocess.TimeoutExpired):
            return True
        if isinstance(failure, subprocess.CalledProcessError):
            output = failure.stderr or failure.output or ""
            return github_unreachable(output.decode("utf-8", "replace") if isinstance(output, bytes) else str(output))
        if isinstance(failure, urllib.error.HTTPError):
            return failure.code >= 500
        if isinstance(failure, urllib.error.URLError):
            # A bad certificate, or a proxy's own 4xx refusal, is not fixed by trying again later.
            return not (isinstance(failure.reason, ssl.SSLCertVerificationError)
                        or "Tunnel connection failed: 4" in str(failure.reason))
        if isinstance(failure, (TimeoutError, ConnectionError, socket.gaierror)):
            return True
        failure = failure.__cause__ or failure.__context__
    return False


def _print_fetch_failure(stderr: str, *, git_cmd=None, root: Optional[Path] = None, updating: bool = False) -> None:
    """Print the classified diagnosis plus bounded raw stderr for diagnosis. With *root*, a checkout
    git rejects (no fetch can ever work; the ZIP fallback cannot tell user edits apart) gets the
    installer repair instead. An ``updating`` run GitHub never answered ends on
    :data:`GITHUB_UNREACHABLE_NOTICE` (the line the Desktop window shows)."""
    stderr = (stderr or "").strip()
    damaged = root is not None and _checkout_rejected_by_git(stderr, git_cmd, Path(root))
    print(_damaged_checkout_message(Path(root)) if damaged else _classify_fetch_failure(stderr))
    if stderr:
        lines = stderr.splitlines()
        shown, omitted = lines[:15], lines[15:]
        for line in shown:
            print(f"  {line}")
        if omitted:
            extra_hints = [line for line in omitted if line.startswith("hint:")]
            hidden = len(omitted) - len(extra_hints)
            if hidden:
                print(f"  ... ({hidden} more lines omitted)")
            for line in extra_hints:
                print(f"  {line}")
    if updating and not damaged and github_unreachable(stderr):
        print(f"✗ {GITHUB_UNREACHABLE_NOTICE} No update was applied.")


def _probe_fork_bomb(argv: list) -> Optional[bool]:
    """Run ``<argv> --version``; True/False = guard message seen/absent, None = probe itself failed."""
    try:
        from hermes_cli.update_custody import run_git

        result = run_git(argv, ["--version"], timeout=15, **_GIT_TEXT_KW)
    except Exception:
        return None
    return "fork bomb" in ((result.stdout or "") + (result.stderr or "")).lower()


def _git_is_trampoline(git_cmd: list) -> bool:
    """Whether *git_cmd* is a broken Git-for-Windows trampoline shim.

    The ~46KB ``bin\\git.exe``/``cmd\\git.exe`` shims re-exec git-core; when they can't find it every call
    dies with the launcher's guard message (a PATH problem, not network). Never raises; unknown states
    report False so a probe failure can't block an update.

    Git for Windows ships two ~46KB shims (``bin\\git.exe``, ``cmd\\git.exe``) that re-exec the real
    ``<prefix>\\libexec\\git-core\\git.exe`` (``ucrt64`` from 2.56 on x64, ``mingw64`` before). See #87876.
    """
    return _probe_fork_bomb(git_cmd) is True


def _portable_git_candidates() -> list:
    """PortableGit candidates: legacy ``<root>/git`` trees (shared root first, then profile home), then
    the pm store entries ``<store>/git-<version>-<target>/`` newest first, each under every MSYS2 prefix.

    Pre-pm trees lived under the SHARED root (``<root>/git/...``), not the profile-scoped HERMES_HOME
    (``<root>/profiles/<name>``), so a profile-scoped ``hermes update`` must look there (monerostar
    review, #87876). install.ps1 (``Get-PinnedGit``) and pm stage the managed tree in the store.
    """
    from hermes_constants import get_default_hermes_root, get_hermes_home
    trees = []
    with suppress(Exception):
        trees += [root / "git" for root in (get_default_hermes_root(), Path(get_hermes_home()))]
    with suppress(Exception):  # install.ps1 and pm stage it at <store>/git-<version>-<target>/
        import re
        from pm.paths import store_root
        trees += sorted(
            store_root().glob("git-*-win32-*"),
            key=lambda entry: [int(n) for n in re.findall(r"\d+", entry.name)],  # 2.56.10 before 2.56.9
            reverse=True,
        )
    return [
        tree / prefix / "libexec" / "git-core" / "git.exe"
        for tree in trees
        for prefix in ("ucrt64", "clangarm64", "mingw64")
    ]


def _locate_real_git() -> Optional[Path]:
    """Find a real Git-for-Windows ``git-core/git.exe`` (standard locations + managed PortableGit) that runs
    without the trampoline guard. None when nothing suits — callers keep the broken command and let the
    fetch-failure ZIP fallback handle it. A failed probe (None) disqualifies a candidate like a guard hit.

    The trampoline symptom is PATH-level: ``bin\\git.exe`` / ``cmd\\git.exe`` (both ~46KB shims) fail to
    re-exec git-core, while the real binary at ``mingw64\\libexec\\git-core\\git.exe`` (≈4.4MB) works when
    invoked directly (#87876).
    """
    candidates = [
        Path(base) / "Git" / arch / "libexec" / "git-core" / "git.exe"
        for base in (r"C:\Program Files", r"C:\Program Files (x86)")
        for arch in ("clangarm64", "ucrt64", "mingw64", "mingw32")
    ] + _portable_git_candidates()
    return next((c for c in candidates if c.exists() and _probe_fork_bomb([str(c)]) is False), None)


def _ensure_non_trampoline_git(git_cmd: list) -> list:
    """Swap a broken Git-for-Windows trampoline for a real git binary so fetch/pull/checkout keep working;
    if none is found leave the command untouched (fetch-failure handler falls back to ZIP). No-op off
    Windows and when git is healthy."""
    from hermes_cli.update_cmd import _locate_real_git
    if sys.platform != "win32" or not _git_is_trampoline(git_cmd):
        return git_cmd
    real_git = _locate_real_git()
    if real_git is None:
        print("⚠ Detected a broken git trampoline and could not locate a real git binary — the update will fall back to the ZIP path.")
        return git_cmd
    print(f"⚠ Detected a broken git trampoline; switching to real git at {real_git}")
    return [str(real_git)] + list(git_cmd[1:])


def _no_move(*_targets, **_bound):
    """The ``checkout_move`` of a run with no paused gateways: the step runs unbound."""
    return nullcontext({})


def _discard_lockfile_churn(git_cmd, repo_root, *, checkout_move=None):
    """Restore ``package-lock.json`` files npm rewrote non-deterministically (the npm projects: WhatsApp
    bridge, Photon sidecar), so the update sees a clean tree instead of autostashing every run. A lock is
    kept when its sibling ``package.json`` is dirty: reverting it alone desyncs spec and lock and every
    later ``npm ci`` fails (#112378). ``pnpm-lock.yaml`` is never touched: pnpm's frozen installs do not
    rewrite it, so a change there is the user's own. Best-effort."""
    from hermes_cli.update_cmd_git import _git_run
    with suppress(Exception):
        diff = _git_run(git_cmd, ["diff", "--name-only"], repo_root)
        if diff.returncode != 0:
            return
        changed = [line.strip() for line in diff.stdout.splitlines()]
        dirty_manifests = {Path(p).parent for p in changed if p.endswith("package.json")}
        dirty = [path for path in changed
                 if path.endswith("package-lock.json") and Path(path).parent not in dirty_manifests]
        if not dirty:
            return
        with (checkout_move or _no_move)(paths=dirty):
            _git_run(git_cmd, ["checkout", "--", *dirty], repo_root)
        print(f"→ Discarded npm lockfile churn ({len(dirty)} file(s))")


def _normalize_managed_eol(git_cmd, repo_root, *, checkout_move=None):
    """Take a managed checkout off ``core.autocrlf=true`` without leaving it dirty.

    Git for Windows sets ``autocrlf=true`` system-wide, turning LF files CRLF and breaking ``git checkout``
    on update; install.ps1 pins ``false`` but older checkouts never got it and only ``hermes update`` can
    fix them. Pin and cleanup are one operation: under ``autocrlf=true`` a CRLF tree reads clean, so pinning
    alone would expose every file as modified (whole-tree autostash). Pin only after the tree verifies clean
    under it; a checkout we can't fully normalize is left as-is. Only ``true`` rewrites LF->CRLF
    (unset/false/input leave the tree alone). Best-effort.

    Checkouts created before that landed never got the pin and cannot receive it — the bootstrap installer
    reuses its build-pinned ``install.ps1`` forever — so ``hermes update``, which ships with the checkout
    itself, is the only path left that can fix them. See #67730.
    """
    from hermes_cli.update_cmd_git import _git_run
    from hermes_cli.update_custody import run_git
    # -c, not config: evaluate the tree as it WOULD look pinned, persisting nothing.
    probe = git_cmd + ["-c", "core.autocrlf=false"]

    def _probe_run(*args, **kw):
        return run_git(probe, list(args), cwd=repo_root, **_GIT_TEXT_KW, **kw)

    def _eol_only():
        """Dirty paths whose ONLY change is CRLF; None when either probe fails."""
        all_dirty = _probe_run("diff", "-z", "--name-only")
        # Files with a *content* change ignoring CRLF. ``--name-only --ignore-cr-at-eol`` still LISTS
        # CR-only files; ``--numstat`` honors the filter (no record for them). Records are
        # "<added>\\t<deleted>\\t<path>"; rename detection is off, so exactly one path.
        real_dirty = _probe_run("-c", "core.quotepath=false", "diff", "--numstat", "--ignore-cr-at-eol")
        if all_dirty.returncode != 0 or real_dirty.returncode != 0:
            return None
        return {p for p in all_dirty.stdout.split("\0") if p} - {
            parts[2]
            for parts in (line.split("\t", 2) for line in real_dirty.stdout.splitlines() if line.strip())
            if len(parts) == 3 and parts[2]
        }

    with suppress(Exception):
        if _git_run(git_cmd, ["config", "--get", "core.autocrlf"], repo_root).stdout.strip().lower() != "true":
            return
        eol_only = _eol_only()
        if eol_only is None:
            return
        if eol_only:
            # Pathspec via stdin: thousands of paths exceed the Windows argv limit.
            with (checkout_move or _no_move)(paths=sorted(eol_only)):
                _probe_run("checkout", "--pathspec-from-file=-", "--pathspec-file-nul", "--",
                           input="\0".join(sorted(eol_only)), check=False)
            if _eol_only():  # still dirty: pinning would only surface churn we failed to clear
                return
            print(f"→ Normalized line-ending churn ({len(eol_only)} file(s))")
        run_git(git_cmd, ["config", "core.autocrlf", "false"], cwd=repo_root, capture_output=True, check=False,
                creationflags=windows_hide_flags())
