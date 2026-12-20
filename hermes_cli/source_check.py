"""Passive source update decisions for one exact installation and profile.

No fetch, lock repair, or Git writes. Desktop, CLI, and dashboard share this owner.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional
from urllib.parse import quote
import urllib.error
import urllib.request

from hermes_constants import get_hermes_home
from hermes_cli.source_releases import OFFICIAL_REPOSITORY, _GITHUB_ORIGIN, resolve_source_target

logger = logging.getLogger(__name__)
UPDATE_AVAILABLE_NO_COUNT = -1
_UPDATE_CHECK_CACHE_SECONDS = 24 * 3600
_UPDATE_CHECK_FAILURE_CACHE_SECONDS = 3600
_RUNTIME_LOOKUP_SECONDS = 8.0
_READ_LIMIT_BYTES = 2 * 1024 * 1024
# The compare payload grows with the diff (up to 250 commits and 300 file
# patches); the default read truncates it mid-JSON for large distances.
_COMPARE_READ_LIMIT_BYTES = 32 * 1024 * 1024


def _quiet(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def source_git_env() -> dict[str, str]:
    """Keep read-only Git probes in their explicit cwd, not an inherited worktree.

    No probe may lazy-fetch from a partial clone's promisor remote: asking about
    an upstream tip the clone never fetched would download its history, and the
    probe timeout kills only git itself, orphaning the fetch (see NO_LAZY_FETCH_ENV).
    """
    from hermes_cli._subprocess_compat import NO_LAZY_FETCH_ENV, noninteractive_git_env

    env = noninteractive_git_env()
    # Pathspec-mode overrides change how every probe's path arguments match
    # (GIT_LITERAL_PATHSPECS turns a ":(literal)" magic prefix into filename text).
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_SHALLOW_FILE", "GIT_NAMESPACE",
                "GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS"):
        env.pop(key, None)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["LANGUAGE"] = "C"  # callers match git's stderr by English phrases
    env.update(NO_LAZY_FETCH_ENV)
    return env


_GIT_TEXT_KW = {"text": True, "encoding": "utf-8", "errors": "replace"}

# One deadline for the downgrade guard's git probes, not one timeout each (#148759, #155862).
# The probes outlived the callers that run this check (`hermes --version` 15 s, Desktop's
# hermes:api 30 s). What they cannot answer inside the budget stays unknown — the guard's documented
# "a target it cannot read is never a reason to refuse" — and the caller falls through to the GitHub
# verdict it already consults.
_GUARD_BUDGET_SECONDS = 5.0
_MIN_PROBE_SECONDS = 0.25  # below this a spawn is a guaranteed kill: answer "unknown" instead


def _guard_probe_run(argv, *, timeout: float, cwd=None, env=None) -> Optional[subprocess.CompletedProcess]:
    """Run one guard probe: its ``CompletedProcess``, or ``None`` for "unknown".

    `bounded_probe_run`'s contract is what makes the budget mean something: a ``CompletedProcess``
    when the child finished inside *timeout* (any exit code), ``None`` on timeout, spawn failure or
    an unusable git, never raising. The guard reads ``None`` as unknown, its own documented "a target
    it cannot read is never a reason to refuse". A killed probe must never look like a definite
    "not an ancestor". Owned: a caller that exits mid-probe (Desktop kills a `--version` it gave
    up on) takes git with it instead of leaving it walking packs under init.
    """
    from hermes_cli._subprocess_compat import bounded_probe_run

    return bounded_probe_run(argv, timeout=timeout, cwd=cwd, env=env, owned=True)


def _git_run(args: list[str], *, cwd: Optional[Path] = None, timeout: float = 5, text: bool = True,
             git: str = "git"):
    """Read Git state without prompts, optional index writes, or inherited targeting."""
    from hermes_cli._subprocess_compat import _git_argv0_unusable, windows_hide_flags

    if _git_argv0_unusable([git], cwd=cwd):
        return None
    kwargs: dict = {"creationflags": windows_hide_flags(), "env": source_git_env(), "stdin": subprocess.DEVNULL}
    try:
        return subprocess.run(
            [git, *args], capture_output=True, timeout=timeout, cwd=str(cwd) if cwd is not None else None,
            **(_GIT_TEXT_KW if text else {}), **kwargs, check=False)
    except Exception:
        return None


def remote_git_run(argv: list[str], *, cwd, timeout: float) -> Optional[subprocess.CompletedProcess]:
    """A git command that talks to a remote, or None when it timed out (spawn failure raises).

    ``ls-remote`` forks ``git remote-https``. The passive update check runs it from a daemon
    thread, so over a slow network a plain ``subprocess.run`` child outlived the CLI on ``/exit``
    together with its helper, and a timeout killed only ``git``. Owned (``bounded_probe_run``),
    the group dies with this process however it exits, and a timeout kills all of it.
    """
    from hermes_cli._subprocess_compat import bounded_probe_run

    return bounded_probe_run(argv, timeout=timeout, cwd=str(cwd) if cwd is not None else None,
                             env=source_git_env(), raise_on_spawn_failure=True, owned=True)


def _git_stdout(args: list[str], *, cwd: Path, timeout: int = 5, git: str = "git") -> Optional[str]:
    result = _git_run(args, cwd=cwd, timeout=timeout, git=git)
    if result is None or result.returncode != 0:
        return None
    return (result.stdout or "").strip()


def _git_ok(args: list[str], **kw) -> bool:
    """True when ``git <args>`` ran and exited 0 (output discarded)."""
    result = _git_run(args, text=False, **kw)
    return result is not None and result.returncode == 0


def _git_count(args: list[str], *, cwd: Path) -> Optional[int]:
    """``int`` of a successful ``git rev-list --count``-style command, else None."""
    result = _git_run(args, cwd=cwd)
    if result is not None and result.returncode == 0:
        return _quiet(lambda: int(result.stdout.strip()))
    return None


def _is_full_sha(value: Optional[str]) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdefABCDEF" for c in value)


def _github_compare(current_rev: str, target_rev: str, repository: str = OFFICIAL_REPOSITORY) -> Optional[dict]:
    # Do not memoize this separately: force must bypass failed AND successful network results.
    if not (_is_full_sha(current_rev) and _is_full_sha(target_rev)):
        return None
    payload = _quiet(lambda: json.loads(_request(
        f"https://api.github.com/repos/{repository}/compare/{current_rev}...{target_rev}",
        limit=_COMPARE_READ_LIMIT_BYTES)))
    return payload if isinstance(payload, dict) else None


def _github_compare_behind(current_rev: str, target_rev: str, repository: str = OFFICIAL_REPOSITORY) -> Optional[int]:
    payload = _github_compare(current_rev, target_rev, repository)
    ahead = payload.get("ahead_by") if payload else None
    return ahead if isinstance(ahead, int) and not isinstance(ahead, bool) and ahead >= 0 else None


def _request(url: str, accept: str = "application/vnd.github+json", limit: int = _READ_LIMIT_BYTES) -> str:
    """GET an api.github.com resource with the credential ladder in hermes_cli.github_api.

    A token GitHub rejects drops this request to anonymous rather than failing the
    check on a stale credential: 401, or a 403 that is not a spent rate limit (a
    suspended or restricted account's token, still printed by ``gh auth token``, #134335).
    A token that cannot form a header at all is not sent.
    """
    from hermes_cli.github_api import github_token

    token = github_token()
    if token is not None and not _sendable_token(token):
        # http.client would refuse the header with a ValueError that quotes it (#138444).
        logger.debug("The configured token cannot be sent as a header; requesting anonymously")
        token = None
    try:
        return _request_with(url, accept, token, limit)
    except urllib.error.HTTPError as exc:
        spent = exc.headers is not None and exc.headers.get("x-ratelimit-remaining") == "0"
        if token is None or exc.code not in (401, 403) or spent:
            exc.hermes_authenticated = token is not None  # which quota a 403/429 spent
            raise
        logger.debug("GitHub rejected the configured token; retrying anonymously")
    try:
        return _request_with(url, accept, None, limit)
    except urllib.error.HTTPError as exc:
        exc.hermes_authenticated = False
        raise


def _sendable_token(token: str) -> bool:
    """True when *token* can travel as a Bearer header: printable ASCII, no whitespace."""
    return token.isascii() and token.isprintable() and not any(ch.isspace() for ch in token)


def _request_with(url: str, accept: str, token: str | None, limit: int = _READ_LIMIT_BYTES) -> str:
    headers = {"Accept": accept, "User-Agent": "hermes-update-check"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.read(limit).decode("utf-8-sig").strip()


def _branch_tip(repository: str | None, branch: str, root: Path, git: str,
                remote: str = "origin") -> tuple[str | None, bool, str | None]:
    """``(sha, missing, failure)``: ``missing`` only on a confirmed empty advertisement;
    ``failure`` names why no tip could be read, for the user-facing message."""
    # A successful empty ref advertisement alone proves a branch was deleted.
    # GitHub 404 can also mean a private repository: it must not heal a branch.
    failure = None
    if repository:
        from hermes_cli.github_api import describe_github_failure, github_token
        try:
            sha = _request(f"https://api.github.com/repos/{repository}/commits/{quote(branch, safe='')}",
                           "application/vnd.github.sha")
        except Exception as exc:
            sha = None
            failure = describe_github_failure(exc, authenticated=github_token() is not None)
        if _is_full_sha(sha):
            return sha, False, None
        if failure is None:
            failure = "api.github.com returned no commit for the branch."
        if branch == "main" and remote == "origin":
            return None, False, failure
    try:
        result = remote_git_run([git, "ls-remote", "--exit-code", "--heads", remote, f"refs/heads/{branch}"],
                                cwd=root, timeout=10)
    except OSError:
        result = None
    if result is None:
        return None, False, failure or f"`git ls-remote {remote}` could not run."
    sha = result.stdout.split()[0] if result.returncode == 0 and result.stdout else None
    if _is_full_sha(sha):
        return sha, False, None
    if result.returncode == 2:
        return None, True, None
    detail = (result.stderr or "").strip().splitlines()
    return None, False, failure or (f"`git ls-remote {remote}` failed: {detail[-1]}" if detail
                                    else f"`git ls-remote {remote}` returned no tip.")


def _commits(payload: dict | None) -> list[dict]:
    from datetime import datetime
    rows = []
    entries = (payload or {}).get("commits", [])
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("sha"), str):
            continue
        commit = entry.get("commit") or {}
        when = (commit.get("committer") or {}).get("date") or ""
        at = _quiet(lambda: int(datetime.fromisoformat(when).timestamp() * 1000), 0)
        rows.append({"sha": entry["sha"], "summary": str(commit.get("message", "")).split("\n", 1)[0],
                     "author": str((commit.get("author") or {}).get("name", "")), "at": at})
    return rows[::-1]


@dataclass(frozen=True)
class _Checkout:
    """Read-only facts about the checkout under test, gathered once per check."""
    root: Path
    git: str
    embedded: Optional[str]
    head: Optional[str]
    current_branch: Optional[str]
    origin: str
    repository: Optional[str]
    dirty: bool


def _read_json(path: Path):
    return _quiet(lambda: json.loads(path.read_text(encoding="utf-8-sig")))


def _unsupported_reason(stamp: dict, root: Path, *, explicit_root: bool, embedded: Optional[str]) -> Optional[dict]:
    """Fields explaining why this install cannot self-update from Git, or None when it can."""
    from hermes_cli.config import detect_install_method
    from hermes_cli.update_contract import COMMIT_BUILD_UPDATE_MESSAGE

    if stamp.get("source") == "commit-build":
        return {"reason": "commit-build", "message": COMMIT_BUILD_UPDATE_MESSAGE}
    if stamp.get("payload") in {"bundled", "light", "runtime"} or (
            not explicit_root and detect_install_method(root) in {"docker", "apt"}):
        return {"reason": "not-a-git-checkout"}
    if not embedded and not (root / ".git").exists():
        return {"reason": "not-a-git-checkout", "message": "This install has no git checkout to update."}
    if stamp.get("updateMechanism") not in (None, "self") and not embedded:
        return {"reason": "update-root-steward-owned-git-tree",
                "message": "This installation is managed by its install method; use its updater.", "advice": "git pull"}
    return None


def _installed_git(git: str) -> str:
    """``git`` as given, unless it is a bare ``git`` PATH lacks: then the git ``hermes update`` runs.

    A Windows source install's only git is often the copy install.ps1 staged in PM's store, which
    is on PATH only inside ``hermes update`` (``expose_pm_git``). Desktop and the dashboard pass a
    bare ``git`` there, it dies with WinError 2, and the check reports ``head-unavailable``, which
    Desktop shows as "couldn't reach the update server" while ``hermes update`` works.
    """
    if git != "git" or shutil.which(git):
        return git
    from hermes_cli.update_pause_record import _git_executable

    return _git_executable()


def _read_checkout(root: Path, git: str, embedded: Optional[str]) -> _Checkout:
    # An embedded revision has no checkout to ask: it always tracks the official repository.
    head = embedded or _git_stdout(["rev-parse", "HEAD"], cwd=root, git=git)
    current_branch = None if embedded else _git_stdout(["rev-parse", "--abbrev-ref", "HEAD"], cwd=root, git=git)
    origin = "" if embedded else (_git_stdout(["remote", "get-url", "origin"], cwd=root, git=git) or "")
    match = _GITHUB_ORIGIN.fullmatch(origin)
    repository = OFFICIAL_REPOSITORY if embedded else (match[1] if match else None)
    dirty = False if embedded else bool(_git_stdout(["status", "--porcelain"], cwd=root, git=git))
    return _Checkout(root, git, embedded, head, current_branch, origin, repository, dirty)


def _configured_branch(desktop_config) -> Optional[str]:
    value = desktop_config.get("branch") if isinstance(desktop_config, dict) else None
    return (value.strip() or None) if isinstance(value, str) else None


def _checked_out_branch(current_branch: Optional[str], fallback: Optional[str]) -> Optional[str]:
    """The checkout's branch, or ``fallback`` when detached or unreadable."""
    return current_branch if current_branch and current_branch != "HEAD" else fallback


def _cached_status(cache_file: Path, identity: dict, now: float) -> Optional[dict]:
    """A still-fresh supported status cached for exactly this identity, else None.

    Failures expire sooner so a transient network error does not hide updates for a day.
    """
    cached = _read_json(cache_file)
    if not (isinstance(cached, dict) and cached.get("identity") == identity
            and isinstance(cached.get("status"), dict) and cached["status"].get("supported") is True):
        return None
    status = cached.get("status", {})
    ttl = _UPDATE_CHECK_FAILURE_CACHE_SECONDS if status.get("error") else _UPDATE_CHECK_CACHE_SECONDS
    ts = cached.get("ts")
    return status if isinstance(ts, (float, int)) and 0 <= now - ts < ttl else None


def _write_cache(cache_file: Path, identity: dict, now: float, result: dict) -> None:
    try:
        from utils import atomic_json_write
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(cache_file, {"identity": identity, "ts": now, "status": result})
    except OSError as exc:
        logger.debug("Could not cache source check: %s", exc)


def _list_directory(directory: str, listed: dict, root_listing, listing) -> bool:
    """Fill ``listed[path]`` for *directory* and each parent, root first, by walking tree entries by
    name. False when a listing could not be read (no claim either way); a directory this tree does
    not have is simply not listed."""
    if "" not in listed:
        entries = root_listing()
        if entries is None:
            return False
        listed[""] = entries
    here = ""
    for part in filter(None, directory.split("/")):
        child = f"{here}/{part}".lstrip("/")
        if child not in listed:
            sub = next((e.get("sha") for e in listed[here] if isinstance(e, dict) and e.get("path") == part
                        and e.get("type") == "tree" and isinstance(e.get("sha"), str)), None)
            if sub is None:
                return True
            entries = listing(sub)
            if entries is None:
                return False
            listed[child] = entries
        here = child
    return True


def _read_runtime_verdict(repository: str, sha: str) -> Optional[bool]:
    """Read the tree and at most four schema blobs at once, within one lookup deadline."""
    from contextvars import copy_context
    from fnmatch import fnmatchcase
    from itertools import islice
    from queue import Empty, Queue
    from threading import Thread

    from hermes_cli.update_downgrade_guard import SCHEMA_SOURCES, defines_runtime

    deadline = time.monotonic() + _RUNTIME_LOOKUP_SECONDS
    replies: Queue[Optional[str]] = Queue()

    def launch(url: str, *, api: bool = False) -> None:
        def read() -> None:
            replies.put(_quiet(lambda: _request(url) if api else _request_with(url, "*/*", None)))

        # A socket timeout alone does not bound a response that keeps trickling bytes. Daemon
        # workers let --version return at the deadline without waiting for stalled downloads.
        Thread(target=copy_context().run, args=(read,), daemon=True).start()

    def receive() -> Optional[str]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Empty
        return replies.get(timeout=remaining)

    def listing(ref: str) -> Optional[list]:
        launch(f"https://api.github.com/repos/{repository}/git/trees/{ref}", api=True)
        tree = _quiet(lambda: json.loads(receive() or ""))
        entries = tree.get("tree") if isinstance(tree, dict) and not tree.get("truncated") else None
        return entries if isinstance(entries, list) else None

    try:
        # Only the directories SCHEMA_SOURCES names, one small listing each (a recursive listing of a
        # release is several MiB): the root today, hermes_agent/ and its hermes_state/ after the move,
        # and the SQLite backend's folder.
        listed: dict[str, list] = {}
        for directory in dict.fromkeys(pattern.rpartition("/")[0] for pattern in SCHEMA_SOURCES):
            if not _list_directory(directory, listed, lambda: listing(sha), listing):
                return None
        paths = [f"{prefix}/{e['path']}".lstrip("/") for prefix, entries in listed.items() for e in entries
                 if isinstance(e, dict) and e.get("type") == "blob" and isinstance(e.get("path"), str)]
        paths = [path for path in paths if any(fnmatchcase(path, p) for p in SCHEMA_SOURCES)]
        if not paths:
            return None  # not a recognised Hermes tree: no claim either way
        urls = iter(f"https://raw.githubusercontent.com/{repository}/{sha}/{quote(path)}" for path in paths)
        pending = 0
        for url in islice(urls, 4):
            launch(url)
            pending += 1
        while pending:
            text = receive()
            if text is None:
                return None  # an unread module may hold the marker
            if defines_runtime([text]):
                return False
            pending -= 1
            url = next(urls, None)
            if url is not None:
                launch(url)
                pending += 1
        return True
    except Empty:
        return None


def _github_predates_runtime(repository: str, sha: str, cache_file: Path) -> Optional[bool]:
    """Read an unfetched release without Git writes. Definite verdicts are immutable per SHA;
    unknown verdicts expire so passive cache hits do not repeatedly contact an unreachable GitHub.
    Schema blobs use raw.githubusercontent.com rather than spending the anonymous API quota."""
    known = _read_json(cache_file)
    known = known if isinstance(known, dict) else {}
    cached = known.get(sha)
    if isinstance(cached, bool):
        return cached
    now = time.time()
    retry_at = cached.get("retryAt") if isinstance(cached, dict) else None
    if isinstance(retry_at, (int, float)) and now < retry_at:
        return None
    verdict = _read_runtime_verdict(repository, sha)
    try:
        from utils import atomic_json_write
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(cache_file, {**known, sha: verdict if verdict is not None else
                                      {"retryAt": time.time() + _UPDATE_CHECK_FAILURE_CACHE_SECONDS}})
    except OSError as exc:
        logger.debug("Could not cache the release schema verdict: %s", exc)
    return verdict


def _update_refuses(co: _Checkout, target: str, home: Path) -> bool:
    """The updater's downgrade refusal, asked read-only. An embedded checkout has no git to ask."""
    if co.embedded:
        return False
    from hermes_cli.update_downgrade_guard import would_refuse

    # The budget covers git only: it starts on the first probe, not before would_refuse's ledger
    # scan, which opens session stores and can take seconds on a large home.
    deadline: Optional[float] = None

    def run(args: list[str]) -> Optional[subprocess.CompletedProcess]:
        nonlocal deadline
        now = time.monotonic()
        if deadline is None:
            deadline = now + _GUARD_BUDGET_SECONDS
        remaining = deadline - now
        if remaining < _MIN_PROBE_SECONDS:
            return None  # unknown: spawning git would only be killed
        # bounded_probe_run, not subprocess.run: on Windows `run()`'s post-timeout cleanup calls an
        # unbounded communicate(), and a descendant git.exe holding the captured handles keeps the
        # pipes open — measured 10.1 s of wall time for a 2 s timeout. The guard's budget only means
        # something if the kill is bounded too.
        return _guard_probe_run([co.git, *args], timeout=remaining, cwd=co.root, env=source_git_env())

    def git(*args: str) -> int:
        result = run(list(args))
        return -1 if result is None else result.returncode

    def remote(sha: str) -> Optional[bool]:
        return _github_predates_runtime(co.repository or OFFICIAL_REPOSITORY, sha,
                                        home / "source-checks" / "release-runtime.json")
    return would_refuse(co.root, target, home, git=git, remote=remote, read=lambda args: _stdout(run(args)))


def _stdout(result: Optional[subprocess.CompletedProcess]) -> Optional[str]:
    return result.stdout if result is not None and result.returncode == 0 else None


def _commit_is_local(co: _Checkout, sha: str) -> bool:
    """Whether ``sha``'s commit is in this clone, asked without the promisor walk a lookup of a
    missing commit costs a partial clone (see ``local_presence``). Ancestry probes ask this first."""
    from hermes_cli.update_downgrade_guard import local_presence

    def read(args: list[str]) -> Optional[str]:
        return _stdout(_guard_probe_run([co.git, *args], timeout=5, cwd=co.root, env=source_git_env()))
    return not co.embedded and local_presence(read, sha, ()) != "absent"


def _hold_refused_release(result: dict, co: _Checkout, home: Path) -> None:
    """Hold an offered release `hermes update` refuses (it predates the gateway runtime these session
    stores use). Covers releases off this checkout's history too, which the ancestry-only rollback
    test cannot see. Apply only after caching the release facts: stores can gain runtime history,
    or the only ledgered profile can be removed, between checks."""
    target = result.get("targetSha")
    if result.get("updateAvailable") and target and _update_refuses(co, target, home):
        result.update(updateAvailable=False, behind=0, held="downgrade", rollback=False)


def local_main_tip(root: Path | None = None, git: str = "git") -> tuple[Optional[str], Optional[str]]:
    """``(sha, commit date)`` of the local ``origin/main`` ref, for the banner when the tip probe fails."""
    from hermes_cli.config import get_project_root

    repo = Path(root or get_project_root())
    sha = _git_stdout(["rev-parse", "refs/remotes/origin/main"], cwd=repo, git=git)
    if not sha:
        return None, None

    return sha, _git_stdout(["show", "-s", "--format=%cI", sha], cwd=repo, git=git)


def _resolve_channel(result: dict, channel: str, co: _Checkout, *, forward_only: bool = False):
    """Resolve a release channel's target into ``result``; the SourceTarget, or None on error.

    A target with a pinned commit is final; one without names a branch to follow instead.
    """
    try:
        source_target = resolve_source_target(channel, [co.git] if not co.embedded else None, co.root,
                                              repository=co.repository or OFFICIAL_REPOSITORY,
                                              forward_only=forward_only)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result.update(error="release-unavailable", message=f"Could not resolve the {channel} source channel: {exc}")
        return None
    if source_target.commit:
        target = source_target.commit
        result.pop("branch", None)
        result.update(channel=channel, targetSha=target, updateAvailable=co.head != target,
                      behind=0 if co.head == target else UPDATE_AVAILABLE_NO_COUNT,
                      sourceVersion=source_target.version, buildId=source_target.build_id)
        # Forward-only pins the target to this checkout's own HEAD, newer than the release or of an
        # unknown relation to it. Always present: Desktop names the release only on an explicit
        # False and calls the checkout ahead only on True; a pin nobody proved is None.
        proven = bool(getattr(source_target, "ahead_proven", False))
        result["aheadOfRelease"] = (proven or None) if getattr(source_target, "ahead", False) else False
        # A release HEAD already contains moves the checkout back: Desktop names it a rollback,
        # not a new update. Local ancestry only; an unknown relation stays an update.
        result["rollback"] = bool(co.head and co.head != target and _commit_is_local(co, target) and _git_ok(
            ["merge-base", "--is-ancestor", target, co.head], cwd=co.root, git=co.git))
        if source_target.retired:
            result["retirement"] = {"destination": source_target.channel, "sourceOnly": True}
    return source_target


def _branch_remote(co: _Checkout, selected_branch: str) -> str:
    official_ssh = (co.repository and co.repository.lower() == OFFICIAL_REPOSITORY.lower()
                    and co.origin.lower().startswith(("git@", "ssh://")))
    # The public official repo does not require the user's SSH credentials.
    # Forks must keep their own origin, including its authentication.
    return (f"https://github.com/{OFFICIAL_REPOSITORY}.git"
            if co.embedded or (official_ssh and selected_branch != "main") else "origin")


def _heal_deleted_branch(branch_config_path: Path, desktop_config: dict) -> None:
    """Point the Desktop branch setting back at main after its branch was deleted upstream."""
    # Do not overwrite a concurrent choice made while the network probe ran.
    if _read_json(branch_config_path) == desktop_config:
        from utils import atomic_json_write
        atomic_json_write(branch_config_path, {**desktop_config, "branch": "main"})


def _unhealable_reason(co: _Checkout, branch: str) -> Optional[str]:
    """Why a branch the remote does not advertise must keep its pin; None when healing loses nothing.

    An empty ref advertisement cannot tell "merged and deleted upstream" from "never pushed":
    only a branch that was once published (remote-tracking ref or configured upstream, which
    survives ``fetch --prune``) and whose commits are all in main may be re-pinned to main.
    """
    if co.embedded:
        return None
    local = f"refs/heads/{branch}"
    if not _git_ok(["rev-parse", "--verify", "--quiet", local], cwd=co.root, git=co.git):
        return None  # Nothing in this checkout to abandon.
    if not (_git_ok(["rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{branch}"], cwd=co.root, git=co.git)
            or _git_ok(["config", "--get", f"branch.{branch}.merge"], cwd=co.root, git=co.git)):
        return "never-pushed"
    for base in ("refs/remotes/origin/main", "refs/heads/main"):
        # `git cherry` also treats rebase-merged commits (same patch, new SHA) as merged.
        cherry = _git_run(["cherry", base, local], cwd=co.root, git=co.git, timeout=10)
        if cherry is not None and cherry.returncode == 0:
            return "unmerged" if any(line.startswith("+") for line in cherry.stdout.splitlines()) else None
    return "unmerged"  # Unknown merge state keeps the branch.


def _merge_base_with(co: _Checkout, head: str, refs: list[str]) -> Optional[str]:
    """The newest locally-known commit ``HEAD`` shares with the first resolvable ref.

    Probes never lazy-fetch (``source_git_env``), so a ref this clone has not
    fetched is skipped, not downloaded.
    """
    for ref in refs:
        base = _git_stdout(["merge-base", head, ref], cwd=co.root, git=co.git)
        if base:
            return base
    return None


def _behind_count(co: _Checkout, target: str, branch: Optional[str] = None) -> tuple[int, list[dict]]:
    """``(behind, commits)`` for ``target``: local ancestry first, then the GitHub compare API."""
    if co.head == target or (_commit_is_local(co, target) and _git_ok(
            ["merge-base", "--is-ancestor", target, co.head], cwd=co.root, git=co.git)):
        return 0, []
    if co.repository:
        payload = _github_compare(co.head, target, co.repository)
        ahead = (payload or {}).get("ahead_by")
        if isinstance(ahead, int) and not isinstance(ahead, bool) and ahead >= 0:
            return ahead, (_quiet(lambda: _commits(payload), []) if ahead else [])
        # A fork-only HEAD is a SHA upstream has never seen, so the API cannot
        # compare it. The merge base with the tracked branch does exist upstream:
        # the commits ``target`` gained since it are how far behind HEAD is.
        head = co.head
        if head and not co.embedded:
            refs = [target]
            if branch:
                refs.append(f"refs/remotes/origin/{branch}")
            refs.append("refs/remotes/origin/main")
            base = _merge_base_with(co, head, list(dict.fromkeys(refs)))
            if base and base != co.head:
                payload = _github_compare(base, target, co.repository)
                ahead = (payload or {}).get("ahead_by")
                if isinstance(ahead, int) and not isinstance(ahead, bool) and ahead >= 0:
                    return ahead, (_quiet(lambda: _commits(payload), []) if ahead else [])
    return UPDATE_AVAILABLE_NO_COUNT, []


def _target_commit_date(co: _Checkout, target: str, commits: list) -> Optional[str]:
    # Only read the local object for HEAD: an unfetched release target in a partial clone can
    # trigger a long promisor walk, and a stale refs/remotes tip is never the checked target.
    if target == co.head:
        date = _git_stdout(["show", "-s", "--format=%cI", "HEAD"], cwd=co.root, git=co.git)
        if date:
            return date
    for row in commits:
        if isinstance(row, dict) and row.get("sha") == target:
            at = row.get("at")
            if isinstance(at, (int, float)) and not isinstance(at, bool) and at > 0:
                return datetime.fromtimestamp(at / 1000, tz=UTC).isoformat()
    return None


def _record_upstream_target(result: dict, co: _Checkout, target: Optional[str] = None) -> None:
    """Expose the exact target this check compared against, never a stale local ref."""
    sha = target or result.get("targetSha") or result.get("upstreamSha")
    if not isinstance(sha, str) or not _is_full_sha(sha):
        return
    result["upstreamSha"] = sha
    commits = result.get("commits")
    date = _target_commit_date(co, sha, commits if isinstance(commits, list) else [])
    if date:
        result["upstreamDate"] = date


def _check_branch(result: dict, co: _Checkout, selected_branch: str, *,
                  heal: Optional[tuple[Path, dict]]) -> None:
    """Compare the checkout with ``selected_branch``'s remote tip, falling back to main if it was deleted."""
    result["branch"] = selected_branch
    remote = _branch_remote(co, selected_branch)
    target, missing, failure = _branch_tip(co.repository, selected_branch, co.root, co.git, remote)
    reason = _unhealable_reason(co, selected_branch) if missing and selected_branch != "main" else None
    if reason:
        detail = ("has never been pushed" if reason == "never-pushed"
                  else "is gone from the remote but has commits that are not in main")
        result.update(error="branch-local-only", localOnly=True,
                      message=f"Branch '{selected_branch}' {detail}; keeping it instead of switching to main.")
        # The pinned branch is the one the user keeps working on, so still say how far the upstream
        # main it rebases onto has moved: leaving `behind` unset silences the banner, --version and
        # --check on exactly the carried-commits checkout that needs the notice.
        main_tip, _, _ = _branch_tip(co.repository, "main", co.root, co.git, remote if co.embedded else "origin")
        if main_tip:
            result["behind"], result["commits"] = _behind_count(co, main_tip, "main")
            result["upstreamSha"] = main_tip
        return
    if missing and selected_branch != "main":
        result["branch"] = "main"
        if heal:
            _heal_deleted_branch(*heal)
        target, _, failure = _branch_tip(co.repository, "main", co.root, co.git, remote if co.embedded else "origin")
    if target is None:
        result.update(error="fetch-failed",
                      message=f"Could not resolve the remote branch tip: {failure}" if failure
                      else "Could not resolve the remote branch tip.")
        return
    behind, commits = _behind_count(co, target, result["branch"])
    result["commits"] = commits
    result.update(targetSha=target, behind=behind, updateAvailable=behind != 0)


def check_for_updates(*, install_root: Path | None = None, home: Path | None = None,
                      branch: str | None = None, channel: str | None = None,
                      cache_path: Path | None = None, branch_config_path: Path | None = None,
                      force: bool = False,
                      passive: bool = False, git: str = "git") -> dict:
    """Return a presentation-ready status. Omitted branch follows the current checkout.

    Only the default (running installation) may use HERMES_REVISION. An explicit
    target must never inherit the host process's embedded revision or stamp.
    """
    from hermes_cli.config import get_project_root, require_readable_config_before_write
    from hermes_cli.steward import read_install_stamp
    from hermes_cli.update_channel import (
        channel_config_path,
        channel_record,
        install_id,
        read_channel_config,
        resolve_update_channel,
        rides_default_channel,
    )
    from hermes_cli.release_channels import validate_name

    embedded = (os.environ.get("HERMES_REVISION") or None) if install_root is None else None
    root = Path(install_root if install_root is not None else get_project_root()).resolve()
    raw_home = Path(home if home is not None else get_hermes_home())
    root_cfg_path = channel_config_path(raw_home)
    home = raw_home.resolve()
    result = {"supported": False, "hermesRoot": str(root), "behind": None, "commits": []}
    unsupported = _unsupported_reason(read_install_stamp(root), root,
                                      explicit_root=install_root is not None, embedded=embedded)
    if unsupported:
        return {**result, **unsupported}
    profile_config: dict | None = None
    if passive:
        profile_config = require_readable_config_before_write(home / "config.yaml")
        if (profile_config.get("updates") or {}).get("check") is False:
            return {**result, "reason": "disabled"}
    if profile_config is not None and home == root_cfg_path.parent.resolve():
        channel_config = profile_config
    else:
        channel_config = read_channel_config(raw_home)
    channel = resolve_update_channel(channel_config, root) if channel is None else validate_name(channel)
    forward_only = rides_default_channel(channel_record(channel_config, root), channel, root)
    co = _read_checkout(root, _installed_git(git), embedded)
    desktop_config = _read_json(branch_config_path) if branch_config_path else None
    configured_branch = _configured_branch(desktop_config)
    selected_branch = branch or configured_branch or _checked_out_branch(co.current_branch, "main")
    result.update(supported=True, currentSha=co.head, currentBranch=co.current_branch, dirty=co.dirty)
    if channel != "main":
        result["channel"] = channel
    else:
        result["branch"] = selected_branch
    identity = {"root": str(root), "home": str(home), "head": co.head, "origin": co.origin, "branch": selected_branch,
                "channel": channel, "embedded": embedded, "branchOverride": branch is not None, "channelProtocol": 4,
                "forwardOnly": forward_only}
    cache_file = Path(cache_path) if cache_path is not None else home / "source-checks" / f"{install_id(root)}.json"
    now = time.time()
    cached = None if force else _cached_status(cache_file, identity, now)
    if cached is not None:
        cached = {**cached, "dirty": co.dirty, "currentBranch": co.current_branch}
        if cached.get("channel"):
            _hold_refused_release(cached, co, home)
        _record_upstream_target(cached, co)
        return cached
    result["fetchedAt"] = int(now * 1000)
    source_target = None
    if not _is_full_sha(co.head):
        result.update(error="head-unavailable", message="Could not read the installed revision.")
    elif branch is None:
        source_target = _resolve_channel(result, channel, co, forward_only=forward_only)
        if source_target is not None and not source_target.commit:
            # The record supplies a default, not permission to leave the user's branch.
            selected_branch = configured_branch or _checked_out_branch(co.current_branch, source_target.branch)
    if "error" not in result and (source_target is None or source_target.branch is not None):
        # Only a Desktop-configured branch the caller did not override is healed.
        heal = branch_config_path and not branch and configured_branch == selected_branch
        _check_branch(result, co, selected_branch,
                      heal=(branch_config_path, desktop_config) if heal else None)
    if "error" not in result:
        _record_upstream_target(result, co)
    _write_cache(cache_file, identity, now, result)
    if result.get("channel"):
        _hold_refused_release(result, co, home)
    return result


def _load_home_dotenv(home: Path) -> None:
    """Load *home*'s ``.env`` into this probe process before the credential ladder reads it.

    This entry point is the Desktop's update probe: a bare interpreter that never imports
    ``hermes_cli.main`` (whose import loads the dotenv) and inherits the Electron
    environment, which carries no ``GITHUB_TOKEN``. Without the load the check ran on the
    anonymous 60/hour quota and failed with 403s while the token sat in ``.env`` (#139087).
    A load that fails keeps the anonymous check: the probe must still report a status.
    External secret sources stay off: a slow password-manager helper must not stall a
    background update check that only needs the home ``.env``.
    """
    from hermes_cli.env_loader import load_hermes_dotenv

    try:
        load_hermes_dotenv(hermes_home=home, load_external_secrets=False)
    except Exception:
        logger.debug("home dotenv unavailable to the update probe", exc_info=True)


def main() -> None:
    # Desktop runs this by path when the install has no launcher, so no entry point applied
    # hermes_bootstrap's switch: without it, Windows looks for the bare ``git`` in the checkout
    # before PATH. Set only the switch; the bootstrap's launch work does not belong in a passive check.
    from hermes_platform.host.facts import os_family

    if os_family() == "win32":
        os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")
    import argparse
    import contextlib
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", type=Path, required=True)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--git", default="git")
    parser.add_argument("--branch")
    from hermes_cli.release_channels import validate_name
    parser.add_argument("--channel", type=validate_name)
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--branch-config-path", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--set-channel", type=validate_name,
                        help="Persist this install's channel (the Desktop selector), then report as usual.")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        _load_home_dotenv(args.home)
        if args.set_channel:
            from hermes_constants import set_hermes_home_override
            from hermes_cli.update_channel import set_install_channel

            # The record belongs in the root config.yaml of --home's Hermes root, as the check reads it.
            set_hermes_home_override(args.home)
            set_install_channel(args.set_channel, args.install_root)
            args.force = True
        result = check_for_updates(**{k: v for k, v in vars(args).items() if k != "set_channel"})
    if isinstance(result, dict):
        # Older runtimes reject --set-channel; Desktop offers its selector only on this flag.
        result["channelSelectable"] = True
    print(json.dumps(result))


if __name__ == "__main__":
    main()
