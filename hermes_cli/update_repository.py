"""Optional ``updates.repository_url``: use a git mirror only while that key is set.

Missing, null, empty, or whitespace-only leaves the update flow unchanged.
A valid URL is fetched directly. Origin is not rewritten, so removing the key
returns the next update to the previous remotes. An invalid or unreachable URL
stops the update and does not fall back to GitHub.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from hermes_cli.update_channel import STABLE_TAG_RE, is_canary_tag

CONFIG_KEY = "updates.repository_url"
TYPE_KEY = "updates.repository_type"
_ALLOWED_TYPES = ("git", "gitlab")
_ACCEPT_FILE = ".update_repository_accepted"
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_HTTPS = re.compile(
    r"^https://(?P<host>[A-Za-z0-9.-]+)(?::(?P<port>[0-9]{1,5}))?(?P<path>/[A-Za-z0-9._~/-]+)$"
)
_SSH = re.compile(
    r"^ssh://(?:(?P<user>[A-Za-z0-9._-]+)@)?(?P<host>[A-Za-z0-9.-]+)"
    r"(?::(?P<port>[0-9]{1,5}))?(?P<path>/[A-Za-z0-9._~/-]+)$"
)
_SCP = re.compile(r"^(?P<user>[A-Za-z0-9._-]+)@(?P<host>[A-Za-z0-9.-]+):(?P<path>[A-Za-z0-9._~/-]+)$")
_USERINFO = re.compile(r"(?i)\b((?:https|ssh)://)([^/@\s]+)@")

GIT_PROTOCOL_ARGS = (
    "-c", "protocol.allow=never",
    "-c", "protocol.https.allow=always",
    "-c", "protocol.ssh.allow=always",
    "-c", "protocol.http.allow=never",
    "-c", "protocol.git.allow=never",
    "-c", "protocol.file.allow=never",
    "-c", "protocol.ext.allow=never",
    "-c", "http.followRedirects=false",
    "-c", "fetch.recurseSubmodules=false",
)


class RepositoryUrlError(ValueError):
    """The configured update repository URL is set but not allowed."""


def redact_url(url: str) -> str:
    """Hide userinfo in a URL before it is printed or logged."""
    return _USERINFO.sub(r"\1***@", url or "")


def _unset(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def validate_repository_url(value: object) -> str:
    """Return a usable https or ssh git URL, else raise.

    Callers treat missing, null, empty, and whitespace-only as unset before
    calling this. Those values are not errors.
    """
    if not isinstance(value, str):
        raise RepositoryUrlError("updates.repository_url must be an https or ssh git URL")
    if value.startswith("-") or _CONTROL.search(value) or any(ch.isspace() for ch in value):
        raise RepositoryUrlError(
            "updates.repository_url must not contain whitespace, control characters, or start with '-'"
        )
    lowered = value.lower()
    if lowered.startswith(("http://", "git://", "file://", "ext::")) or "::" in value.split("/", 1)[0]:
        raise RepositoryUrlError("updates.repository_url accepts only https:// and ssh URLs")
    https = value.lower().startswith("https://")
    if https and "@" in value.split("://", 1)[-1].split("/", 1)[0]:
        raise RepositoryUrlError(
            "updates.repository_url must not embed credentials; use a git credential helper or SSH keys"
        )
    if _HTTPS.fullmatch(value) or _SSH.fullmatch(value) or _SCP.fullmatch(value):
        return value
    if "://" in value and "@" in urlsplit(value).netloc:
        raise RepositoryUrlError(
            "updates.repository_url must not embed credentials; use a git credential helper or SSH keys"
        )
    raise RepositoryUrlError(
        "updates.repository_url must be https://host/path, ssh://host/path, or git@host:path"
    )


def configured_repository_type(updates: Optional[dict] = None) -> str:
    """``git`` or ``gitlab``. Missing, null, empty, and whitespace mean ``git``.

    The type is read only when a URL is set. Callers that have no URL ignore it.
    """
    if updates is None:
        from hermes_cli.config_effective import load_user_config_effective

        loaded = (load_user_config_effective() or {}).get("updates")
        updates = loaded if isinstance(loaded, dict) else {}
    raw = updates.get("repository_type")
    if _unset(raw):
        return "git"
    if not isinstance(raw, str):
        raise RepositoryUrlError("updates.repository_type must be git or gitlab")
    kind = raw.strip().lower()
    if kind not in _ALLOWED_TYPES:
        raise RepositoryUrlError("updates.repository_type must be git or gitlab")
    return kind


def normalize_repository_url(value: str, kind: str) -> str:
    """Return the clone URL. ``gitlab`` also accepts a pasted project web URL."""
    if kind != "gitlab":
        return value
    text = value.strip()
    if "://" not in text:
        return text
    parts = urlsplit(text)
    path = parts.path or ""
    marker = path.find("/-/")
    if marker != -1:
        path = path[:marker]
    path = path.rstrip("/")
    if path and not path.endswith(".git"):
        path += ".git"
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    userinfo = ""
    if parts.username is not None:
        userinfo = parts.username
        if parts.password is not None:
            userinfo += f":{parts.password}"
        userinfo += "@"
    return f"{parts.scheme}://{userinfo}{host}{path}"


def _looks_like_gitlab_web_url(value: str) -> bool:
    if "://" not in value:
        return False
    parts = urlsplit(value)
    path = parts.path or ""
    return "/-/" in path or bool(parts.query) or bool(parts.fragment)


def configured_repository_url() -> Optional[str]:
    """Validated clone URL only when the owner config actually sets one. Otherwise None.

    Reads the user file and managed overlay, not DEFAULT_CONFIG, so a missing
    key stays missing. The type is ignored when the URL is unset. Invalid
    non-empty values raise RepositoryUrlError.
    """
    from hermes_cli.config_effective import load_user_config_effective

    updates = (load_user_config_effective() or {}).get("updates")
    updates = updates if isinstance(updates, dict) else {}
    raw = updates.get("repository_url")
    if _unset(raw):
        _forget_acceptance()
        return None
    kind = configured_repository_type(updates)
    if not isinstance(raw, str):
        raise RepositoryUrlError("updates.repository_url must be an https or ssh git URL")
    if any(ch.isspace() for ch in raw) or _CONTROL.search(raw) or raw.startswith("-"):
        raise RepositoryUrlError(
            "updates.repository_url must not contain whitespace, control characters, or start with '-'"
        )
    return validate_repository_url(normalize_repository_url(raw, kind))


def config_set_refusal(key: str, value: str) -> Optional[str]:
    """Refusal text for ``hermes config set``, or None when this key may be written."""
    if key == "display.language":
        from hermes_cli.config_language import display_language_error

        return display_language_error(value)
    if key == TYPE_KEY:
        if _unset(value) or value in ("null", '""'):
            return None
        if value.strip().lower() not in _ALLOWED_TYPES:
            return "updates.repository_type must be git or gitlab"
        return None
    if key != CONFIG_KEY or _unset(value) or value in ("null", '""'):
        return None
    from hermes_cli.config_effective import load_user_config_effective

    updates = (load_user_config_effective() or {}).get("updates")
    updates = updates if isinstance(updates, dict) else {}
    try:
        kind = configured_repository_type(updates)
    except RepositoryUrlError as exc:
        return str(exc)
    if kind != "gitlab" and isinstance(value, str) and _looks_like_gitlab_web_url(value):
        return "Set updates.repository_type to gitlab before saving a GitLab project web URL"
    try:
        validate_repository_url(normalize_repository_url(value, kind))
    except RepositoryUrlError as exc:
        return str(exc)
    return None


def mirror_git_env(base: Optional[dict] = None) -> dict[str, str]:
    """Git env for a configured mirror: prompts off, TLS verification left on."""
    env = dict(base if base is not None else os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "Never"
    env["GIT_ALLOW_PROTOCOL"] = "https:ssh"
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(key, None)
    env.pop("GIT_SSL_NO_VERIFY", None)
    return env


def _norm(url: str) -> str:
    return url.strip().rstrip("/").removesuffix(".git")


def _accepted_path() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _ACCEPT_FILE


def _forget_acceptance() -> None:
    """Drop the confirmation marker once the key is gone, so it cannot steer a later update."""
    try:
        _accepted_path().unlink(missing_ok=True)
    except OSError:
        pass


def _already_accepted(url: str) -> bool:
    try:
        return _norm(_accepted_path().read_text(encoding="utf-8-sig")) == _norm(url)
    except OSError:
        return False


def _remember(url: str) -> None:
    path = _accepted_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(url + "\n", encoding="utf-8")


def _ask(prompt: str, input_fn) -> str:
    try:
        raw = input_fn(prompt, "n") if input_fn is not None else input(prompt)
        return raw.strip().lower()
    except (EOFError, KeyboardInterrupt, UnicodeDecodeError):
        print()
        return "n"


def confirm_source_change(origin_url: Optional[str], url: str, *, assume_yes: bool, input_fn=None) -> None:
    """Show the configured source and confirm the first time it differs from origin."""
    print(f"→ Update source: {redact_url(url)}")
    print("  This repository is set in updates.repository_url. It is not the official Hermes repository.")
    if (origin_url and _norm(origin_url) == _norm(url)) or _already_accepted(url):
        _remember(url)
        return
    if origin_url:
        print(f"  Current origin: {redact_url(origin_url)}")
    if assume_yes:
        print("  --yes: accepting the configured update source for this install.")
        _remember(url)
        return
    if input_fn is None and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("✗ The update source changed. Re-run interactively, or pass --yes to accept updates.repository_url.")
        raise SystemExit(1)
    if _ask("Fetch updates from this repository? [y/N] ", input_fn) not in {"y", "yes"}:
        print("✗ Update stopped. Remotes were not changed.")
        raise SystemExit(1)
    _remember(url)


def confirm_unrelated_history(git_cmd, root: Path, target_ref: str, *, assume_yes: bool, input_fn=None) -> None:
    """Require confirmation when a configured mirror shares no history with HEAD."""
    try:
        if configured_repository_url() is None:
            return
    except RepositoryUrlError:
        return
    probe = subprocess.run(
        [*git_cmd, "merge-base", "HEAD", target_ref], cwd=root, capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=mirror_git_env(), check=False, timeout=30,
    )
    if probe.returncode == 0 and (probe.stdout or "").strip():
        return
    print("⚠ This checkout shares no common history with the configured update repository.")
    print("  Local commits stay reachable from a backup ref; they are not discarded silently.")
    if assume_yes:
        return
    if input_fn is None and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("✗ Unrelated history. Re-run interactively, or pass --yes to continue.")
        raise SystemExit(1)
    if _ask("Continue with unrelated history? [y/N] ", input_fn) not in {"y", "yes"}:
        print("✗ Update stopped. Local commits were left in place.")
        raise SystemExit(1)


def announce_update_origin(origin_url: Optional[str], *, assume_yes: bool, is_fork: bool) -> bool:
    """Print the usual fork notice, or the configured source. Returns whether fork sync still applies.

    Unset key: same output and the same ``is_fork`` the caller already computed.
    Set key: confirm, do not rewrite remotes, and skip the official upstream sync.
    """
    try:
        url = configured_repository_url()
    except RepositoryUrlError as exc:
        print(f"✗ {exc}")
        raise SystemExit(1) from exc
    if url is None:
        if is_fork:
            print("⚠ Updating from fork:")
            print(f"  {origin_url}")
            print()
        return is_fork
    confirm_source_change(origin_url, url, assume_yes=assume_yes)
    return False


def history_fetch_remote_args() -> list[str]:
    """Remote arguments for the shallow-history and tag refresh fetch.

    Always ``["origin"]``. When the key is set, the process environment redirects
    that name to the configured repository, so ``.git/config`` is not rewritten.
    """
    return ["origin"]


def stored_remote_url(git_cmd, cwd: Path, remote: str = "origin") -> Optional[str]:
    """The URL stored in config, not the insteadOf rewrite ``remote get-url`` returns."""
    result = subprocess.run(
        [*git_cmd, "config", "--get", f"remote.{remote}.url"], cwd=cwd, capture_output=True,
        text=True, encoding="utf-8", errors="replace", check=False, timeout=30,
    )
    text = (result.stdout or "").strip()
    return text or None


def _config_lines(git_cmd, cwd: Path, key: str) -> list[str]:
    result = subprocess.run(
        [*git_cmd, "config", "--get-all", key], cwd=cwd, capture_output=True,
        text=True, encoding="utf-8", errors="replace", check=False, timeout=30,
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _stored_urls(git_cmd, cwd: Path) -> list[str]:
    """Origin URLs, plus upstream URLs when upstream is a promisor remote."""
    urls = _config_lines(git_cmd, cwd, "remote.origin.url")
    promisor = _config_lines(git_cmd, cwd, "remote.upstream.promisor")
    if promisor and promisor[-1].lower() == "true":
        urls.extend(_config_lines(git_cmd, cwd, "remote.upstream.url"))
    return list(dict.fromkeys(urls))


def redirect_git_env(base, cwd) -> dict:
    """Environment that sends origin and promisor fetches to the configured repository.

    ``url.<mirror>.insteadOf=<stored URL>`` replaces the destination for this process.
    The stored URL, which may contain credentials, stays in the environment and is
    not placed in argv. Unset key: ``base`` is returned unchanged.
    """
    env = dict(base)
    try:
        url = configured_repository_url()
    except RepositoryUrlError:
        return env
    if url is None or cwd is None:
        return env
    stored = _stored_urls(["git"], Path(cwd))
    if not stored:
        return env
    pairs = [
        ("protocol.allow", "never"),
        ("protocol.https.allow", "always"),
        ("protocol.ssh.allow", "always"),
        ("protocol.http.allow", "never"),
        ("protocol.git.allow", "never"),
        ("protocol.file.allow", "never"),
        ("protocol.ext.allow", "never"),
        ("http.followRedirects", "false"),
        ("fetch.recurseSubmodules", "false"),
    ]
    pairs.extend((f"url.{url}.insteadOf", item) for item in stored)
    start = int(env.get("GIT_CONFIG_COUNT") or 0)
    for offset, (key, value) in enumerate(pairs):
        env[f"GIT_CONFIG_KEY_{start + offset}"] = key
        env[f"GIT_CONFIG_VALUE_{start + offset}"] = value
    env["GIT_CONFIG_COUNT"] = str(start + len(pairs))
    env["GIT_ALLOW_PROTOCOL"] = "https:ssh"
    return env


def promisor_origin_override() -> tuple[str, ...]:
    """Kept empty: ``-c remote.origin.url`` appends a URL and does not replace origin."""
    return ()


def mirror_runtime_verdict(git_cmd, root: Path, sha: str) -> Optional[bool]:
    """Whether ``sha`` predates the gateway runtime, using local objects or the configured repository.

    True: schema sources are present and none define the runtime ledger.
    False: the ledger marker is present.
    None: the answer is unknown. Callers keep the guard's existing unknown handling.
    GitHub is not contacted.
    """
    from hermes_cli.update_downgrade_guard import SCHEMA_SOURCES, _RUNTIME_SCHEMA_MARKER

    url = configured_repository_url()
    if url is None or not re.fullmatch(r"[0-9a-f]{40}", sha):
        return None
    present = subprocess.run(
        [*git_cmd, "cat-file", "-e", f"{sha}^{{commit}}"], cwd=root, capture_output=True,
        env=mirror_git_env(), check=False, timeout=30,
    )
    if present.returncode != 0:
        fetched = subprocess.run(
            [*git_cmd, "fetch", "--no-tags", "--no-recurse-submodules", "origin", sha],
            cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=redirect_git_env(mirror_git_env(), root), check=False, timeout=120,
        )
        if fetched.returncode != 0:
            return None
    grep = subprocess.run(
        [*git_cmd, "grep", "-q", "-F", _RUNTIME_SCHEMA_MARKER, sha, "--", *SCHEMA_SOURCES],
        cwd=root, capture_output=True, env=mirror_git_env(), check=False, timeout=30,
    )
    if grep.returncode == 0:
        return False
    if grep.returncode == 1:
        return True
    return None


def configured_fetch_args(depth_args: list[str], refspec: str) -> Optional[list[str]]:
    """Fetch argv for the configured URL, or None when the key is unset.

    The refspec writes the same tracking ref the default fetch writes. The URL
    is passed after ``--``. Origin's stored URL is left unchanged.
    """
    if configured_repository_url() is None:
        return None
    return ["fetch", "--no-recurse-submodules", *depth_args, "origin", refspec]


def apply_fetch_args(release_sha, target_is_head, target_ref, branch: str) -> Optional[list[str]]:
    """Fetch argv for ``hermes update``. Unset key returns today's argv exactly."""
    if release_sha and target_is_head:
        return None
    if release_sha:
        default = ["fetch", "--no-tags", "origin", target_ref]
        refspec = target_ref
    else:
        from hermes_cli.update_cmd_check import tracking_refspec

        refspec = tracking_refspec("origin", branch)
        default = ["fetch", "origin", refspec]
    if configured_repository_url() is None:
        return default
    # Same remote name as today. redirect_git_env sends origin to the configured repository.
    return default


def ls_remote(git_cmd, root: Path, url: str, *refs: str) -> subprocess.CompletedProcess:
    """``git ls-remote`` of the configured URL. Does not try another host."""
    return subprocess.run(
        [*git_cmd, *GIT_PROTOCOL_ARGS, "ls-remote", "--", url, *refs],
        cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, env=mirror_git_env(), check=False,
    )


def resolve_mirror_release(channel: str, git_cmd, root: Path, url: str) -> tuple[str, str]:
    """Latest stable or canary tag on the mirror. No GitHub API, and no fallback."""
    if channel not in ("stable", "canary"):
        raise RepositoryUrlError(
            f"Channel {channel} needs the official release host; "
            "updates.repository_url can serve stable, canary, or main"
        )
    result = ls_remote(git_cmd or ["git"], root, url, "refs/tags/*")
    if result.returncode != 0:
        lines = (result.stderr or "git ls-remote failed").strip().splitlines()
        detail = redact_url(lines[-1] if lines else "git ls-remote failed")
        raise RepositoryUrlError(f"Could not read tags from the configured repository: {detail}")
    peeled: dict[str, str] = {}
    direct: dict[str, str] = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].startswith("refs/tags/"):
            continue
        name = parts[1][len("refs/tags/"):]
        if name.endswith("^{}"):
            peeled[name[:-3]] = parts[0]
        else:
            direct[name] = parts[0]
    chosen = [
        name for name in direct
        if (channel == "stable" and STABLE_TAG_RE.fullmatch(name))
        or (channel == "canary" and is_canary_tag(name))
    ]
    if not chosen:
        raise RepositoryUrlError(
            f"The configured repository has no {channel} release tag. "
            "Push the matching tags to the mirror, or select the main channel."
        )
    tag = max(chosen, key=lambda name: tuple(int(part) for part in name[1:].split("."))) if channel == "stable" else max(chosen)
    commit = peeled.get(tag, direct[tag])
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RepositoryUrlError(f"Tag {tag} on the configured repository did not resolve to a commit")
    return tag, commit


def mirror_branch_tip(git_cmd, root: Path, branch: str) -> tuple[Optional[str], Optional[str]]:
    """``(sha, error)`` for ``branch`` on the configured repository."""
    url = configured_repository_url()
    if url is None:
        return None, None
    result = ls_remote(git_cmd, root, url, f"refs/heads/{branch}")
    if result.returncode != 0:
        lines = (result.stderr or "").strip().splitlines()
        detail = redact_url(lines[-1] if lines else "git ls-remote failed")
        return None, f"Could not read {branch} from the configured repository: {detail}"
    sha = result.stdout.split()[0] if result.stdout.strip() else ""
    if re.fullmatch(r"[0-9a-f]{40}", sha):
        return sha, None
    return None, f"The configured repository has no branch {branch}."
