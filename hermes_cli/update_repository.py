"""Optional ``updates.repository_url``: use a git mirror only while that key is set.

Missing, null, empty, whitespace-only, or an empty list leaves the update flow
unchanged. A single string keeps the previous one-URL behaviour. A list is tried
in order, and one reachable source is selected once for the whole run. Origin is
not rewritten, so removing the key returns the next update to the previous remotes.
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
    return value is None or value == [] or (isinstance(value, str) and value.strip() == "")


_PROBE_TIMEOUT_SECONDS = 15
_PASSIVE_PROBE_TIMEOUT_SECONDS = 5
_run_local = __import__("threading").local()
_selection_lock = __import__("threading").Lock()
_selection: tuple[tuple[str, ...], object] | None = None
_OFFICIAL_URLS = (
    "https://github.com/NousResearch/hermes-agent.git",
    "https://github.com/NousResearch/hermes-agent",
    "git@github.com:NousResearch/hermes-agent.git",
)


def _run() -> dict:
    state = getattr(_run_local, "state", None)
    if state is None:
        state = {
            "assume_yes": False, "passive": False, "structured": False, "input_fn": None, "checkout_root": None,
        }
        _run_local.state = state
    return state


def bind_repository_run(*, assume_yes: bool = False, passive: bool = False, input_fn=None,
                        structured: bool = False, checkout_root=None) -> None:
    """Start a new selection for this thread. A passive notice does not clear an update's choice."""
    global _selection

    _run_local.state = {
        "assume_yes": assume_yes, "passive": passive, "structured": structured, "input_fn": input_fn,
        "checkout_root": checkout_root,
    }
    if not passive:
        with _selection_lock:
            _selection = None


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


def _validated_entry(value: object, kind: str, *, position: Optional[int]) -> str:
    """Validate one entry. ``position`` is set for a list, and names that entry on error."""
    prefix = f"updates.repository_url entry {position}" if position is not None else "updates.repository_url"
    if not isinstance(value, str) or value.strip() == "":
        raise RepositoryUrlError(f"{prefix} must be an https or ssh git URL")
    if any(ch.isspace() for ch in value) or _CONTROL.search(value) or value.startswith("-"):
        raise RepositoryUrlError(
            f"{prefix} must not contain whitespace, control characters, or start with '-'"
        )
    try:
        return validate_repository_url(normalize_repository_url(value, kind))
    except RepositoryUrlError as exc:
        if position is None:
            raise
        raise RepositoryUrlError(str(exc).replace("updates.repository_url", prefix, 1)) from exc


def configured_repository_urls() -> Optional[list[str]]:
    """Validated clone URLs, or None when the key is unset. Does not touch the network.

    A string returns one URL and keeps the previous error text. A list validates
    every entry before any probe, names a bad entry by position, and drops a
    later exact duplicate after normalisation.
    """
    from hermes_cli.config_effective import load_user_config_effective

    updates = (load_user_config_effective() or {}).get("updates")
    updates = updates if isinstance(updates, dict) else {}
    raw = updates.get("repository_url")
    if _unset(raw):
        _forget_acceptance()
        return None
    kind = configured_repository_type(updates)
    if isinstance(raw, str):
        return [_validated_entry(raw, kind, position=None)]
    if not isinstance(raw, list):
        raise RepositoryUrlError("updates.repository_url must be an https or ssh git URL")
    urls: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw, 1):
        url = _validated_entry(entry, kind, position=index)
        key = _norm(url)
        if key in seen:
            continue
        seen.add(key)
        urls.append(url)
    return urls


def configured_repository_url() -> Optional[str]:
    """The source for this run. A string is returned as before. A list is selected once.

    Reads the user file and managed overlay, not DEFAULT_CONFIG, so a missing
    key stays missing. The type is ignored when the URL is unset. Invalid
    non-empty values raise RepositoryUrlError.
    """
    urls = configured_repository_urls()
    if urls is None:
        return None
    if len(urls) == 1 and _configured_raw_is_string():
        return urls[0]
    return _select_repository(urls)


def _configured_raw_is_string() -> bool:
    from hermes_cli.config_effective import load_user_config_effective

    updates = (load_user_config_effective() or {}).get("updates")
    raw = updates.get("repository_url") if isinstance(updates, dict) else None
    return isinstance(raw, str)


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
    if key != CONFIG_KEY or _unset(value) or value in ("null", '""', "[]"):
        return None
    from hermes_cli.config_effective import load_user_config_effective

    updates = (load_user_config_effective() or {}).get("updates")
    updates = updates if isinstance(updates, dict) else {}
    try:
        kind = configured_repository_type(updates)
    except RepositoryUrlError as exc:
        return str(exc)
    entries: object = value
    if isinstance(value, str) and value.lstrip()[:1] == "[":
        import hermes_yaml as yaml

        try:
            entries = yaml.safe_load(value)
        except yaml.YAMLError:
            return "updates.repository_url list is not valid YAML"
    if isinstance(entries, list):
        if not entries:
            return None
        try:
            for index, entry in enumerate(entries, 1):
                _validated_entry(entry, kind, position=index)
        except RepositoryUrlError as exc:
            return str(exc)
        return None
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


def _accepted_urls() -> list[str]:
    try:
        lines = _accepted_path().read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return []
    return [line.strip() for line in lines if line.strip()]


def _already_accepted(url: str) -> bool:
    wanted = _norm(url)
    return any(_norm(item) == wanted for item in _accepted_urls())


def _remember(url: str) -> None:
    path = _accepted_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = [item for item in _accepted_urls() if _norm(item) != _norm(url)]
    kept.append(url)
    path.write_text("".join(item + "\n" for item in kept), encoding="utf-8")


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
    if _norm(url) in {_norm(item) for item in _OFFICIAL_URLS}:
        print("  This repository is set in updates.repository_url. It is the official Hermes repository.")
    else:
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


def _deny_network(env: dict) -> dict:
    """Key is set, but no source is selected. Local git still runs; origin cannot be reached."""
    pairs = [("protocol.allow", "never")]
    start = int(env.get("GIT_CONFIG_COUNT") or 0)
    for offset, (key, value) in enumerate(pairs):
        env[f"GIT_CONFIG_KEY_{start + offset}"] = key
        env[f"GIT_CONFIG_VALUE_{start + offset}"] = value
    env["GIT_CONFIG_COUNT"] = str(start + len(pairs))
    env["GIT_ALLOW_PROTOCOL"] = ""
    return env


def redirect_git_env(base, cwd, *, select: bool = True) -> dict:
    """Environment that sends origin and promisor fetches to the configured repository.

    ``url.<mirror>.insteadOf=<stored URL>`` replaces the destination for this process.
    The stored URL, which may contain credentials, stays in the environment and is
    not placed in argv. Unset key: ``base`` is returned unchanged. A set key with no
    selected source denies network protocols so origin is not contacted.
    """
    env = dict(base)
    try:
        urls = configured_repository_urls()
    except RepositoryUrlError:
        return _deny_network(env)
    if urls is None:
        return env
    if cwd is None:
        return env
    try:
        if _configured_raw_is_string():
            url = urls[0]
        elif select:
            url = _select_repository(urls)
        else:
            url = _cached_selection(urls)
    except RepositoryUrlError:
        return _deny_network(env)
    if url is None:
        return _deny_network(env)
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


def _probe_text(stderr: str) -> str:
    """Drop the URL and remote helper lines so a path cannot look like a failure reason."""
    kept = []
    for line in (stderr or "").splitlines():
        if line.lower().startswith("remote:"):
            continue
        line = re.sub(r"https?://[^\s']+", "", line)
        line = re.sub(r"git@[^\s']+", "", line)
        kept.append(line)
    return "\n".join(kept).lower()


def classify_probe_failure(stderr: str, *, timed_out: bool = False) -> tuple[str, bool]:
    """``(reason, unreachable)``. Only unreachable failures may move to the next source.

    Matching uses the C locale. An error that is not clearly unreachable stops the update.
    """
    if timed_out:
        return "timed out", True
    text = _probe_text(stderr)
    if any(token in text for token in (
        "ssl certificate problem", "server certificate verification failed",
        "server verification failed", "certificate verify failed",
        "unable to get local issuer certificate", "certificate signer not trusted",
        "self signed certificate", "self-signed certificate",
        "certificate is not trusted", "certificate issuer is unknown",
        "gnutls_handshake", "tls handshake",
    )):
        return "TLS certificate verification failed", False
    if "response 407" in text or "http code 407" in text or "proxy authentication" in text:
        return "proxy authentication required (407)", False
    if any(token in text for token in (
        "authentication failed", "could not read username", "invalid username or password",
        "returned error: 401", "http 401", "access denied", "permission denied (",
    )):
        return "authentication failed", False
    if ("host key verification failed" in text or "remote host identification has changed" in text
            or "no host key is known" in text or "host key is known" in text):
        return "SSH host key verification failed", False
    if "returned error: 404" in text or "http 404" in text or ("repository" in text and "not found" in text):
        return "repository not found", False
    if any(token in text for token in (
        "could not resolve host", "name or service not known", "nodename nor servname",
        "temporary failure in name resolution", "no address associated with hostname",
        "could not resolve proxy",
    )):
        return "DNS lookup failed" if "proxy" not in text else "proxy DNS lookup failed", True
    if "no route to host" in text:
        return "no route to host", True
    if "network is unreachable" in text:
        return "network is unreachable", True
    if "connection refused" in text or "failed to connect" in text or "couldn't connect to server" in text:
        return "connection refused", True
    if "connection reset" in text or "recv failure" in text:
        return "connection reset", True
    if "connection timed out" in text or "operation timed out" in text or "timed out" in text:
        return "timed out", True
    if "connect tunnel failed" in text or "from proxy after connect" in text:
        if "407" in text:
            return "proxy authentication required (407)", False
        return "proxy refused the tunnel", True
    if re.search(r"returned error: 5\d\d", text) or re.search(r"http 5\d\d", text) or "rpc failed; http 5" in text:
        return "HTTP 5xx", True
    if "returned error: 403" in text or "http 403" in text:
        return "authentication failed", False
    return "unreachable status could not be classified", False


def _git_config_get(key: str) -> str:
    """Read one git config value. Uses the Hermes checkout when the run named one."""
    root = _run().get("checkout_root")
    env = dict(os.environ)
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(name, None)
    result = subprocess.run(
        ["git", "config", "--get", key], cwd=root, env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace", check=False, timeout=10, stdin=subprocess.DEVNULL,
    )
    return (result.stdout or "").strip()


def _shell_quote(path: str) -> str:
    """Quote a GIT_SSH program path for GIT_SSH_COMMAND. Backslashes stay literal."""
    return "'" + path.replace("'", "'\\''") + "'"


def _ssh_program(command: str) -> str:
    text = command.strip()
    if text[:1] in {"'", '"'}:
        end = text.find(text[0], 1)
        token = text[1:end] if end != -1 else text[1:]
    else:
        token = text.split()[0] if text else "ssh"
    return token.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _ssh_variant(command: str, env: dict) -> str:
    variant = (env.get("GIT_SSH_VARIANT") or _git_config_get("ssh.variant")).strip().lower()
    if variant:
        return variant
    program = _ssh_program(command)
    if program in {"plink", "plink.exe"}:
        return "plink"
    if program in {"tortoiseplink", "tortoiseplink.exe"}:
        return "tortoiseplink"
    if program in {"ssh", "ssh.exe", "ssh.bat"}:
        return "ssh"
    return "simple"


def _probe_ssh_command(env: dict, connect: int) -> Optional[str]:
    """GIT_SSH_COMMAND for the probe, or None to leave git's own SSH choice unchanged."""
    if env.get("GIT_SSH_COMMAND"):
        command = env["GIT_SSH_COMMAND"]
    elif env.get("GIT_SSH"):
        command = _shell_quote(env["GIT_SSH"])
    else:
        configured = _git_config_get("core.sshCommand")
        command = configured or "ssh"
    variant = _ssh_variant(command, env)
    lowered = command.lower()
    if variant == "ssh":
        if "batchmode" not in lowered:
            command = f"{command} -o BatchMode=yes -o ConnectTimeout={connect}"
        return command
    if variant == "plink":
        if "-batch" not in lowered:
            command = f"{command} -batch"
        return command
    if env.get("GIT_SSH") and not env.get("GIT_SSH_COMMAND"):
        return command
    return None


def _probe_source(url: str) -> tuple[bool, str, bool]:
    """``(ok, reason, unreachable)`` from one bounded ``git ls-remote``."""
    from hermes_constants import get_hermes_home

    env = mirror_git_env()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    timeout = _PASSIVE_PROBE_TIMEOUT_SECONDS if _run()["passive"] else _PROBE_TIMEOUT_SECONDS
    connect = max(1, timeout - 2)
    ssh = _probe_ssh_command(env, connect)
    if ssh is not None:
        env["GIT_SSH_COMMAND"] = ssh
    try:
        result = subprocess.run(
            ["git", *GIT_PROTOCOL_ARGS, "ls-remote", "--exit-code", "--", url, "HEAD"],
            cwd=get_hermes_home(), capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env, stdin=subprocess.DEVNULL, check=False,
        )
    except subprocess.TimeoutExpired:
        reason, unreachable = classify_probe_failure("", timed_out=True)
        return False, reason, unreachable
    except OSError as exc:
        return False, redact_url(str(exc)) or "git ls-remote could not run", False
    if result.returncode == 0:
        return True, "", False
    detail = (result.stderr or result.stdout or "").strip()
    reason, unreachable = classify_probe_failure(detail)
    return False, reason, unreachable


def _checkout_origin() -> Optional[str]:
    """Origin of the Hermes checkout, not the repository the shell happens to be in."""
    root = _run().get("checkout_root")
    if root is None:
        return None
    env = dict(os.environ)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(key, None)
    result = subprocess.run(
        ["git", "config", "--get", "remote.origin.url"], cwd=root, env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace", check=False, timeout=10, stdin=subprocess.DEVNULL,
    )
    text = (result.stdout or "").strip()
    return text or None


def _cached_selection(urls: list[str]) -> Optional[str]:
    key = tuple(urls)
    with _selection_lock:
        if _selection is None or _selection[0] != key:
            return None
        if isinstance(_selection[1], str):
            return _selection[1]
        failure = _selection[1]
        if isinstance(failure, BaseException):
            raise failure
        raise RepositoryUrlError("No configured update repository is reachable")


def _confirm_fallback(url: str) -> None:
    """A fallback the user has not accepted needs a prompt, or ``--yes``."""
    origin = _checkout_origin()
    if (origin and _norm(origin) == _norm(url)) or _already_accepted(url):
        _remember(url)
        return
    state = _run()
    if state["passive"] or state["structured"]:
        raise RepositoryUrlError(
            "The reachable update source has not been confirmed. Run hermes update interactively, or pass --yes."
        )
    confirm_source_change(origin, url, assume_yes=bool(state["assume_yes"]), input_fn=state["input_fn"])


def _select_repository(urls: list[str]) -> str:
    """Pick the first reachable list entry and keep it for the rest of this run."""
    global _selection

    key = tuple(urls)
    cached = _cached_selection(urls)
    if cached is not None:
        return cached
    skipped: list[str] = []
    state = _run()
    passive = bool(state["passive"] or state["structured"])
    for index, url in enumerate(urls, 1):
        ok, reason, unreachable = _probe_source(url)
        if ok:
            if index > 1:
                _confirm_fallback(url)
            if not passive:
                for line in skipped:
                    print(line)
                print(f"→ Using update source {index}: {redact_url(url)}")
            with _selection_lock:
                _selection = (key, url)
            return url
        line = f"⚠ Skipped update source {index} ({redact_url(url)}): {reason}"
        if not unreachable:
            if not passive:
                print(f"✗ Update source {index} ({redact_url(url)}) failed: {reason}")
            error = RepositoryUrlError(
                f"Update source {index} ({redact_url(url)}) failed: {reason}. Later sources were not tried."
            )
            with _selection_lock:
                _selection = (key, error)
            raise error
        skipped.append(line)
    if not passive:
        print("✗ No configured update repository is reachable:")
        for line in skipped:
            print(f"  {line}")
    detail = "; ".join(skipped) if skipped else "no sources"
    error = RepositoryUrlError(f"No configured update repository is reachable: {detail}")
    with _selection_lock:
        _selection = (key, error)
    raise error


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
