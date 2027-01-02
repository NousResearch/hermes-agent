"""``updates.repo_url``: choose the Git repository ``hermes update`` pulls from.

Empty (the default) keeps today's behaviour: the checkout's own ``origin`` decides,
and a fork's ``main`` is synced with the official repository. A configured URL is
authoritative: ``hermes update`` points ``origin`` at it before fetching, the
release/channel resolver reads releases from it, and the fork-to-upstream sync is
skipped, so the install follows that repository and nothing else.

Accepted values: ``owner/repo`` (GitHub shorthand), ``https://...``, ``ssh://...``
and scp-style ``git@host:owner/repo.git``. Anything else (including values that
start with ``-`` and could be read as a git option) is rejected with a warning and
the update falls back to the checkout's current ``origin``.
"""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

CONFIG_KEY = "updates.repo_url"
_WARNED: set[str] = set()

_SHORTHAND = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?$")
_HTTPS = re.compile(r"^https://[A-Za-z0-9.-]+(?::\d+)?/[^\s]+$")
_SSH = re.compile(r"^ssh://[^\s@/]+@[A-Za-z0-9.-]+(?::\d+)?/[^\s]+$")
_SCP = re.compile(r"^[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+:[^\s/][^\s]*$")


def normalize_repo_url(value: object) -> Optional[str]:
    """Return a fetchable URL for *value*, ``None`` for empty, ``ValueError`` for invalid."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{CONFIG_KEY} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        return None
    if text.startswith("-") or any(ch.isspace() for ch in text):
        raise ValueError(f"{CONFIG_KEY} is not a valid repository URL")
    match = _SHORTHAND.fullmatch(text)
    if match and match[1] not in {".", ".."} and match[2] not in {".", ".."}:
        return f"https://github.com/{match[1]}/{match[2]}.git"
    if _HTTPS.fullmatch(text) or _SSH.fullmatch(text) or _SCP.fullmatch(text):
        return text
    raise ValueError(
        f"{CONFIG_KEY} must be owner/repo, an https:// URL, an ssh:// URL or git@host:path")


def github_repository(url: Optional[str]) -> Optional[str]:
    """``owner/repo`` when *url* is a github.com repository URL, else ``None``."""
    if not url:
        return None
    from hermes_cli.source_releases import _GITHUB_ORIGIN

    match = _GITHUB_ORIGIN.fullmatch(url.strip())
    return match[1] if match else None


def _same_repo(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False

    ga, gb = github_repository(a), github_repository(b)
    if ga and gb:  # https and ssh spellings of one GitHub repo are the same source
        return ga.lower() == gb.lower()
    return a.strip().rstrip("/") == b.strip().rstrip("/")  # other hosts' paths may be case-sensitive


def _names_source(updates: dict) -> bool:
    values = (updates.get("repo_url"), updates.get("branch"))
    return any(v is not None and not (isinstance(v, str) and not v.strip()) for v in values)


def _updates_section(config: Optional[dict] = None, home: Optional[Path] = None) -> dict:
    """The ``updates`` section naming the update source.

    A profile that leaves both keys blank follows the root config.yaml: one checkout serves every
    profile. The pair is read from one file, so a profile's repository never meets another's branch.
    ``home`` reads another Hermes home than this process's own.
    """
    def section(cfg) -> dict:
        updates = cfg.get("updates") if isinstance(cfg, dict) else None
        return updates if isinstance(updates, dict) else {}

    if config is not None:
        return section(config)
    from hermes_cli.config import load_config, require_readable_config_before_write
    from hermes_cli.update_channel import channel_config_path
    from hermes_constants import get_hermes_home

    active = get_hermes_home()
    if home is None or Path(home).resolve() == active.resolve():
        home, own = active, section(load_config())
    else:
        own = section(require_readable_config_before_write(Path(home) / "config.yaml"))
    root_config = channel_config_path(home)
    if _names_source(own) or root_config.parent.resolve() == Path(home).resolve():
        return own
    return section(require_readable_config_before_write(root_config))


def source_label(origin: Optional[str], target: Optional[str]) -> str:
    """``owner/repo@branch`` for update notices; other hosts keep their URL, never its credentials."""
    clean = re.split(r"[?#]", (origin or "").strip(), maxsplit=1)[0]
    name = github_repository(clean) or re.sub(r"(?<=://)[^/]*@", "", clean)
    return f"{name}@{target}" if name and target else name or target or ""


def configured_repo_url(config: Optional[dict] = None, home: Optional[Path] = None) -> Optional[str]:
    """The validated ``updates.repo_url``, or ``None`` when unset/invalid (never raises)."""
    try:
        return normalize_repo_url(_updates_section(config, home).get("repo_url"))
    except ValueError as exc:
        if str(exc) not in _WARNED:
            _WARNED.add(str(exc))
            print(f"⚠ Ignoring {CONFIG_KEY}: {exc}")
        return None
    except Exception:  # config unreadable: behave as if unset, keep the traceback for debugging
        logger.debug("Could not read %s", CONFIG_KEY, exc_info=True)
        return None


def configured_repository(config: Optional[dict] = None) -> Optional[str]:
    """``owner/repo`` of a configured GitHub source (release lookups need a GitHub repo)."""
    return github_repository(configured_repo_url(config))


def compare_repository() -> tuple[str, ...]:
    """The repository argument for a GitHub commit count: the configured one, else the callee's default."""
    repository = configured_repository()
    return (repository,) if repository else ()


def apply_configured_origin(git_cmd: list[str], root: Path, run=None,
                            config: Optional[dict] = None) -> Optional[str]:
    """Point ``origin`` at ``updates.repo_url``; return the URL when one is configured.

    ``run(git_cmd, args)`` defaults to a plain ``subprocess.run`` in *root*. A failure to
    rewrite the remote exits: continuing would fetch and install from the previous origin.
    """
    url = configured_repo_url(config)
    if url is None:
        return None
    if run is None:
        def run(gc, args):
            return subprocess.run([*gc, *args], cwd=root, capture_output=True, timeout=30,
                                  text=True, encoding="utf-8", errors="replace",
                                  stdin=subprocess.DEVNULL, check=False)
    current = run(git_cmd, ["remote", "get-url", "origin"])
    current_url = (current.stdout or "").strip() if current.returncode == 0 else None
    if _same_repo(current_url, url):
        return url
    verb = ["set-url", "origin", url] if current_url else ["add", "origin", url]
    result = run(git_cmd, ["remote", *verb])
    if result.returncode != 0:
        from hermes_cli.update_cmd_common import _record_stop

        print(f"✗ Could not point origin at {CONFIG_KEY} ({source_label(url, None)}); git exited {result.returncode}")
        print("  No update was applied.")
        _record_stop("fetch_failed")
        raise SystemExit(1)
    print(f"→ Update source changed by {CONFIG_KEY}:")
    print(f"    was: {source_label(current_url, None) or '(no origin)'}")
    print(f"    now: {source_label(url, None)}")
    return url


def resolve_update_origin(git_cmd: list[str], root: Path, *, has_git: bool, run, read_origin, is_fork) -> bool:
    """Apply ``updates.repo_url`` and announce the source; True when the fork-to-official sync applies.

    A configured repository is authoritative: origin follows it and the upstream sync is skipped, so
    nothing else is pulled in. The callables are the updater's own helpers.
    """
    configured = apply_configured_origin(git_cmd, root, run=run) if has_git else None
    origin_url = read_origin(git_cmd, root)
    if not is_fork(origin_url):
        return False
    print("⚠ Updating from fork:" if configured is None
          else "→ Updating from the configured source (updates.repo_url):")
    print(f"  {source_label(origin_url, None)}")
    print()
    return configured is None


def configured_branch(config: Optional[dict] = None, home: Optional[Path] = None) -> str | None:
    """Read a short branch name, never an option, revision expression or refspec."""
    name = _updates_section(config, home).get("branch")
    if name is None or (isinstance(name, str) and not name.strip()):
        return None
    if (not isinstance(name, str) or name in {"HEAD", "@"} or name.startswith(("-", "refs/"))
            or ".." in name or "@{" in name or name.endswith(".")
            or re.search(r"[\s\x00-\x1f\x7f~^:?*\[\\]", name)
            or any(not part or part.startswith(".") or part.endswith(".lock") for part in name.split("/"))):
        raise ValueError("Invalid updates.branch: use a short Git branch name such as dev-test")
    return name


def use_saved_branch(args) -> None:
    """A one-run branch or channel wins over the persistent branch."""
    if getattr(args, "branch", None) or getattr(args, "channel", None):
        return
    try:
        branch = configured_branch()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if branch:
        args.branch = branch
        print(f"→ Update branch: {branch} (updates.branch)")
