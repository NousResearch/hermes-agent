"""Deliver ``MEDIA:<path>`` files that live inside a remote terminal sandbox (#466).

``validate_media_delivery_path`` only accepts files on the gateway host. When the terminal backend
is ssh / daytona / vercel (any backend that reports its ``_remote_home``), the agent's artifact is
on another filesystem, so the tag was silently dropped. This module pulls the file through the
active environment's ``fetch_file`` into the document cache (already an allowlisted delivery root)
and hands back the host copy. Backends without a known remote home (docker outside its mounts,
modal, plugin sandboxes) still get the conservative any-component denylist, so a ``/root/...`` artifact
there is not fetched — set ``_remote_home`` on the environment to opt in.

The remote path is screened against the same denylist as local deliveries BEFORE any bytes move,
and again after ``readlink -f`` (fail closed when it cannot resolve) — a remote fetch must never
become a bypass of the host denylist. Strict mode (``HERMES_MEDIA_DELIVERY_STRICT``) keeps its
pre-existing behaviour: nothing is fetched, since a fetched copy would land in an allowlisted root
and skip the recency gate strict mode exists for.
"""

from __future__ import annotations

import logging
import os
import posixpath
import re
import uuid
from pathlib import Path, PurePosixPath
from typing import Optional

from agent.file_safety import deny_path_under, is_project_env_basename, relocated_cli_login_files
from gateway.platforms.event import fit_name_component
from gateway.platforms.base import (
    _MEDIA_DELIVERY_DENIED_HOME_SUBPATHS, _MEDIA_DELIVERY_DENIED_PREFIXES, _ROOT_CREDENTIAL_PATHS,
    _credential_home_roots, _delivery_verdict, _docker_env_active, _resolve_path)
from gateway.platforms.docker_media_paths import docker_volume_credential_paths, live_container_mounts

logger = logging.getLogger(__name__)

# Telegram bot uploads cap at 50 MB; the other platforms are in the same range. Independent of
# tools.image_source._MAX_HOST_READ_BYTES (250 MiB, local reads): do not sync the two.
_FETCH_MAX_BYTES = 50 * 1024 * 1024

_DENIED_PREFIXES = tuple(PurePosixPath(p) for p in _MEDIA_DELIVERY_DENIED_PREFIXES)
# Credential dirs under the sandbox home plus the Hermes stores, which live at ``~/.hermes`` there.
_DENIED_HOME_RELATIVE = tuple(PurePosixPath(s) for s in _MEDIA_DELIVERY_DENIED_HOME_SUBPATHS) + tuple(
    PurePosixPath(".hermes", *PurePosixPath(rel.replace(os.sep, "/")).parts) for rel in _ROOT_CREDENTIAL_PATHS)


def _without_profile_dirs(target: PurePosixPath) -> list[PurePosixPath]:
    """Each ``…/.hermes/profiles/<name>/rest`` reading of ``target`` as ``…/.hermes/rest``: a named
    profile keeps the same credential files as the root home, as the host side's
    ``_credential_home_roots`` covers. Every match counts, since an outer one may be the home's own path."""
    parts = target.parts
    return [PurePosixPath(*parts[:i + 1], *parts[i + 3:]) for i in range(len(parts) - 3)
            if parts[i] == ".hermes" and parts[i + 1] == "profiles"]


def remote_path_is_denied(path: str, remote_home: Optional[str]) -> bool:
    """Pure string check (the remote fs can't be stat'd from here) applying the host denylist to a
    sandbox path. Unknown home ⇒ home-relative entries match ANY path component (conservative)."""
    target = PurePosixPath(posixpath.normpath(path))
    if not target.is_absolute():
        return True
    return any(_is_denied(t, remote_home) for t in (target, *_without_profile_dirs(target)))


def _is_denied(target: PurePosixPath, remote_home: Optional[str]) -> bool:
    home = PurePosixPath(posixpath.normpath(remote_home)) if remote_home else None

    def _under(root: PurePosixPath) -> bool:
        return target == root or root in target.parents

    # The sandbox's own home may be a denied system prefix (/root); its credential subpaths are
    # separate, more specific entries — same exception as _path_under_denied_prefix.
    if any(_under(p) for p in _DENIED_PREFIXES if p != home):
        return True
    if home is not None:
        return any(_under(home / rel) for rel in _DENIED_HOME_RELATIVE)
    parts = target.parts
    return any(parts[i:i + len(rel.parts)] == rel.parts
               for rel in _DENIED_HOME_RELATIVE for i in range(len(parts) - len(rel.parts) + 1))


def _is_moved_credential(resolved: str, env) -> bool:
    """True when sandbox path ``resolved`` is a credential file the setup put outside its usual folder. A moved
    or added CLI login is refused under the gateway's own path on every backend: an ssh host can be this machine
    or share its home. A Docker mount can show a store under any name, so there the path is mapped back to the
    host. Only those stores count: other files from a mounted private or system folder (``~/.config/app``,
    ``/var/lib/app``) deliver through the container."""
    target = Path(resolved)
    logins = [*relocated_cli_login_files(), *(home / "cli-logins" for home in _credential_home_roots())]
    if _is_store_file(target, logins):
        return True
    if not _docker_env_active():
        return False
    holding = [(host, container) for host, container in live_container_mounts(env)
               if target == container or container in target.parents]
    deepest = max((len(container.parts) for _, container in holding), default=0)
    paths = [host / target.relative_to(container) for host, container in holding
             if host is not None and len(container.parts) == deepest]
    return any(_is_store_file(p, [*docker_volume_credential_paths(_resolve_path(p)), *logins]) for p in paths)


def _is_store_file(path: Path, stores: list[Path]) -> bool:
    """True when host ``path`` is in one of ``stores`` and no operator setting allows its folder."""
    # Not strict: the sandbox may read a folder that is closed to this process.
    real = _resolve_path(path)
    return real is not None and not _delivery_verdict(real) and any(
        (store := _resolve_path(p, expand=True)) is not None and deny_path_under(real, store) for p in stores)


def _active_remote_env():
    """The live remote BaseEnvironment for the current session, or None (local backend / no env yet).
    Keyed by the session id the turn registered its sandbox under (falls back to the session key)."""
    from agent.prompt_builder import _REMOTE_TERMINAL_BACKENDS, _plugin_backend_is_remote
    from gateway.platforms.base import _tenv
    from gateway.session_context import get_session_env
    from terminal_backends.lifecycle import get_active_env
    backend = _tenv("TERMINAL_ENV", "local").strip().lower()
    if backend not in _REMOTE_TERMINAL_BACKENDS and not _plugin_backend_is_remote(backend):
        return None
    return get_active_env(get_session_env("HERMES_SESSION_ID") or get_session_env("HERMES_SESSION_KEY") or "default")


def fetch_remote_media(path: str) -> Optional[str]:
    """Host path of a validated copy of sandbox file ``path``, or None (never raises). Only fires
    when a remote backend is active; the caller has already failed local validation."""
    from gateway.media_policy import media_delivery_strict
    if media_delivery_strict():
        return None
    env = _active_remote_env()
    if env is None:
        return None
    from gateway.platforms.base import DOCUMENT_CACHE_DIR, _normalize_media_tag_path, validate_media_delivery_path
    from gateway.platforms.base_log_safety import _log_safe_path
    from terminal_backends.environment import FileFetchError

    remote_home = getattr(env, "_remote_home", None)
    candidate = posixpath.normpath(_normalize_media_tag_path(str(path)) or "")
    if candidate == "~" or candidate.startswith("~/"):
        if not remote_home:
            return None
        candidate = posixpath.normpath(posixpath.join(remote_home, candidate[2:]))
    if not candidate.startswith("/") or remote_path_is_denied(candidate, remote_home):
        return None
    try:
        # ``[ -f ]`` in fetch_file follows symlinks, so the link TARGET is what gets screened;
        # an unresolvable path fails closed rather than trusting the unresolved name.
        resolved = env.fetch_realpath(candidate)
        # The copy is renamed below, so the validator's basename rule can't see a sandbox .env.
        if (resolved is None or remote_path_is_denied(resolved, remote_home) or _is_moved_credential(resolved, env)
                or is_project_env_basename(posixpath.basename(resolved))):
            return None
        basename = re.sub(r"[^\w.\-]", "_", posixpath.basename(resolved)) or "file"
        dest = Path(DOCUMENT_CACHE_DIR) / fit_name_component(f"remote_{uuid.uuid4().hex[:12]}_", basename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        env.fetch_file(resolved, dest, max_bytes=_FETCH_MAX_BYTES)
    except FileFetchError as exc:
        logger.warning("Remote media fetch of %s skipped: %s", _log_safe_path(candidate), exc)
        return None
    except Exception:
        logger.warning("Remote media fetch of %s failed", _log_safe_path(candidate), exc_info=True)
        return None
    validated = validate_media_delivery_path(str(dest))
    if not validated:
        dest.unlink(missing_ok=True)
        return None
    logger.info("Fetched remote media %s from the %s sandbox", _log_safe_path(candidate), type(env).__name__)
    return validated
