"""Managed-files policy for the dashboard file browser: root resolution, path containment, entry metadata.
"""

import errno
import logging
import mimetypes
import os
import re
import secrets
import stat
import urllib.request
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from fastapi import HTTPException, Request
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

from utils.files import atomic_write_bytes, default_new_file_mode

logger = logging.getLogger(__name__)

_MANAGED_FILES_ROOT_ENV = "HERMES_DASHBOARD_FILES_ROOT"
_HOSTED_MANAGED_FILES_ROOT = Path("/opt/data")


@dataclass(frozen=True)
class ManagedFilesPolicy:
    default_path: Path
    locked_root: Path | None
    can_change_path: bool


def _resolve_fs_candidate(raw: str, *, cwd: str | None = None) -> Path:
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        base = Path(cwd).expanduser() if cwd is not None else Path.cwd()
        if not base.is_absolute():
            raise HTTPException(status_code=400, detail="Session working directory is unavailable")
        candidate = base / candidate
    return candidate.resolve(strict=False)


def _decoded_candidate(raw: str, *, cwd: str | None = None) -> Path | None:
    """``raw`` percent-decoded once and resolved, or None when decoding adds a dot-segment.

    The decode rescues a name that arrived encoded twice (issue #103425). A ``.`` or ``..`` it
    produces (``..%2f``, ``%2e%2e/``) would move the lookup out of the folder the caller named."""
    decoded = urllib.parse.unquote(raw)
    separators = r"[\\/]" if os.name == "nt" else "/"

    def dot_segments(path: str) -> int:
        return sum(segment in (".", "..") for segment in re.split(separators, path))

    if dot_segments(decoded) > dot_segments(raw):
        return None
    return _resolve_fs_candidate(decoded, cwd=cwd)


def _file_url_path(url: str) -> str:
    """The native path a ``file:`` URL names, percent-decoded once.

    A URL that encodes a separator is refused (ValueError) as ``apps/shared/src/file-url.ts``
    refuses it in the renderer and Electron: ``%2f``, and ``%5c`` on a Windows gateway or in a
    Windows URL (a UNC host or a drive letter). Decoding it would add a segment, so ``..%2f`` would
    name a file outside the folder the URL spells.
    """
    parsed = urllib.parse.urlparse(url)
    uri_path = parsed.path
    host = "" if parsed.netloc.lower() == "localhost" else parsed.netloc
    drive = re.match(r"/[a-z]:", urllib.parse.unquote(uri_path), re.IGNORECASE)
    windows = os.name == "nt" or bool(host) or drive is not None
    if re.search(r"%2f", uri_path, re.IGNORECASE) or (windows and re.search(r"%5c", uri_path, re.IGNORECASE)):
        raise ValueError("file: URL encodes a path separator")
    if host:
        if os.name != "nt":
            raise ValueError("file: URL names another host")
        uri_path = f"//{host}{uri_path}"
    return urllib.request.url2pathname(uri_path)


def _fs_path(raw_path: str, *, cwd: str | None = None, decode_fallback: bool = True) -> Path:
    raw = str(raw_path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Path is required")
    if "\0" in raw:
        raise HTTPException(status_code=400, detail="Invalid path")
    try:
        from_url = raw.lower().startswith("file:")
        if from_url:
            raw = _file_url_path(raw)
        elif os.name == "nt":
            # MEDIA links can reuse Git Bash paths; native Path would read /c/ as C:\c\.
            from terminal_backends.local import _msys_to_windows_path

            raw = _msys_to_windows_path(raw)
        candidate = _resolve_fs_candidate(raw, cwd=cwd)
        # A remote client hop may percent-encode a path on top of HTTP's own
        # decoding, so a non-ASCII name can arrive as a literal "%E5%8D%8A..."
        # string that stats as missing (issue #103425). The verbatim path wins
        # whenever it exists, so filenames that genuinely contain "%XX" keep
        # resolving as-is; the unquoted form only rescues the lookup. A file: URL
        # was decoded once above, and a second decode would read ..%252f as ../.
        if decode_fallback and not from_url and "%" in raw and not candidate.exists():
            decoded = _decoded_candidate(raw, cwd=cwd)
            if decoded is not None and decoded.exists():
                candidate = decoded
        return candidate
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid path")


_WORKSPACE_KEY_RE = re.compile(r"^[0-9a-f]{16}$")


def _session_workspace(session_id: str, cwd: str | None) -> tuple[str, str]:
    """``(digest, host cwd)`` of this session's per-workspace Docker sandbox, or ``("", "")``.

    The live override is the key the container was created under, and its cwd is the
    workspace the turn mounted. After that binding is gone, the session row's host cwd
    hashes to the same digest. ``/workspace`` and ``/root`` are container paths, not host
    workspaces. Call it in the session's profile scope, where the turn registered the key.
    """
    from tools.terminal_tool import resolve_task_overrides, workspace_key_for

    overrides = resolve_task_overrides(session_id)
    key = overrides.get("workspace_key")
    if isinstance(key, str) and _WORKSPACE_KEY_RE.fullmatch(key):
        bound = overrides.get("cwd")
        return key, bound if isinstance(bound, str) else ""
    host = (cwd or "").strip()
    if not host or "\0" in host or _is_container_cwd(host):
        return "", ""
    expanded = os.path.expanduser(host)
    if not os.path.isdir(expanded):
        return "", ""
    return workspace_key_for(expanded), expanded


def _is_container_cwd(host: str) -> bool:
    return any(host == root or host.startswith(root + "/") for root in ("/workspace", "/root"))


def _translate_agent_path(
    candidate: Path, workspace_key: str = "", own_sandbox_only: bool = False, workspace_cwd: str = "",
) -> Path | None:
    """One translation attempt under whatever scope is bound; None off the docker backend.

    The gate keeps a local-backend gateway with leftover ``docker_volumes`` from serving
    mount sources in place of real host files. Quiet: fs callers also see ordinary host
    paths, which are not MEDIA misses worth a warning. ``own_sandbox_only`` (a session's
    Save) refuses with 409 a file the translator found only in a fallback sandbox."""
    from gateway.platforms.base import _docker_env_active, _translate_docker_container_media_path
    from tools.terminal_tool import _ensure_terminal_env_bridged

    _ensure_terminal_env_bridged()
    if not _docker_env_active():
        return None
    translated = _translate_docker_container_media_path(
        candidate, quiet=True, workspace_key=workspace_key, workspace_cwd=workspace_cwd,
    )
    if own_sandbox_only and translated is not None and (
        _in_fallback_sandbox(translated, workspace_key) or _in_shared_cwd_mount_guess(translated, workspace_key)
    ):
        raise HTTPException(status_code=409, detail=SANDBOX_COPY_MISSING)
    return translated


SANDBOX_COPY_MISSING = "File is no longer in this session's workspace"


def _in_fallback_sandbox(target: Path, workspace_key: str) -> bool:
    """Whether *target* is in a Docker sandbox other than the session's own, the first in the
    translator's order (then the profile's shared ones). The session's own is that first name
    whether or not its directory exists: reads fall through to the shared copies when the session's
    file or its whole sandbox is gone, and a Save that did would change another sandbox's file."""
    from gateway.platforms.docker_media_paths import _docker_sandbox_dir_candidates
    from terminal_backends.environment import get_sandbox_dir

    base = get_sandbox_dir() / "docker"
    names = _docker_sandbox_dir_candidates("", workspace_key)
    fallbacks = [(base / name).resolve(strict=False) for name in names[1:]]
    return any(_path_is_under(sandbox, target) for sandbox in fallbacks)


def _in_shared_cwd_mount_guess(target: Path, workspace_key: str) -> bool:
    """Whether *target* is in the cwd a shared container's ``/workspace`` is only assumed to mount:
    that container mounts its first session's cwd, which nothing records, so a Save there could
    change a file the agent never sees."""
    from gateway.platforms.docker_media_paths import _shared_cwd_mount_guess

    return any(_path_is_under(root, target) for root in _shared_cwd_mount_guess(workspace_key))


@contextmanager
def _agent_path_scope(profile_home: Path | None = None) -> Iterator[None]:
    """Bind the profile whose sandbox a container path names: its home and its terminal policy.

    A requested ``profile_home`` other than the current home binds that home and its complete
    terminal policy, as MEDIA delivery does (#109024). A home already bound by the caller (a
    native profile ticket's override) gets its own terminal policy when no scope is bound, so
    translation never reads the launch profile's ambient ``TERMINAL_DOCKER_VOLUMES``. An
    override naming the launch home keeps the ambient env, which may carry env-only policy.
    Translation and the unmapped-path classification both run inside this scope, so they
    agree about the backend.
    """
    from hermes_cli.config import get_hermes_home
    from hermes_constants import (
        get_hermes_home_override, get_process_hermes_home, reset_hermes_home_override,
        set_hermes_home_override,
    )
    from terminal_backends.terminal_scope import get_terminal_scope, install_profile_terminal_scope, reset_terminal_scope

    home_token = scope_token = None
    if profile_home is not None and Path(profile_home).resolve() != get_hermes_home().resolve():
        home_token = set_hermes_home_override(str(profile_home))
    try:
        foreign_override = (get_hermes_home_override() is not None
                            and get_hermes_home().resolve() != get_process_hermes_home().resolve())
        if home_token is not None or (foreign_override and get_terminal_scope() is None):
            scope_token = install_profile_terminal_scope(get_hermes_home())
        yield
    finally:
        if scope_token is not None:
            reset_terminal_scope(scope_token)
        if home_token is not None:
            reset_hermes_home_override(home_token)


def _agent_container_path(
    raw: str, *, profile_home: Path | None = None, workspace_key: str = "", own_sandbox_only: bool = False,
    workspace_cwd: str = "",
) -> Path | None:
    """Map an agent-visible container path to its host bind mount, or None.

    Docker agents emit container paths (``/workspace/...``, ``/root/...``) in
    transcripts and MEDIA tags, while the dashboard fs routes stat the gateway
    HOST filesystem (#85238). Reuse the gateway's MEDIA volume translator inside
    ``_agent_path_scope(profile_home)``. When no terminal scope is bound even
    then (``serve --isolated`` after a failed early bridge), retry once under the
    current profile's complete terminal policy, never replacing an already-bound
    scope or refusal (retry from #104992).

    Runs on the raw string, before host normalization: on a Windows gateway
    ``Path("/workspace/x").resolve()`` anchors to the current drive and the
    container path is gone before translation sees it. ``..`` segments are never
    translated, so the managed routes keep refusing them.
    """
    if not raw.startswith("/") or raw.startswith("//") or ".." in raw.split("/"):
        return None
    try:
        from hermes_cli.config import get_hermes_home
        from terminal_backends.terminal_scope import (
            build_profile_terminal_scope, get_terminal_scope, reset_terminal_scope,
        )
        from agent.runtime_scope import bind_terminal_policy

        candidate = Path(raw)
        with _agent_path_scope(profile_home):
            translated = _translate_agent_path(candidate, workspace_key, own_sandbox_only, workspace_cwd)
            if translated is not None or get_terminal_scope() is not None:
                return translated
            home = get_hermes_home()
            token = bind_terminal_policy(build_profile_terminal_scope(home), profile_home=home)
            try:
                return _translate_agent_path(candidate, workspace_key, own_sandbox_only, workspace_cwd)
            finally:
                reset_terminal_scope(token)
    except HTTPException:
        raise  # a Save refused in a fallback sandbox
    except Exception:  # fail open: translation is additive, the host path still serves
        logger.debug("agent container path translation failed for %s", raw, exc_info=True)
        return None


SANDBOX_NOT_FOUND = "File not found on the gateway host: the path may live inside the agent sandbox"


def refuse_off_host_backend(backend: str, profile: Optional[str] = None) -> None:
    """501 when *profile*'s terminal backend is a plugin whose files are not this host's: it declares
    ``is_remote`` or ``is_container``, or the profile has not loaded it, so nothing vouches for a host
    path. A path would otherwise list, open and save this host's file of the same name as the agent's.
    Built-in backends keep their own handling (ssh has a reader, docker paths are translated)."""
    from hermes_cli.web_server_profiles import _config_profile_scope
    from terminal_backends.plugin_host import plugin_runs_elsewhere

    with _config_profile_scope(profile):
        off_host = plugin_runs_elsewhere(backend)
    if off_host:
        raise HTTPException(
            status_code=501, detail=f"Workspace files are not available for terminal backend '{backend}'")


def _saved_file_dirs(home: Path) -> tuple[Path, ...]:
    """The folders of *home* (the active one) where Hermes itself saves files a chat then names, on this
    host whatever the terminal backend: those it hands to every backend (media, attachments, pastes, long
    tool results) and those it keeps here. Named one by one: the rest of ``cache/`` is not a chat's."""
    from gateway.platforms.base_kanban_media import _kanban_attachment_roots
    from hermes_cli.home_layout import HomeLayout
    from hermes_constants import get_default_hermes_root, get_hermes_dir
    from terminal_backends.credential_files import _cache_dir_roots

    layout = HomeLayout.for_home(home)
    cache = layout.cache_dir
    return (
        *(folder for folder, _agents_path in _cache_dir_roots("", create_missing=False)),
        cache / "browser-use" / "workspace",  # browser screenshots and the files a browser task collects
        layout.connector_downloads_dir,
        layout.exec_cache_dir, cache / "terminal-output",  # full output behind a shortened one
        get_hermes_dir("cache/computer_use", "computer_use_cache", home=home),  # full element lists
        cache / "blocked-scripts",  # a command too large to check, kept for the user to review
        home / "cron" / "output",  # a cron job's saved runs, named in its failure message
        *_kanban_attachment_roots(get_default_hermes_root(home=home)),  # shared by every profile
    )


def opened_for_plugin_chat(
    path: str, profile: Optional[str], backend_of: Callable[[Optional[str]], str], session: Optional[dict] = None,
    *, decode_fallback: bool = True,
) -> Optional[str]:
    """The file of this host a route looks up for *path*, links followed, when *profile*'s terminal backend
    (*backend_of* it) is a plugin; ``""`` when the route refuses *path*. Who owns a file is judged on this, never on the
    request's spelling (``~/``, relative, percent-encoded, padded). None for a built-in backend: an SSH machine
    resolves ``~`` and relative paths itself. *session* and *decode_fallback* are what the route resolves with."""
    from terminal_backends.config import _BUILTIN_BACKENDS

    try:
        if backend_of(profile) in _BUILTIN_BACKENDS:
            return None
    except HTTPException:  # an unknown profile: ``_fs_backend`` refuses it, as it does for every path
        return None
    try:
        cwd = None if session is None else session.get("cwd") or ""
        return str(_fs_path(path, cwd=cwd, decode_fallback=decode_fallback))
    except (HTTPException, OSError, RuntimeError, ValueError):
        return ""


def is_sent_copy(path: str, profile: Optional[str]) -> bool:
    """Whether *path* is this host's stored copy of something sent in chat: a file directly in the
    profile's ``attachments/`` (``file.attach``), or a retained native input
    (``<native_inputs_root>/<sha256>/<name>``), after resolving symlinks and ``..``. It says only
    which machine a read goes to: it lifts no locked files root, and writes never ask it."""
    from gateway.session_ingress_media import native_inputs_root
    from hermes_cli.config import get_hermes_home
    from hermes_cli.web_server_profiles import _config_profile_scope

    try:
        target = Path(_file_url_path(path) if path.lower().startswith("file:") else path).resolve(strict=True)
        with _config_profile_scope(profile):
            attachments, native_inputs = get_hermes_home() / "attachments", native_inputs_root()
        # Same identity rule as agent.image_replay._retained_data_url.
        if target.parent.parent == native_inputs and re.fullmatch(r"[0-9a-f]{64}", target.parent.name):
            return True
        return target.parent == attachments.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return False


def _in_export_beside_a_sent_file(target: Path, home: Path) -> bool:
    """Whether *target* is in the folder a report export writes (``report_export._delivery_folder``) beside a
    staged upload or a retained native input of *home* (the active one): the copy "Open copy" reads back."""
    from gateway.session_ingress_media import native_inputs_root
    from hermes_cli.staged_uploads import is_staged_export

    folder = target.parent
    if not re.fullmatch(r".+-export(-[0-9a-f]{10})?", folder.name):
        return False
    native_input = folder.parent.parent == native_inputs_root() and re.fullmatch(r"[0-9a-f]{64}", folder.parent.name)
    return bool(native_input) or is_staged_export(home, folder)


def saved_by_hermes(target: str, profile: Optional[str]) -> bool:
    """Whether *target*, a resolved path, is a file Hermes saved on this host (``_saved_file_dirs`` of
    *profile*, or an export beside a sent file). It says only that a read is this host's to answer: it lifts no credential guard and no
    locked files root, and writes never ask it."""
    from hermes_cli.config import get_hermes_home
    from hermes_cli.web_server_profiles import _config_profile_scope

    try:
        with _config_profile_scope(profile):
            home = get_hermes_home()
            folders = _saved_file_dirs(home)
            if _in_export_beside_a_sent_file(Path(target), home):
                return True
        return any(Path(target).is_relative_to(folder.resolve()) for folder in folders)
    except (OSError, RuntimeError):
        return False


def _agent_fs_path(
    raw_path: str, *, cwd: str | None = None, profile_home: Path | None = None,
    workspace_key: str = "", decode_fallback: bool = True, own_sandbox_only: bool = False,
    workspace_cwd: str = "",
) -> Path:
    """``_fs_path`` for agent-facing reads; container paths resolve to their host
    mount, so callers' boundary guards see the real host target. A session's Save passes
    ``own_sandbox_only``: a container path stays in the session's own sandbox (else 409).
    ``workspace_cwd`` is the host cwd ``workspace_key`` hashes, the session's cwd mount.

    POSIX: a readable host path wins, and translation only runs when the host
    lookup misses, so a root-run gateway can still browse its own ``/root``.
    Windows: a container-shaped path never names a host file (it would anchor to
    the current drive), so a translation miss is a 404 rather than a drive lookup.
    """
    raw = str(raw_path or "").strip()
    if os.name != "nt":
        host = _fs_path(raw_path, cwd=cwd, decode_fallback=decode_fallback)
        if os.access(host, os.R_OK):
            return host
        translated = _agent_container_path(
            _file_url_container_text(raw), profile_home=profile_home, workspace_key=workspace_key,
            own_sandbox_only=own_sandbox_only, workspace_cwd=workspace_cwd,
        )
        return translated if translated is not None else host
    translated = _agent_container_path(
        raw, profile_home=profile_home, workspace_key=workspace_key, own_sandbox_only=own_sandbox_only,
        workspace_cwd=workspace_cwd,
    )
    if translated is not None:
        return translated
    if _is_unmapped_container_path(raw, profile_home=profile_home):
        raise HTTPException(status_code=404, detail=SANDBOX_NOT_FOUND)
    return _fs_path(raw_path, cwd=cwd, decode_fallback=decode_fallback)


def _file_url_container_text(raw: str) -> str:
    """The path a POSIX gateway's ``file:`` URL names (``file:///workspace/x`` -> ``/workspace/x``),
    so a container path spelled as a URL translates like the bare path. Any other text, and every
    URL on a Windows gateway, is returned unchanged; ``_fs_path`` already refused a bad URL."""
    if os.name == "nt" or not raw.lower().startswith("file:"):
        return raw
    try:
        return _file_url_path(raw)
    except ValueError:
        return raw


def _is_unmapped_container_path(raw: str, *, profile_home: Path | None = None) -> bool:
    """A docker-backend container path (``/workspace``, ``/root`` or a configured
    volume target) rather than a host path or a typo elsewhere on the host. Reads
    the backend and volumes in the same profile scope translation used."""
    if not raw.startswith("/") or raw.startswith("//"):
        return False
    try:
        from gateway.platforms.base import _docker_env_active, _parse_docker_volume_mounts
        from terminal_backends.local import _msys_to_windows_path

        with _agent_path_scope(profile_home):
            if not _docker_env_active() or _msys_to_windows_path(raw) != raw:
                return False
            roots = {"/workspace", "/root", *(c.as_posix() for _, c in _parse_docker_volume_mounts())}
    except Exception:  # a refusal scope or import failure: just skip the hint
        logger.debug("container path classification failed for %s", raw, exc_info=True)
        return False
    return any(raw == r or raw.startswith(r.rstrip("/") + "/") for r in roots)


def _canonical_path(path: Path, *, require_exists: bool = False) -> Path:
    try:
        return path.expanduser().resolve(strict=require_exists)
    except FileNotFoundError:
        if require_exists:
            raise HTTPException(status_code=404, detail="Path not found")
        raise
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Invalid path")


def _ensure_managed_root(raw_path: str | Path) -> Path:
    root = Path(raw_path).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
        resolved = root.resolve()
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Managed files root is unavailable: {exc}")
    if not resolved.is_dir():
        raise HTTPException(status_code=500, detail="Managed files root is not a directory")
    return resolved


def _path_is_under(root: Path, target: Path) -> bool:
    return target == root or root in target.parents


def _refuse_symlink_publish_outside(candidate: Path, root: Path) -> None:
    """403 when a write would publish through a symlink to a path outside *root*.

    A dangling link does not exist, so the missing-file branch would otherwise
    judge the link's own name. ``atomic_replace`` then renames onto ``realpath``,
    which is the missing target.
    """
    try:
        is_link = candidate.is_symlink()
    except OSError:
        raise HTTPException(status_code=400, detail="Invalid path")
    if not is_link:
        return
    publish = Path(os.path.realpath(candidate))
    if not _path_is_under(root, publish):
        raise HTTPException(status_code=403, detail="Path outside managed files root")


def _path_text(raw_path: str | None) -> str:
    text = str(raw_path or "").strip()
    if "\x00" in text:
        raise HTTPException(status_code=400, detail="Invalid path")
    return text


def _default_hermes_root_is_opt_data() -> bool:
    raw = os.environ.get("HERMES_HOME", "").strip()
    if not raw:
        return False
    try:
        from hermes_constants import get_default_hermes_root

        root = get_default_hermes_root().expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        root = Path(raw).expanduser().resolve(strict=False)
    return root == _HOSTED_MANAGED_FILES_ROOT


def _dashboard_local_update_managed_externally() -> bool:
    """True when the dashboard should not offer ``hermes update``.

    Containerized dashboards are updated by the outer launcher/image — except a
    ``git`` install (bind-mounted checkout, e.g. the hermes-webui image), where
    the update button is the correct path. pip stays blocked in containers: its
    apply path mutates the running container filesystem.
    """
    from hermes_cli.web_server import PROJECT_ROOT
    from hermes_cli.config import detect_install_method
    if _default_hermes_root_is_opt_data():
        return True
    try:
        from hermes_constants import is_container

        if not is_container():
            return False
    except Exception:
        return False
    try:
        if detect_install_method(PROJECT_ROOT) == "git":
            return False
    except Exception:
        pass
    return True


def _managed_files_policy(request: Optional[Request], *, create_root: bool = True) -> ManagedFilesPolicy:
    raw_forced_root = os.environ.get(_MANAGED_FILES_ROOT_ENV, "").strip()
    if raw_forced_root:
        root = _ensure_managed_root(raw_forced_root) if create_root else _canonical_path(Path(raw_forced_root))
        return ManagedFilesPolicy(default_path=root, locked_root=root, can_change_path=False)

    # Remote/OAuth access does not imply a hosted container (a gated macOS launchd
    # install still browses its home). Lock to /opt/data only when the Hermes
    # root actually IS /opt/data or HERMES_DASHBOARD_FILES_ROOT is set.
    if _default_hermes_root_is_opt_data():
        root = _ensure_managed_root(_HOSTED_MANAGED_FILES_ROOT) if create_root else _HOSTED_MANAGED_FILES_ROOT
        return ManagedFilesPolicy(default_path=root, locked_root=root, can_change_path=False)

    home = _canonical_path(Path.home())
    return ManagedFilesPolicy(default_path=home, locked_root=None, can_change_path=True)


def _resolve_managed_path(
    raw_path: str | None, request: Request, *, for_write: bool = False, create_root: bool = True,
    for_agent_read: bool = False, profile_home: Path | None = None,
    workspace_key: str = "", workspace_cwd: str = "",
) -> tuple[ManagedFilesPolicy, Path, str]:
    policy = _managed_files_policy(request, create_root=create_root)
    text = _path_text(raw_path)
    root = policy.locked_root

    if for_agent_read and text and not text.startswith("file:") and (
            os.name == "nt" or not os.access(text, os.R_OK)):
        # Agent-emitted container paths (/workspace/...) resolve to their host
        # bind mount before the root checks, so the locked-root refusal below
        # still governs the translated target (#85238). A readable host path wins.
        # The translation runs in the REQUESTED profile's scope: a container
        # path names the sandbox of the profile that owns the session, not the
        # gateway's launch profile (whose sandbox holds a different file).
        translated = _agent_container_path(
            text, profile_home=profile_home, workspace_key=workspace_key, workspace_cwd=workspace_cwd,
        )
        if translated is not None:
            text = str(translated)

    if root is not None and (not text or text in {".", "/"}):
        candidate = root
    elif not text:
        candidate = policy.default_path
    else:
        candidate = Path(text).expanduser()
        if root is not None and not candidate.is_absolute():
            if any(part == ".." for part in candidate.parts):
                raise HTTPException(status_code=400, detail="Path cannot contain '..'")
            candidate = root / candidate
        elif not candidate.is_absolute():
            raise HTTPException(status_code=400, detail="Path must be absolute")

    if ".." in candidate.parts:
        raise HTTPException(status_code=400, detail="Path cannot contain '..'")

    if for_write and root is not None:
        _refuse_symlink_publish_outside(candidate, root)

    if for_write and not candidate.exists():
        parent = _canonical_path(candidate.parent)
        resolved = parent / candidate.name
    else:
        resolved = _canonical_path(candidate, require_exists=not for_write)

    if root is not None and not _path_is_under(root, resolved):
        raise HTTPException(status_code=403, detail="Path outside managed files root")

    return policy, resolved, str(resolved)


def _managed_response_meta(policy: ManagedFilesPolicy) -> dict[str, Any]:
    locked_root = str(policy.locked_root) if policy.locked_root is not None else None
    return {"root": locked_root, "locked_root": locked_root, "can_change_path": policy.can_change_path}


def _hosted_fs_path_allowed(root: Path, target: Path) -> bool:
    from hermes_cli.web_routers.files import _is_local_sensitive_path, _is_sensitive_path

    resolved = _canonical_path(target)
    return (_path_is_under(root, resolved)
            and not _is_sensitive_path(target) and not _is_local_sensitive_path(resolved))


def _hosted_fs_read_guard(target: Path, request: Optional[Request] = None) -> Path | None:
    """Preview and Git reads share managed-file restrictions on locked deployments.

    ``request`` is unused (the policy is env/home driven) and optional so the
    route functions stay callable directly, e.g. from agent-side tests.
    """
    root = _managed_files_policy(request, create_root=False).locked_root
    if root is not None and not _hosted_fs_path_allowed(root, target):
        raise HTTPException(status_code=403, detail=(
            "Access to sensitive files is not allowed" if _path_is_under(root, _canonical_path(target))
            else "Path is outside the managed read boundary"))
    return root


def _managed_file_entry(
    policy: ManagedFilesPolicy, target: Path, *, skip_missing: bool = False
) -> dict[str, Any] | None:
    """Describe an entry. ``skip_missing`` (listings) leaves out a vanished file and a link that leaves
    the locked root, so one such entry does not hide its neighbours; writes stay strict."""
    try:
        resolved = target.resolve()
    except (OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Invalid path")

    # A dangling symlink is still a directory entry even when its missing
    # target resolves outside the managed root. Classify only a definite
    # missing target before checking the resolved-target boundary so one safe
    # placeholder does not abort the whole listing. Permission and other I/O
    # errors still pass through the existing boundary/error handling below.
    st = None
    if target.is_symlink():
        try:
            st = resolved.stat()
        except FileNotFoundError:
            # A placeholder may describe only an entry inside the managed root,
            # even when the missing destination is outside it.
            if policy.locked_root is not None and not _path_is_under(
                policy.locked_root, target.parent.resolve() / target.name
            ):
                raise HTTPException(status_code=403, detail="Path outside managed files root")
            return {
                "name": target.name or resolved.name or str(resolved),
                "path": str(target),
                "is_directory": False,
                "broken_link": True,
                "size": None,
                "mtime": None,
                "mime_type": None,
            }
        except OSError:
            pass

    if policy.locked_root is not None and not _path_is_under(policy.locked_root, resolved):
        if skip_missing:
            return None
        raise HTTPException(status_code=403, detail="Path outside managed files root")

    if st is None:
        try:
            st = resolved.stat()
        except FileNotFoundError as exc:
            if skip_missing:
                return None
            raise HTTPException(status_code=500, detail=f"Could not stat path: {exc}")
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Could not stat path: {exc}")

    is_dir = stat.S_ISDIR(st.st_mode)
    mime_type = None if is_dir else (mimetypes.guess_type(resolved.name)[0] or "application/octet-stream")
    return {
        "name": target.name or resolved.name or str(resolved),
        "path": str(resolved),
        "is_directory": is_dir,
        "size": None if is_dir else st.st_size,
        "mtime": st.st_mtime,
        "mime_type": mime_type,
    }


# Search access is all a folder on the way needs, as when it is named in a path (O_PATH is Linux's spelling).
_FOLDER_FLAGS = (getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY)) | getattr(os, "O_DIRECTORY", 0)
                 | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))


def _open_folder_in_place(folder: Path) -> int:
    """A descriptor for *folder*, opened one component at a time with no link followed."""
    root, *parts = folder.parts
    fd = os.open(root, _FOLDER_FLAGS)
    try:
        for part in parts:
            child = os.open(part, _FOLDER_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
    except BaseException:
        os.close(fd)
        raise
    return fd


def save_in_place(target: Path, data: bytes) -> None:
    """Save *data* as *target*, a path the caller resolved and checked, in the folder it was checked in.

    A sandbox workspace is a folder its container writes too: it can turn the file, or a folder above
    it, into a link after the route's checks, and a write that looks the path up again lands where
    that link leads. So the folder is opened once with no link followed, and the staged file is created
    and renamed relative to that descriptor: the rename replaces a link instead of following it.
    Mode and owner of an existing file are kept, as ``atomic_write_bytes(preserve_owner=True)`` keeps
    them. Windows has no descriptor-relative calls and keeps that path-based write.
    """
    if os.name == "nt":
        atomic_write_bytes(target, data, preserve_owner=True)
        return
    staged = f".tmp_{secrets.token_hex(8)}.tmp"
    folder = _open_folder_in_place(target.parent)
    try:
        try:
            kept = os.stat(target.name, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            kept = None
        if kept is not None and not stat.S_ISREG(kept.st_mode):
            kept = None  # a link placed since the checks is replaced, and gives the new file nothing
        mode = stat.S_IMODE(kept.st_mode) if kept else default_new_file_mode()

        def give_back(output) -> None:
            # Best effort: the text is in place. Mode last, as a write and a change of owner clear set-id bits.
            if kept is not None:
                with suppress(OSError):
                    os.fchown(output.fileno(), kept.st_uid, kept.st_gid)
                with suppress(OSError):
                    os.fchmod(output.fileno(), stat.S_IMODE(kept.st_mode))

        output = open(staged, "xb", opener=lambda name, flags: os.open(
            name, flags | os.O_NOFOLLOW, 0o600, dir_fd=folder))
        try:
            with output:
                output.write(data)
                output.flush()
                if mode is not None:
                    os.fchmod(output.fileno(), mode & ~(stat.S_ISUID | stat.S_ISGID))
                os.fsync(output.fileno())
                try:
                    # The staged file is still ours: in a sticky folder only its owner may rename or remove it.
                    os.replace(staged, target.name, src_dir_fd=folder, dst_dir_fd=folder)
                except OSError as exc:
                    if exc.errno not in (errno.EXDEV, errno.EBUSY):
                        raise
                    # A file that is itself a mount point cannot be renamed over: rewrite it, in the same folder.
                    with open(target.name, "wb", opener=lambda name, flags: os.open(
                            name, (flags & ~os.O_CREAT) | os.O_NOFOLLOW, dir_fd=folder)) as mounted:
                        mounted.write(data)
                        mounted.flush()
                        give_back(mounted)
                        with suppress(OSError):
                            os.fsync(mounted.fileno())
                    os.unlink(staged, dir_fd=folder)
                else:
                    give_back(output)
                with suppress(OSError):  # synced above, and the save has landed
                    output.close()
        except BaseException:
            with suppress(OSError):
                os.unlink(staged, dir_fd=folder)
            raise
    finally:
        os.close(folder)
