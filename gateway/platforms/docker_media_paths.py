"""Host directories that stand in for a Docker container's ``/workspace`` and ``/root``.

``base.py`` is over the file-size ratchet, so the candidate list lives here.
The workspace digest is passed in: delivery runs after the turn's context is
gone, and scanning every ``*_ws_*`` directory would serve another session's file.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from agent.file_safety import deny_path_under
from terminal_backends.terminal_scope import TerminalPolicyUnavailable, bound_terminal_task

logger = logging.getLogger(__name__)

_WORKSPACE_KEY_RE = re.compile(r"^[0-9a-f]{16}$")


def _scope():
    from gateway.platforms.base import _docker_persistent_active, _tenv

    return _tenv, _docker_persistent_active


def _cwd_mount_enabled() -> bool:
    """The terminal's own predicate, so the file panel agrees with what the container mounted."""
    from terminal_backends.config import _tenv_bool

    return _tenv_bool("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "false")


def _docker_sandbox_dir_candidates(session_key: str = "", workspace_key: str = "") -> list[str]:
    """Candidate host sandbox dir names, best first.

    Mirrors ``_resolve_container_task_id``: profile scope (``default``, else
    ``profile:<name>``), then the legacy ``session:<key>`` layout. A session
    that bound a host workspace also has ``<base>:ws:<digest>`` — a different
    directory from the shared profile sandbox — but only with the cwd mount on:
    without it every session keeps the profile sandbox, and a ``*_ws_*`` dir
    left by an older build is not this session's. The digest is explicit because
    an ambient lookup after the turn would collapse onto ``default``.
    """
    tenv, _persistent = _scope()
    try:
        from terminal_backends.path_utils import sanitize_task_id_for_path
        from terminal_backends.config import home_profile_name, profile_container_key
        base = profile_container_key(home_profile_name())
    except Exception:  # health: allow BLE001 -- path translation fails closed; a miss is a 404, not a 500
        return ["default"]
    candidates: list[str] = []
    # Explicit trusted-profiles opt-in: one shared container identity. That
    # key is not a per-workspace container, so a :ws: digest does not apply.
    if shared := tenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", "").strip():
        candidates.append(sanitize_task_id_for_path(f"shared:{shared}"))
    elif _WORKSPACE_KEY_RE.fullmatch(workspace_key or "") and _cwd_mount_enabled():
        candidates.append(sanitize_task_id_for_path(f"{base}:ws:{workspace_key}"))
    if base != "default":
        candidates.append(sanitize_task_id_for_path(base))
    candidates.append("default")
    if session_key:  # bug-window legacy layout: per-session sandboxes
        candidates.append(sanitize_task_id_for_path(f"session:{session_key}"))
    return candidates


def _docker_persistent_sandbox_roots(
    session_key: str, leaf: str, workspace_key: str = "", *, own_only: bool = False,
) -> list[Path]:
    """Existing ``<sandbox>/docker/<candidate>/<leaf>`` dirs, candidate order.

    Empty unless Docker + persistent. The translator tries each until the file
    resolves.
    """
    _tenv, persistent = _scope()
    if not persistent():
        return []
    try:
        from terminal_backends.environment import get_sandbox_dir
        base = get_sandbox_dir() / "docker"
        names = _docker_sandbox_dir_candidates(session_key, workspace_key)
        return [cand for name in (names[:1] if own_only else names)
                if (cand := (base / name / leaf).resolve(strict=False)).is_dir()]
    except Exception:  # health: allow BLE001 -- path translation fails closed; a miss is a 404, not a 500
        return []


def _mounted_workspace_cwd(workspace_cwd: str = "") -> list[Path]:
    """The host dir the cwd bind mounts at ``/workspace``, or nothing.

    The terminal does not bind a cwd that ``host_cwd_mount_refusal`` refuses (a home, a Hermes home
    or state inside one); that container's ``/workspace`` is its own sandbox directory, so the
    refused dir is never the host side of ``/workspace``.
    """
    from terminal_backends.docker_mount_guard import host_cwd_mount_refusal

    tenv, _persistent = _scope()
    cwd = workspace_cwd or tenv("TERMINAL_CWD")
    try:
        cwd = cwd or os.getcwd()  # OSError when that folder is gone
        spelled = os.path.abspath(os.path.expanduser(cwd))
        host = Path(spelled).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return []
    # The terminal judges the cwd as spelled, links kept; so must this.
    if not host.is_dir() or host_cwd_mount_refusal(spelled):
        return []
    return [host]


def _session_mounted_workspace(workspace_key: str, workspace_cwd: str) -> list[Path]:
    """The host dir a session bound to a workspace mounts at ``/workspace``, or nothing.

    A gateway turn runs with the session's own cwd as ``TERMINAL_CWD``
    (``gateway.session_policy.build_policy``), and that cwd is also what
    ``bind_turn_workspace`` registers and hashes into ``workspace_key``. So the
    mount is that cwd, never the profile's ``terminal.cwd``. A cwd whose digest
    is not ``workspace_key`` names some other container's mount: no root.
    """
    from tools.terminal_tool import workspace_key_for

    cwd = (workspace_cwd or "").strip()
    if not cwd or "\0" in cwd or not os.path.isabs(os.path.expanduser(cwd)):
        return []
    if workspace_key_for(cwd) != workspace_key:
        return []
    return _mounted_workspace_cwd(cwd)


def _shared_cwd_mount_guess(workspace_key: str) -> list[Path]:
    """The profile cwd that stands in for a shared container's ``/workspace``, or nothing.

    With ``TERMINAL_DOCKER_SHARED_CONTAINER_KEY`` every session reuses one
    ``shared:<key>`` container, which mounts whatever cwd the session that
    created it brought, so a session's own cwd is not its mount. Nothing records
    that first cwd: shared containers carry no mount fingerprint label, and a
    cross-process attach never inspects the container's mounts. Reads keep the
    profile cwd, as before; a session Save there is a guess the caller refuses.
    """
    tenv, persistent = _scope()
    if not persistent() or not _WORKSPACE_KEY_RE.fullmatch(workspace_key or ""):
        return []
    if not _cwd_mount_enabled():
        return []
    if not tenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", "").strip():
        return []
    return _mounted_workspace_cwd()


def _docker_volume_specs() -> list[str]:
    tenv, _persistent = _scope()
    try:
        volumes = json.loads(tenv("TERMINAL_DOCKER_VOLUMES", "") or "[]")
    except ValueError:
        return []
    return [v for v in volumes if isinstance(v, str)] if isinstance(volumes, list) else []


def _workspace_volume_taken() -> bool:
    """True when a ``docker_volumes`` entry owns ``/workspace``, judged by the terminal's own
    destination parser. A named volume there has no host path, so nothing on the host stands in
    for that ``/workspace``: neither the cwd nor a sandbox directory the container never mounted."""
    from terminal_backends.docker import _container_mount_taken

    return _container_mount_taken(_docker_volume_specs(), "/workspace")


def _task_workspace_roots(task_id: str) -> list[Path]:
    """Use the same mount source and sandbox directory as this task's Docker terminal."""
    from gateway.platforms.base import _resolve_path
    from terminal_backends.environment import get_sandbox_dir
    from terminal_backends.path_utils import sanitize_task_id_for_path
    from tools.terminal_tool import _resolve_config_cwd, _resolve_container_task_id, _resolve_task_host_cwd

    _, launch_cwd = _resolve_config_cwd("docker", True)
    source = _resolve_task_host_cwd({
        "env_type": "docker", "docker_mount_cwd_to_workspace": True, "host_cwd": launch_cwd,
    }, task_id)
    if source and (mounted := _mounted_workspace_cwd(source)):
        return mounted
    name = sanitize_task_id_for_path(_resolve_container_task_id(task_id))
    try:
        sandbox = get_sandbox_dir()
    except OSError:  # path translation fails closed: a miss is a 404, not a 500
        return []
    root = _resolve_path(sandbox / "docker" / name / "workspace")
    return [root] if root is not None and root.is_dir() else []


def _default_docker_workspace_host_roots(
    session_key: str = "", workspace_key: str = "", workspace_cwd: str = "",
    *, terminal_task_id: str | None = None,
) -> list[Path]:
    """Host dirs that stand in for ``/workspace``.

    In-turn MEDIA follows its terminal task's cwd mount or its sandbox. After
    the turn, MEDIA uses the profile's cwd or its sandbox if that bind was
    refused. A download that names a digest mounts that
    session's own cwd (``workspace_cwd``) instead, unless its container is a
    shared one (``_shared_cwd_mount_guess``), then tries that session's
    sandbox: the container key can be ``default:ws:<digest>`` while
    ``/workspace`` is still the sandbox directory, because the host cwd was
    not bind-mounted when the container was created. A user volume that owns
    ``/workspace`` but has no host path (a named volume) leaves no host root.
    """
    tenv, persistent = _scope()
    if not persistent() or _workspace_volume_taken():
        return []
    roots: list[Path] = []
    if _cwd_mount_enabled():
        if not _WORKSPACE_KEY_RE.fullmatch(workspace_key or ""):
            task_id = bound_terminal_task()
            if task_id:
                # An explicit connector ID is only authoritative inside its owning turn.
                if terminal_task_id is not None and terminal_task_id != task_id:
                    return []
                return _task_workspace_roots(terminal_task_id or task_id)
            if mounted := _mounted_workspace_cwd():
                return mounted
            return _docker_persistent_sandbox_roots("", "workspace", own_only=True)
        elif tenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", "").strip():
            roots.extend(_shared_cwd_mount_guess(workspace_key))
        else:
            roots.extend(_session_mounted_workspace(workspace_key, workspace_cwd))
    for root in _docker_persistent_sandbox_roots(session_key, "workspace", workspace_key):
        if root not in roots:
            roots.append(root)
    return roots


def _configured_volume_mounts() -> list[tuple[Path, Path]]:
    """``docker_volumes`` as (host, container). None once another backend is chosen: entries left in the config
    mount nothing there, and a sandbox path of the same name is another file."""
    from gateway.platforms.base import _parse_docker_volume_mounts

    tenv, _persistent = _scope()
    return _parse_docker_volume_mounts() if tenv("TERMINAL_ENV").strip().lower() in ("", "docker") else []


def live_container_mounts(env) -> list[tuple[Path | None, Path]]:
    """``(host, container)`` for the mounts of the running container ``env``, from what it was started with: the settings
    of this turn can name other volumes or another project. A named volume has no host path (None), but it hides
    whatever a shallower mount has at that place."""
    recorded = getattr(env, "container_mounts", None)  # only the Docker backend mounts host folders
    return [(Path(host) if host else None, Path(container)) for host, container in (recorded() if recorded else ())]


def _running_containers() -> list:
    """The containers this process runs now. All of them: a reply is checked after its turn has let go of the
    session, so there is no telling which container was the turn's own."""
    from gateway.platforms.base import _docker_env_active
    from tools.terminal_tool import _active_environments, _env_lock

    if not _docker_env_active():
        return []
    with _env_lock:
        return list(_active_environments.values())


def _running_container_mounts(envs: list) -> list[tuple[Path, Path]]:
    """Host folders mounted into the running containers ``envs``."""
    return [(host, container) for env in envs for host, container in live_container_mounts(env) if host is not None]


def docker_media_mounts(
    candidate: Path, session_key: str, workspace_key: str, workspace_cwd: str, terminal_task_id: str | None,
) -> list[tuple[Path, Path]]:
    """Explicit and inferred host-to-container mounts, in lookup order."""
    from gateway.platforms.base import _cache_dir_container_mounts

    # In-process gateways (Desktop, `hermes serve`) may not have bridged terminal.* config into
    # TERMINAL_* env yet; the bridge is idempotent.
    with contextlib.suppress(Exception):
        from tools.terminal_tool import _ensure_terminal_env_bridged
        _ensure_terminal_env_bridged()
    mounts = [*_configured_volume_mounts(), *_cache_dir_container_mounts()]
    mounted = {c.as_posix() for _, c in mounts}
    # Synthetic /workspace mounts: in-turn MEDIA uses the terminal's own workspace.
    # Explicit file routes can also try the shared profile layout and the legacy per-session dir.
    if "/workspace" not in mounted:
        mounts.extend(
            (root, Path("/workspace"))
            for root in _default_docker_workspace_host_roots(
                session_key, workspace_key, workspace_cwd, terminal_task_id=terminal_task_id))
    # Synthetic /root mounts catch stray home writes (/root/out.png; cache mounts are longer
    # prefixes). /root/.hermes/* that missed a cache mount is the container's credential surface —
    # translating it via the home mount would dodge the host denylist.
    if "/root" not in mounted and not candidate.as_posix().startswith("/root/.hermes"):
        mounts.extend(
            (root, Path("/root"))
            for root in _docker_persistent_sandbox_roots(session_key, "home", workspace_key))
    return mounts


def _container_path(spelled: str) -> Path:
    """A container path as Docker reads it: ``..`` folded, and no leading ``//``, which normpath keeps."""
    return Path(posixpath.normpath(spelled).replace("//", "/"))


def _container_homes() -> list[Path]:
    """``/root``, and the home a ``HOME`` in ``docker_env`` or forwarded from here gives the container's tools."""
    from gateway.platforms.base import _tenv
    from terminal_backends.docker import _normalize_env_dict, _normalize_forward_env_names, load_hermes_env_vars
    from terminal_backends.env_passthrough import is_env_passthrough

    homes, forwarded = ["/root"], None
    with contextlib.suppress(ValueError):  # not JSON: the container gets no entry
        homes.append(_normalize_env_dict(json.loads(_tenv("TERMINAL_DOCKER_ENV", "") or "{}")).get("HOME", ""))
    with contextlib.suppress(ValueError):
        forwarded = json.loads(_tenv("TERMINAL_DOCKER_FORWARD_ENV", "") or "[]")
    names = _normalize_forward_env_names(forwarded) if isinstance(forwarded, list) else []
    if "HOME" in names or is_env_passthrough("HOME"):
        # The terminal's own order; HOME is process-wide, never one profile's.
        homes.append(os.environ.get("HOME") or load_hermes_env_vars().get("HOME", ""))
    return [_container_path(home) for home in homes if home]


def _session_workspaces() -> list[Path]:
    """Folders that sessions brought as their own ``/workspace``. The registration outlives the container, which
    idle cleanup or a teardown removes while the folder and its files stay."""
    from tools.terminal_tool import _task_env_overrides

    if not _cwd_mount_enabled() or _workspace_volume_taken():
        return []
    _tenv, persistent = _scope()
    # As the terminal mounts them: a persistent container takes only a folder its session picked, never an untagged one.
    unmounted = ("process", None) if persistent() else ("process",)
    cwds = {cwd for o in list(_task_env_overrides.values()) if o.get("cwd_source") not in unmounted
            and isinstance(cwd := o.get("cwd"), str) and cwd.strip()}
    return [root for cwd in cwds for root in _mounted_workspace_cwd(cwd)]


def _inferred_docker_mounts() -> list[tuple[Path, Path]]:
    """The ``/workspace`` and ``/root`` mounts that come from no ``docker_volumes`` entry. Any session's folder and
    sandbox count, since a host path does not say whose container it belongs to."""
    from gateway.platforms.base import _docker_env_active
    from terminal_backends.environment import get_sandbox_dir

    if not _docker_env_active():
        return []
    roots = _default_docker_workspace_host_roots()
    if _cwd_mount_enabled() and not _workspace_volume_taken():
        roots = [*roots, *_mounted_workspace_cwd()]  # a container that is not persistent mounts it too
    mounts = [(root, Path("/workspace")) for root in (*roots, *_session_workspaces())]
    with contextlib.suppress(OSError):
        sandboxes = get_sandbox_dir() / "docker"
        mounts += [(root, Path(container)) for leaf, container in (("workspace", "/workspace"), ("home", "/root"))
                   for root in sandboxes.glob(f"*/{leaf}")]
    return mounts


def _holds_link(folder: str, tree: dict) -> bool:
    """True when a path of ``tree`` (nested names) below ``folder`` is, or passes through, a symlink."""
    for name, below in tree.items():
        path = os.path.join(folder, name)
        try:
            mode = os.lstat(path).st_mode
        except (OSError, ValueError):  # missing; ValueError: a NUL in the configured home
            continue
        if stat.S_ISLNK(mode) or (below and stat.S_ISDIR(mode) and _holds_link(path, below)):
            return True
    return False


def _mounts_for_target(
    target: Path, mounts: list[tuple[Path, Path]], homes: list[Path],
) -> list[tuple[Path, Path]]:
    """The ``mounts`` whose stores can be ``target``: it lies in the folder, or a store there is a link and so can
    lead anywhere. An old install has hundreds of sandboxes, and resolving every store in each is slow."""
    from gateway.platforms.base import _path_is_within

    stores, trees = _credential_stores(homes, []), {}
    for container in {container for _, container in mounts}:
        trees[container] = tree = {}
        for store in stores:
            node = tree
            for name in store.relative_to(container).parts if _path_is_within(store, container) else ():
                node = node.setdefault(name, {})
    return [(host, container) for host, container in mounts
            if deny_path_under(target, host.resolve()) or _holds_link(str(host), trees[container])
            or any(_mounted_profile_homes(home, [(host, container)]) for home in homes)]


def _mounted_profile_homes(home: Path, mounts: list[tuple[Path, Path]]) -> set[Path]:
    """``<home>/.hermes/profiles/<name>`` for every named profile ``mounts`` (host, container) bring in."""
    profiles = home / ".hermes" / "profiles"
    homes: set[Path] = set()
    for host, container in mounts:
        if profiles in container.parents:
            homes.add(profiles / container.relative_to(profiles).parts[0])
        elif container == profiles or container in profiles.parents:
            with contextlib.suppress(OSError, ValueError):  # ValueError: a NUL in the configured home
                homes.update(profiles / p.name for p in (host / profiles.relative_to(container)).iterdir())
    return homes


def _credential_stores(homes: list[Path], mounts: list[tuple[Path, Path]]) -> list[Path]:
    """Container paths of the credential stores in ``homes`` and in the named profiles ``mounts`` bring in."""
    from gateway.platforms.base import _MEDIA_DELIVERY_DENIED_HOME_SUBPATHS, _ROOT_CREDENTIAL_PATHS

    hermes_homes = [h for home in homes for h in (home / ".hermes", *_mounted_profile_homes(home, mounts))]
    stores = [home / rel for home in (*homes, *(h / "home" for h in hermes_homes))
              for rel in _MEDIA_DELIVERY_DENIED_HOME_SUBPATHS]
    return stores + [home / rel for home in hermes_homes for rel in _ROOT_CREDENTIAL_PATHS]


def _on_link(path: Path, mounts: list[tuple[Path, Path]]) -> bool:
    """True when this machine sees a symlink on container ``path`` in one of the ``mounts`` that hold it, or cannot
    tell: a root container's private folder is closed to this process."""
    for host, container in mounts:
        at = str(host)
        for name in path.parts[len(container.parts):] if container in path.parents else ():
            at = os.path.join(at, name)
            try:
                info = os.lstat(at)
                # Windows stores a container's link as a reparse point that Python does not report as a symlink.
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    return True
            except PermissionError:
                return True
            except (OSError, ValueError):  # missing; ValueError: a configured home or folder no file name can spell
                break
    return False


def _container_link_targets(env, homes: list[Path]) -> list[Path]:
    """Host places the credential stores of running container ``env`` lead to through links, as the container follows
    them: a link made in there has a container path as its target, which is another place on this machine. The
    container is asked, and only about paths this machine sees a link on, or may not look at, in one of its folders.
    A container that is gone cannot be asked and no host path says what it mounted: its links lead where this machine
    follows them."""
    seen = [(host, _container_path(str(container))) for host, container in live_container_mounts(env)]
    mounts = [(host, container) for host, container in seen if host is not None]
    profiles = [home / ".hermes" / "profiles" for home in homes]  # a link there hides the names from this machine
    linked = [spelled for path in (*_credential_stores(homes, mounts), *profiles)
              if "\0" not in (spelled := path.as_posix()) and _on_link(path, mounts)]  # a NUL in the configured home
    # Looked up with a name in there, whatever it is: that also fails when only the folder itself is closed.
    unlisted = [f"{spelled}/" for path in profiles
                if "\0" not in (spelled := path.as_posix()) and _on_link(path / "name", mounts)]
    below = [store.relative_to("/.hermes").as_posix() for store in _credential_stores([Path("/")], [])
             if Path("/.hermes") in store.parents]  # the stores of one profile; the container knows the profiles
    ask = getattr(env, "real_paths", None)  # only the Docker backend has links this machine reads another way
    led: list[Path] = []
    # Asked apart: going through many profiles can run into the time limit, and must not cost the other answers.
    answers = {**(ask(linked) if linked else {}), **(ask(unlisted, below) if unlisted else {})} if ask else {}
    for path, to in ((Path(p), Path(real)) for p, real in answers.items()):
        holding = [(host, container) for host, container in seen if container == to or container in to.parents]
        deepest = max((len(container.parts) for _, container in holding), default=0)  # a named volume hides what is below
        at = [host.joinpath(*to.parts[len(container.parts):]) for host, container in holding
              if host is not None and len(container.parts) == deepest]
        if path in profiles:
            led += [host.joinpath(*store.parts[len(path.parts):]) for host in at
                    for store in _credential_stores(homes, [(host, path)]) if path in store.parents]
        else:  # and what is mounted inside the folder it leads to
            led += at + [host for host, container in mounts if to in container.parents]
    return led


def _stores_on_host(homes: list[Path], mounts: list[tuple[Path, Path]]) -> list[Path]:
    """Host side of the credential stores in the container ``homes``, in each of the ``mounts`` that holds one."""
    mounts = list(dict.fromkeys((host, _container_path(str(container))) for host, container in mounts))
    # One path holds the other when the shorter one's parts lead the longer one's.
    return [host.joinpath(*store.parts[len(container.parts):])
            for store in _credential_stores(homes, mounts) for host, container in mounts
            if all(a == b for a, b in zip(container.parts, store.parts))]


def docker_volume_credential_paths(target: Path | None = None) -> list[Path]:
    """Host side of the container home's credential stores in every mount a container path is looked up in, and in what
    a running container was started with, which stays readable there after the setting is edited; or only those that
    matter for the resolved host path ``target``."""
    try:
        running = _running_containers()
        known = (*_configured_volume_mounts(), *_running_container_mounts(running))
        inferred = _inferred_docker_mounts()
    except TerminalPolicyUnavailable:  # no container runs under a refused policy
        return []
    homes = _container_homes()
    if target is not None:
        inferred = _mounts_for_target(target, inferred, homes)
    paths = _stores_on_host(homes, [*known, *inferred])
    for env in running:
        recorded = getattr(env, "container_homes", None)  # the settings of this turn can name another home
        own = [home for home in map(_container_path, recorded() if recorded else ()) if home not in homes]
        paths += _stores_on_host(own, _running_container_mounts([env]))
        paths += _container_link_targets(env, [*homes, *own])
    return paths


async def stage_docker_media(
    media_files: list, local_files: list, cleanup: contextlib.ExitStack | contextlib.AsyncExitStack | None,
    *, dropped_paths: set[str] | None = None,
) -> tuple[list, list]:
    """Keep validation and history on original paths; only the transport sees private copies.
    The container can relink its mounts while the final text is sent, so on Linux a path that
    cannot be pinned where validation resolved it is dropped, not sent by name; only a file still
    in place but unreadable (a failed handback) keeps its name."""
    from gateway.platforms.base import BasePlatformAdapter, _docker_env_active
    from terminal_backends.docker_ownership import regular_file_in_place
    if cleanup is None or not (media_files or local_files) or not _docker_env_active():
        return media_files, local_files
    staged, must_pin = {}, set()
    for path in dict.fromkeys([p for p, _ in media_files] + local_files):
        readable = os.access(path, os.R_OK)
        if sys.platform != "linux":
            if "docker" not in Path(path).parts and readable:
                continue
        elif readable or not regular_file_in_place(path):
            must_pin.add(path)
        try:
            # Own the directory before yielding: cancellation unlinks even an in-progress
            # copy. The worker never recreates it, and Linux permits unlink of an open file.
            directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="hermes-attachment-"))
            dest = await asyncio.to_thread(Path(directory, Path(path).name).resolve)
            dest.touch(mode=0o600, exist_ok=False)
            if await asyncio.to_thread(_stage_file, path, dest):
                staged[path] = str(dest)
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.debug("Docker MEDIA staging failed: %s", e)
    if unpinned := must_pin.difference(staged):
        if dropped_paths is not None:
            dropped_paths.update(unpinned)
        logger.warning("Skipping %d attachment(s) that changed after validation", len(unpinned))
    if staged:
        paths = BasePlatformAdapter.staged_media_paths
        cleanup.callback(_reset_staged_paths, paths, paths.set(paths.get().union(staged.values())))
    return ([(staged.get(p, p), voice) for p, voice in media_files if p not in unpinned],
            [staged.get(p, p) for p in local_files if p not in unpinned])


def _reset_staged_paths(paths, token) -> None:
    """Restore the turn's staged set. An abandoned turn is closed from another thread, where the
    token's Context is not current: ``reset`` raises ValueError there, and that Context dies with
    the turn, so there is nothing to restore. Swallowing it keeps ``close()`` from skipping the
    turn's other cleanup; a reused token still raises (RuntimeError)."""
    with contextlib.suppress(ValueError):
        paths.reset(token)


async def send_pinned_media(send, media: tuple[str, bool], path_kw: str, **kwargs):
    """``send`` one validated attachment from its pinned copy, kept until the send returns."""
    from gateway.platforms.base import SendResult
    async with contextlib.AsyncExitStack() as cleanup:
        staged, _ = await stage_docker_media([media], [], cleanup)
        if not staged:
            return SendResult(success=False, error="attachment changed after validation")
        return await send(**{path_kw: staged[0][0]}, **kwargs)


def read_pinned_media(path: str, max_bytes: int) -> bytes | None:
    """A validated attachment's bytes, read without following a link the container placed after
    validation; None if it is no longer a readable regular file there or exceeds ``max_bytes``."""
    from gateway.platforms.base import _docker_env_active
    from terminal_backends.docker_ownership import open_sandbox_media
    pinned = _docker_env_active() and sys.platform == "linux"
    source = open_sandbox_media(path, lambda: None) if pinned else open(path, "rb")
    if source is None:
        return None
    with source:
        data = source.read(max_bytes + 1)
    return data if len(data) <= max_bytes else None


def _stage_file(path: str, dest: Path) -> bool:
    from terminal_backends.docker import find_docker
    from terminal_backends.docker_ownership import open_sandbox_media
    source = open_sandbox_media(path, find_docker)
    if source is None:
        return False
    with source, dest.open("r+b") as output:
        shutil.copyfileobj(source, output)
    return True
