"""Daytona cloud execution environment.

Runs commands in Daytona cloud sandboxes via the Python SDK. Persistent mode stops
the sandbox on cleanup and resumes it next time, preserving the filesystem.
"""

import contextlib
import hashlib
import logging
import math
import os
import re
import shlex
import stat
import threading
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from agent.secret_scope import get_secret, serves_routed_profile
from hermes_cli.terminal_env import DaytonaConfigError, DaytonaSettings, validate_daytona_mount_path
from hermes_constants import get_hermes_home, get_real_home, hermes_home_key
from terminal_backends.environment import BaseEnvironment
from terminal_backends.environment_output import _ThreadedProcessHandle
from terminal_backends.file_sync import (
    FileSyncManager, iter_sync_files, quoted_mkdir_command, quoted_rm_command, unique_parent_dirs)
from terminal_backends.remote_common import ensure_lazy_dep

if TYPE_CHECKING:
    from daytona import Sandbox

logger = logging.getLogger(__name__)

_PROJECT_LIMIT = 100 * 1024 * 1024
_EXCLUDED_NAMES = frozenset({
    ".git", ".hg", ".svn", ".hermes", ".daytona", "__pycache__", "node_modules", ".tox",
    ".mypy_cache", ".pytest_cache", ".venv", "venv", ".aws", ".azure", ".gcloud", ".gnupg",
    ".kube", ".ssh", ".docker", ".npmrc", ".pypirc", ".netrc", ".git-credentials", ".dockercfg",
    "credentials.json", "id_rsa", "id_ed25519", "id_dsa", "id_ecdsa",
})


def _excluded(name: str) -> bool:
    name = name.casefold()
    return (name in _EXCLUDED_NAMES or name.startswith((".env", "secret")) or ".secret." in name
            or name.endswith((".pem", ".key", ".p12", ".pfx", ".crt", ".cert", ".secret",
                              ".secrets", ".secrets.yaml", ".secrets.yml")))


def project_source(source: str) -> Path:
    """The only upload authority is the configured local directory, never the terminal cwd."""
    if not source:
        raise DaytonaConfigError("terminal.daytona_sync_cwd requires terminal.daytona_sync_cwd_source")
    try:
        root = Path(source).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        raise DaytonaConfigError("Cannot resolve terminal.daytona_sync_cwd_source on this host") from None
    if not root.is_dir():
        raise DaytonaConfigError("terminal.daytona_sync_cwd_source must be an existing directory")
    homes = (Path.home().resolve(), Path(get_real_home()).resolve(), get_hermes_home().resolve())
    if (root == root.parent or any(home.is_relative_to(root) for home in homes)
            or root.is_relative_to(homes[-1]) or any(_excluded(part) for part in root.parts)):
        raise DaytonaConfigError("terminal.daytona_sync_cwd_source must be a project outside protected directories")
    return root


def _project_files(source: str) -> list[tuple[bytes, str]]:
    """Capture a bounded point-in-time upload before touching a new or persistent sandbox.

    Pass bytes to the SDK so it cannot reopen a path replaced by a link after selection.
    """
    root = project_source(source)
    files = []
    remaining = _PROJECT_LIMIT

    def walk_error(error: OSError) -> None:
        raise error

    for parent, dirs, names in os.walk(root, onerror=walk_error):
        directory = Path(parent)
        # resolve also catches directory junctions on Windows, including on Python 3.11.
        dirs[:] = [d for d in dirs if not _excluded(d) and not (directory / d).is_symlink()
                   and (directory / d).resolve(strict=True) == directory / d]
        for name in names:
            if _excluded(name):
                continue
            path = directory / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or path.resolve(strict=True) != path:
                continue
            if info.st_size > remaining:
                raise DaytonaConfigError("Daytona project upload exceeds the 100 MiB limit")
            with path.open("rb") as stream:
                if not os.path.samestat(info, os.fstat(stream.fileno())):
                    raise DaytonaConfigError("Daytona project file changed while preparing the upload")
                content = stream.read(info.st_size + 1)
            if len(content) != info.st_size:
                raise DaytonaConfigError("Daytona project file changed while preparing the upload")
            remaining -= len(content)
            files.append((content, path.relative_to(root).as_posix()))
    return files


def _sandbox_identity(settings: DaytonaSettings, task_id: str) -> tuple[str, dict[str, str]]:
    profile = hashlib.sha256(hermes_home_key().encode()).hexdigest()[:8]
    # Multiplex cache keys can include a local profile path or a chat address.
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", task_id):
        task_id = hashlib.sha256(task_id.encode()).hexdigest()[:16]
    prefix = settings.name_prefix
    name = {
        "task": f"{prefix}-{task_id}",
        "profile": f"{prefix}-{profile}-{task_id}",
        "global": prefix,
        "legacy": f"hermes-{task_id}",
    }[settings.name_scope]
    labels = {k: v for k, v in settings.labels.items() if not k.startswith("hermes_")}
    labels.update(hermes_task_id=task_id, hermes_profile_id=profile, hermes_backend="daytona")
    return name, labels


def _check_workspace_mounts(sandbox: "Sandbox") -> None:
    for mount in sandbox.volumes or ():
        validate_daytona_mount_path(mount.mount_path, True)


def _create_params(sdk: Any, settings: DaytonaSettings, name: str, labels: dict[str, str],
                   image: str, cpu: int, memory: int, disk: int) -> Any:
    """Only image builds take resource overrides. Snapshot resources belong to Daytona."""
    # The SDK interprets 0 as deletion on stop. Leave the default unset for persistent sandboxes.
    delete_interval = 0 if settings.delete_on_stop else settings.auto_delete_interval or None
    common = dict(
        name=name, labels=labels, language=settings.language or None,
        auto_stop_interval=settings.auto_stop_interval,
        auto_archive_interval=settings.auto_archive_interval or None,
        auto_delete_interval=delete_interval, ephemeral=settings.ephemeral or None,
        env_vars=settings.env_vars or None, network_block_all=settings.network_block_all or None,
        network_allow_list=settings.network_allow_list or None,
        volumes=[sdk.VolumeMount(**mount) for mount in settings.volume_mounts] or None,
    )
    if settings.create_mode == "snapshot":
        return sdk.CreateSandboxFromSnapshotParams(snapshot=settings.snapshot, **common)
    disk_gib = max(1, math.ceil(disk / 1024))
    if disk_gib > 10:
        logger.warning("Daytona: requested disk (%dGB) exceeds platform limit (10GB). Capping to 10GB.", disk_gib)
    resources = sdk.Resources(cpu=cpu, memory=max(1, math.ceil(memory / 1024)), disk=min(disk_gib, 10),
                              gpu=settings.gpu or None)
    return sdk.CreateSandboxFromImageParams(image=image, resources=resources, **common)


class DaytonaEnvironment(BaseEnvironment):
    """Daytona cloud sandbox execution backend.

    Spawn-per-call via _ThreadedProcessHandle wrapping blocking SDK calls; cancel_fn
    is wired to sandbox.stop() for interrupts. Shell timeout wrapper kept (SDK timeout unreliable).
    """

    _stdin_mode = "payload"
    # The askpass prologue checks sudo ``-A`` support inside each command, so no capability probe
    # runs here (a timed-out probe could only be cancelled by stopping the sandbox).
    _sudo_askpass_runtime_checked = True

    def __init__(self, image: str, cwd: str | None = None, timeout: int = 60, cpu: int = 1,
                 memory: int = 5120, disk: int = 10240, persistent_filesystem: bool = True,
                 task_id: str = "default", *, settings: DaytonaSettings | None = None):
        super().__init__(cwd=cwd or "/home/daytona", timeout=timeout)
        self._lock = threading.Lock()
        self._sandbox = None
        self._sync_manager = None
        self._persistent = persistent_filesystem
        settings = settings or DaytonaSettings()

        # With no key the SDK falls back to os.environ and the cwd .env: another profile's account.
        api_key = get_secret("DAYTONA_API_KEY")
        if not api_key and serves_routed_profile():
            raise ValueError("DAYTONA_API_KEY is not set for this profile: add it to this profile's .env "
                             "(or its secret source). Another profile's Daytona key is never used.")
        project = _project_files(settings.sync_cwd_source) if settings.sync_cwd else []
        ensure_lazy_dep("daytona")
        import daytona  # health: allow PLC0415 -- optional SDK is provisioned above only for this backend

        self._SandboxState = daytona.SandboxState
        self._daytona = daytona.Daytona(daytona.DaytonaConfig(api_key=api_key))
        name, labels = _sandbox_identity(settings, task_id)
        existing = self._find_sandbox(daytona, name, labels) if self._persistent else None
        already_running = False
        if existing is not None:
            if settings.sync_cwd:
                # List results omit volumes. Never infer mount safety from the new config alone.
                existing.refresh_data()
                _check_workspace_mounts(existing)
            already_running = existing.state == daytona.SandboxState.STARTED
            if not already_running:
                existing.start()
            self._sandbox = existing
            logger.info("Daytona: resumed sandbox %s", existing.id)
        else:
            params = _create_params(daytona, settings, name, labels, image, cpu, memory, disk)
            self._sandbox = self._daytona.create(params)
            logger.info("Daytona: created sandbox %s", self._sandbox.id)

        try:
            self._prepare_session(cwd, project)
            # Shared sandbox cwd can change after another session's cd. Keep the initial anchor.
            self.project_cwd = self.cwd if settings.sync_cwd else None
        except Exception:
            # Don't stop a running sandbox we didn't start, or sync partial state back.
            self._sync_manager = None
            if already_running:
                self._sandbox = None
            else:
                self.cleanup()
            raise

    @property
    def _active_sandbox(self) -> "Sandbox":
        if self._sandbox is None:
            raise RuntimeError("Daytona sandbox is no longer active")
        return self._sandbox

    def _find_sandbox(self, sdk: Any, name: str, labels: dict[str, str]) -> "Sandbox | None":
        try:
            return self._daytona.get(name)
        except sdk.DaytonaNotFoundError:
            query = sdk.ListSandboxesQuery(labels=labels, limit=1)
            return next(iter(self._daytona.list(query)), None)

    def _prepare_session(self, cwd: str | None, project: list[tuple[bytes, str]]) -> None:
        self._remote_home = "/root"
        with contextlib.suppress(Exception):
            home = self._active_sandbox.process.exec("echo $HOME").result.strip()
            if home.startswith("/"):
                self._remote_home = home
                if cwd is None:
                    self.cwd = home
        self._hermes_sandbox_home = self._remote_home
        if cwd == "~" or (cwd and cwd.startswith("~/")):
            self.cwd = self._remote_home + cwd[1:]
        if project:
            # Both creation and start can return updated mount details.
            _check_workspace_mounts(self._active_sandbox)
            destination = self._upload_project(project)
            if cwd is None:
                self.cwd = destination
            logger.info("Daytona: uploaded %d files to %s", len(project), destination)
        self._sync_manager = FileSyncManager(
            get_files_fn=lambda: iter_sync_files(f"{self._remote_home}/.hermes"),
            upload_fn=self._daytona_upload, delete_fn=self._daytona_delete,
            bulk_upload_fn=self._daytona_bulk_upload, bulk_download_fn=self._daytona_bulk_download)
        self._sync_manager.sync(force=True)
        self.init_session()

    def _prepare_upload_dirs(self, command: str) -> None:
        response = self._active_sandbox.process.exec(command)
        if response.exit_code != 0:
            raise RuntimeError(f"Daytona could not prepare upload directories (exit {response.exit_code})")

    def _upload_project(self, project: list[tuple[bytes, str]]) -> str:
        """Never clear or overwrite a resumed sandbox's workspace, including previous uploads."""
        destination = f"/workspace/hermes-{uuid.uuid4().hex}"
        self._prepare_upload_dirs(f"test ! -L /workspace && mkdir -p /workspace && mkdir -m 700 {destination}")
        try:
            self._daytona_bulk_upload([(data, f"{destination}/{relative}") for data, relative in project])
        except Exception:
            # Only this attempt's private, exclusively created directory belongs to us.
            try:
                self._active_sandbox.fs.delete_file(destination, recursive=True)
            except Exception:
                logger.warning("Daytona: could not remove incomplete upload %s", destination, exc_info=True)
            raise
        return destination

    def _daytona_upload(self, host_path: str, remote_path: str) -> None:
        """Upload a single file via Daytona SDK."""
        # remote_path is a POSIX path on the sandbox; never run it through the
        # host's Path (Windows would mangle the separators into backslashes).
        parent = str(PurePosixPath(remote_path).parent)
        self._prepare_upload_dirs(quoted_mkdir_command([parent]))
        self._active_sandbox.fs.upload_file(host_path, remote_path)

    def _daytona_bulk_upload(self, files: list[tuple[Any, str]]) -> None:
        """Upload many files in one multipart POST via ``sandbox.fs.upload_files()``."""
        from daytona.common.filesystem import FileUpload

        if not files:
            return
        parents = unique_parent_dirs(files)
        if parents:
            self._prepare_upload_dirs(quoted_mkdir_command(parents))
        self._active_sandbox.fs.upload_files(
            [FileUpload(source=source, destination=remote_path) for source, remote_path in files])

    def _daytona_bulk_download(self, dest: Path) -> None:
        """Download remote .hermes/ as a tar archive."""
        rel_base = f"{self._remote_home}/.hermes".lstrip("/")
        # PID-suffixed remote temp path avoids collisions if sync_back runs concurrently.
        remote_tar = f"/tmp/.hermes_sync.{os.getpid()}.tar"  # no-tmp: ok — remote sandbox path
        # --exclude: live sockets cannot be archived ("socket ignored") and must not fail the download.
        self._active_sandbox.process.exec(
            f"tar cf {shlex.quote(remote_tar)} --exclude='*.sock' -C / {shlex.quote(rel_base)}")
        self._active_sandbox.fs.download_file(remote_tar, str(dest))
        with contextlib.suppress(Exception):  # best-effort cleanup
            self._active_sandbox.process.exec(f"rm -f {shlex.quote(remote_tar)}")

    def _daytona_delete(self, remote_paths: list[str]) -> None:
        self._active_sandbox.process.exec(quoted_rm_command(remote_paths))

    def _ensure_sandbox_ready(self) -> None:
        """Restart sandbox if it was stopped (e.g., by a previous interrupt)."""
        self._active_sandbox.refresh_data()
        if self._active_sandbox.state in {self._SandboxState.STOPPED, self._SandboxState.ARCHIVED}:
            self._active_sandbox.start()
            logger.info("Daytona: restarted sandbox %s", self._active_sandbox.id)

    def _before_execute(self) -> None:
        with self._lock:
            self._ensure_sandbox_ready()
        if self._sync_manager:
            self._sync_manager.sync()

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None):
        sandbox, lock = self._active_sandbox, self._lock
        # Guarded by ``lock`` so cancel() and dispatch agree on whether the shell
        # has taken ownership of (opened + unlinked) the staged stdin file.
        state: dict[str, Any] = {"cancelled": False, "staged": None, "dispatched": False}

        def scrub_staged():  # caller holds ``lock``
            if state["staged"] and not state["dispatched"]:
                # Uploaded but never dispatched: nothing else will unlink it.
                # Once dispatched the user shell rm's it before running cmd.
                with contextlib.suppress(Exception):
                    sandbox.fs.delete_file(state["staged"])
                state["staged"] = None

        def cancel():
            with lock:
                state["cancelled"] = True
                scrub_staged()
                with contextlib.suppress(Exception):
                    sandbox.stop()

        def exec_fn() -> tuple[str, int]:
            command = cmd_string
            if stdin_data:  # empty stdin == no stdin, as on base (heredoc skipped it)
                with lock:
                    if state["cancelled"]:
                        return ("", 130)
                remote_stdin = self._staged_stdin_path()
                sandbox.fs.upload_file(stdin_data.encode("utf-8", "surrogateescape"), remote_stdin)
                with lock:
                    state["staged"] = remote_stdin
                sandbox.fs.set_file_permissions(remote_stdin, mode="600")
                command = self._redirect_stdin_from_file(cmd_string, remote_stdin)
            shell_cmd = f"bash {'-l ' if login else ''}-c {shlex.quote(command)}"
            with lock:
                if state["cancelled"]:
                    # cancel() may have run mid-upload, before ``staged`` was set.
                    scrub_staged()
                    return ("", 130)
                state["dispatched"] = True
            response = sandbox.process.exec(shell_cmd, timeout=timeout)
            return (response.result or "", response.exit_code)

        return _ThreadedProcessHandle(exec_fn, cancel_fn=cancel)

    def cleanup(self):
        with self._lock:
            if self._sandbox is None:
                return
            # sync_back runs inside the lock and after the None guard so an
            # already-cleaned-up env can't trigger a 3-attempt retry storm on a nil sandbox.
            if self._sync_manager:
                logger.info("Daytona: syncing files from sandbox...")
                try:
                    self._sync_manager.sync_back()
                except Exception as e:
                    logger.warning("Daytona: sync_back failed: %s", e)
            try:
                if self._persistent:
                    self._sandbox.stop()
                    logger.info("Daytona: stopped sandbox %s (filesystem preserved)", self._sandbox.id)
                else:
                    self._daytona.delete(self._sandbox)
                    logger.info("Daytona: deleted sandbox %s", self._sandbox.id)
            except Exception as e:
                logger.warning("Daytona: cleanup failed: %s", e)
            self._sandbox = None
