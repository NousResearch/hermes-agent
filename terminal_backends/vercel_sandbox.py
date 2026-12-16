"""Vercel Sandbox execution environment.

Runs commands in Vercel cloud sandboxes through the shared ``BaseEnvironment``
shell contract. With persistence enabled, task-scoped snapshot ids are stored
under ``HERMES_HOME`` and new sandboxes are restored from them on task reuse.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shlex
import threading
import time
from datetime import timedelta
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import (build_profile_secret_scope, get_secret_str, reset_multiplex_context, serves_routed_profile,
                                set_multiplex_context)
from hermes_cli.config_defaults import DEFAULT_VERCEL_IMAGE
from hermes_cli.env_loader import hydrate_profile_secret_sources
from hermes_constants import get_default_hermes_root, get_hermes_home, hermes_home_key
from terminal_backends.environment import BaseEnvironment, _update_json_store
from terminal_backends.environment_output import _ThreadedProcessHandle
from terminal_backends.file_sync import (
    FileSyncManager, iter_sync_files, quoted_rm_command, sync_back_tar_excludes)
from tui_gateway.launch_profile_policy import launch_secret_scope
from utils import read_json_or_empty

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from vercel.sandbox import Sandbox, SandboxStatus, WriteFile

DEFAULT_VERCEL_CWD = "/vercel/sandbox"
_DEFAULT_CONTAINER_DISK_MB = 51200
_CREATE_RETRY_ATTEMPTS = 3
_TRANSIENT_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
_RUNNING_WAIT_TIMEOUT = timedelta(seconds=30)
_VERCEL_MB_PER_VCPU = 2048
# "1 or an even number of vCPUs between 2 and 32": https://vercel.com/docs/sandbox/pricing#active-cpu
_VERCEL_MAX_VCPUS = 32
_TOKEN_VARS = ("VERCEL_TOKEN", "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID")


def _ensure_vercel_sdk() -> None:
    """Lazy-install vercel SDK on demand. Idempotent."""
    # The SDK (>=0.7) ships default-on telemetry; Hermes policy is opt-in only, so disable it
    # before the SDK is imported. setdefault: an explicit user value is never overridden.
    os.environ.setdefault("VERCEL_TELEMETRY_DISABLED", "1")
    try:
        from pm import ensure_import as _lazy_ensure
    except ImportError:
        return  # pm unavailable — vercel's own import sites decide
    try:
        _lazy_ensure("vercel")
    except Exception as e:
        raise ImportError(str(e))


_WRITE_RETRY_ATTEMPTS = 3


@cache
def _transport_error_types() -> tuple[type[BaseException], ...]:
    """Network exceptions of every HTTP stack the SDK may raise from.

    vercel >= 0.12 moved the sandbox client from httpx to httpx2, a separate
    distribution whose exceptions do not subclass httpx's.
    """
    types: list[type[BaseException]] = [httpx.NetworkError, httpx.ProtocolError, httpx.ReadError]
    try:
        import httpx2
    except ImportError:
        return tuple(types)
    return (*types, httpx2.NetworkError, httpx2.ProtocolError, httpx2.ReadError)


def _is_transient_vercel_error(exc: BaseException) -> bool:
    """True when any exception in the cause/context chain looks retryable."""
    seen: set[int] = set()
    error: BaseException | None = exc
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        codes = (getattr(error, "status_code", None), getattr(getattr(error, "response", None), "status_code", None))
        status = next((c for c in codes if isinstance(c, int)), None)
        name = type(error).__name__.lower()
        if (status in _TRANSIENT_STATUS_CODES
                or isinstance(error, _transport_error_types())
                or "ratelimit" in name or "servererror" in name):
            return True
        error = error.__cause__ or error.__context__
    return False


def _retry_vercel_call(label: str, callback, *, attempts: int):
    for attempt in range(1, attempts + 1):
        try:
            return callback()
        except Exception as exc:
            if attempt >= attempts or not _is_transient_vercel_error(exc):
                raise
            logger.warning("Vercel: %s failed (%s); retrying %d/%d", label, exc, attempt, attempts)
            time.sleep(0.1 * attempt)


def _result_parts(result: Any) -> tuple[str, int]:
    """(output, returncode) from an SDK command result; tolerates raw strings and older result shapes."""
    try:
        value = result.output()
    except (AttributeError, TypeError):
        value = result
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    exit_code = getattr(result, "exit_code" if hasattr(result, "exit_code") else "returncode", None)
    return ("" if value is None else str(value)), (exit_code if isinstance(exit_code, int) else 1)


def _snapshot_store() -> Path:
    return get_hermes_home() / "vercel_sandbox_snapshots.json"


def _load_snapshots() -> dict:
    return read_json_or_empty(_snapshot_store())


def _store_snapshot(task_id: str, snapshot_id: str) -> None:
    if task_id and snapshot_id:
        _update_json_store(_snapshot_store(), lambda snapshots: snapshots.update({task_id: snapshot_id}))


def _delete_snapshot(task_id: str, snapshot_id: str) -> None:
    """Drop the stored id for ``task_id`` only if it still equals ``snapshot_id``."""
    def update(snapshots: dict) -> None:
        if task_id and snapshots.get(task_id) == snapshot_id:
            snapshots.pop(task_id)

    _update_json_store(_snapshot_store(), update)


def _extract_snapshot_id(snapshot: Any) -> str | None:
    """Accept SDK objects or raw dicts; attribute lookup first, then dict keys."""
    getters = [lambda k: getattr(snapshot, k, None)] + ([snapshot.get] if isinstance(snapshot, dict) else [])
    candidates = (get(key) for get in getters for key in ("snapshot_id", "snapshotId", "id"))
    return next((v for v in candidates if isinstance(v, str) and v), None)


@cache
def _sandbox_status_type() -> type[SandboxStatus]:
    _ensure_vercel_sdk()
    from vercel.sandbox import SandboxStatus
    return SandboxStatus


def _sandbox_resources(cpu: float, memory: int) -> Any:
    """The SDK resource request for Hermes' ``container_cpu``/``container_memory``.

    Vercel sizes memory from the vCPU count (2048 MB each) and offers 1 or an even number of vCPUs
    up to 32; the SDK rejects odd counts and the 0.7.2 SDK does not enforce the maximum, so with a
    CPU count only the vCPUs are sent, rounded down to an offered count (at least 1, at most 32);
    ``container_memory`` is used only without one.
    """
    from vercel.sandbox import Resources  # health: allow PLC0415 -- optional [vercel] extra, loaded only when a sandbox is created

    vcpus = min(_VERCEL_MAX_VCPUS, max(1, math.floor(cpu) // 2 * 2)) if cpu > 0 else None
    if vcpus is not None:
        if memory > 0 and memory != vcpus * _VERCEL_MB_PER_VCPU:
            logger.info("Vercel: container_memory=%d ignored; %d vCPU sandboxes get %d MB",
                        memory, vcpus, vcpus * _VERCEL_MB_PER_VCPU)
        return Resources(vcpus=vcpus)
    return Resources(memory=memory) if memory > 0 else None


class RoutedCredentialsMissing(ValueError):
    """A routed profile's own secret scope lacks (or blanks) part of the token triple; ``missing`` names it."""

    def __init__(self, missing: tuple[str, ...]):
        self.missing = missing
        super().__init__(
            f"VERCEL_TOKEN, VERCEL_PROJECT_ID and VERCEL_TEAM_ID are not all set for this profile (missing "
            f"{', '.join(missing)}): add them to this profile's .env (or its secret source). Another profile's "
            "Vercel credentials are never used for it, and VERCEL_OIDC_TOKEN serves only a single-profile Hermes.")


def _routed_credentials() -> dict[str, str]:
    """``Sandbox.create`` credentials for a routed profile: its own token, project and team.

    A single-profile process passes none and keeps the SDK's own resolution (an OIDC token, else the
    process env). Without them the SDK reads ``os.environ``, which holds the launch profile's
    credentials, so a routed profile that lacks any of the three is refused before a request is sent.
    Read once per ``_create_sandbox`` call: its snapshot restore, the restore's retries, the fresh
    fallback and that create's retries all send the values captured then. A recreated sandbox reads
    them again, so a rotated token takes effect on the next sandbox. Every later call on a sandbox
    (commands, files, refresh, snapshot, stop) reuses the client ``Sandbox.create`` built from them.
    """
    if not serves_routed_profile():
        return {}
    values = {name: get_secret_str(name).strip() for name in _TOKEN_VARS}
    missing = tuple(name for name, value in values.items() if not value)
    if missing:
        raise RoutedCredentialsMissing(missing)
    return {"token": values["VERCEL_TOKEN"], "project_id": values["VERCEL_PROJECT_ID"],
            "team_id": values["VERCEL_TEAM_ID"]}


def multiplexed_gateway_credentials(home: Path) -> dict[str, str]:
    """``_routed_credentials()`` for profile *home* as the default profile's multi-profile gateway runs it, for a
    process that is not that gateway (``hermes doctor``, ``hermes status``). Raises ``RoutedCredentialsMissing``.

    That gateway binds ``owner_secret_scope`` as seen from ITS process: the default profile's ``.env`` and
    secret sources over the gateway's launch env (this process's env stands in for it), and any other
    profile's own ``.env`` and secret sources only, hydrated first; a shell export or the launch profile's
    value never reaches a named profile. The scope is built before multiplex semantics are entered, so
    reading the launch env here never freezes this process's launch snapshot."""
    if hermes_home_key(home) == hermes_home_key(get_default_hermes_root()):
        secrets = launch_secret_scope(home)
    else:
        hydrate_profile_secret_sources(home)
        secrets = build_profile_secret_scope(home, process_home=False)
    # Only the secret scope is read here, so the profile's terminal policy is not built.
    with contextlib.ExitStack() as stack:
        stack.callback(reset_multiplex_context, set_multiplex_context(True))
        stack.enter_context(bind_state(scope_for_profile(home), secrets=secrets, terminal=False))
        return _routed_credentials()


def _is_terminal(status: Any) -> bool:
    S = _sandbox_status_type()
    return status in {S.ABORTED, S.FAILED, S.STOPPED}


class VercelSandboxEnvironment(BaseEnvironment):
    """Vercel cloud sandbox backend."""

    _stdin_mode = "payload"
    # The askpass prologue checks sudo ``-A`` support inside each command, so no capability probe
    # runs here (a timed-out probe could only be cancelled by stopping the sandbox).
    _sudo_askpass_runtime_checked = True

    def __init__(self, runtime: str | None = None, cwd: str = DEFAULT_VERCEL_CWD, timeout: int = 60,
                 cpu: float = 1, memory: int = 5120, disk: int = _DEFAULT_CONTAINER_DISK_MB,
                 persistent_filesystem: bool = True, task_id: str = "default",
                 image: str | None = None):
        super().__init__(cwd=cwd, timeout=timeout)
        if disk not in {0, _DEFAULT_CONTAINER_DISK_MB}:
            raise ValueError(
                "Vercel Sandbox does not support configurable container_disk. "
                "Use the default shared setting.")
        self._persistent, self._task_id, self._requested_cwd = persistent_filesystem, task_id, cwd
        self._lock = threading.Lock()
        self._sandbox: Sandbox | None = None
        self._workspace_root = self._remote_home = DEFAULT_VERCEL_CWD
        self._sync_manager: FileSyncManager | None = None
        _ensure_vercel_sdk()
        resources = _sandbox_resources(cpu, memory)
        # Vercel rejects runtime+image together; runtimes are deprecated (Aug 2026), so a runtime is
        # only sent when the user still pins one, and then the image is dropped.
        if runtime:
            logger.warning("Vercel: terminal.vercel_runtime is deprecated by Vercel; set terminal.vercel_image "
                           "(default %s) instead", DEFAULT_VERCEL_IMAGE)
        self._create_kwargs = {
            "timeout": max(timedelta(seconds=max(self.timeout, 0)), timedelta(minutes=5)),
            "runtime": runtime or None,
            "image": None if runtime else (image or DEFAULT_VERCEL_IMAGE),
            "resources": resources}
        self._attach_fresh_sandbox(cwd)
        self._sync_manager.sync(force=True)
        self.init_session()

    def _require_sandbox(self) -> Sandbox:
        if self._sandbox is None:
            raise RuntimeError("Vercel sandbox is not attached")
        return self._sandbox

    def _remote_hermes_dir(self) -> str:
        return f"{self._remote_home.rstrip('/')}/.hermes"

    def _create_sandbox(self) -> Sandbox:
        _ensure_vercel_sdk()
        from vercel.sandbox import Sandbox
        create_kwargs = {**self._create_kwargs, **_routed_credentials()}
        snapshot_id = _load_snapshots().get(self._task_id) if self._persistent and self._task_id else None
        if isinstance(snapshot_id, str) and snapshot_id:
            try:
                source = {"type": "snapshot", "snapshot_id": snapshot_id}
                # A snapshot carries its own filesystem: Vercel refuses runtime with a snapshot
                # source, and the image would describe a base the snapshot already replaced.
                restore_kwargs = {k: v for k, v in create_kwargs.items() if k not in ("runtime", "image")}
                return _retry_vercel_call(
                    "sandbox restore", lambda: Sandbox.create(**restore_kwargs, source=source),
                    attempts=_CREATE_RETRY_ATTEMPTS)
            except Exception as exc:
                logger.warning("Vercel: failed to restore snapshot %s for task %s; falling back to a fresh sandbox: %s",
                               snapshot_id, self._task_id, exc)
                _delete_snapshot(self._task_id, snapshot_id)
        return _retry_vercel_call("sandbox create", lambda: Sandbox.create(**create_kwargs),
                                  attempts=_CREATE_RETRY_ATTEMPTS)

    def _attach_fresh_sandbox(self, requested_cwd: str) -> None:
        """Create a sandbox, wait until it runs, then wire cwd/home and the file sync manager."""
        self._sandbox = self._create_sandbox()
        self._wait_for_running()
        cwd = self._require_sandbox().sandbox.cwd
        self._workspace_root = cwd if cwd.startswith("/") else DEFAULT_VERCEL_CWD
        self._remote_home = self._detect_remote_home()
        container_base = self._remote_hermes_dir()
        self._sync_manager = FileSyncManager(
            get_files_fn=lambda: iter_sync_files(container_base),
            upload_fn=lambda host_path, remote_path: self._vercel_bulk_upload([(host_path, remote_path)]),
            delete_fn=self._vercel_delete,
            bulk_upload_fn=self._vercel_bulk_upload, bulk_download_fn=self._vercel_bulk_download)
        self.cwd = {"~": self._remote_home, "": self._workspace_root,
                    DEFAULT_VERCEL_CWD: self._workspace_root}.get(requested_cwd, requested_cwd)

    def _detect_remote_home(self) -> str:
        try:
            result = self._require_sandbox().run_command("sh", ["-lc", 'printf %s "$HOME"'], cwd=self._workspace_root)
        except Exception as exc:
            logger.debug("Vercel: home detection failed for task %s: %s", self._task_id, exc)
            return self._workspace_root
        home = _result_parts(result)[0].strip()
        return home if home.startswith("/") else self._workspace_root

    def _wait_for_running(self, timeout: timedelta = _RUNNING_WAIT_TIMEOUT) -> None:
        sandbox, running = self._require_sandbox(), _sandbox_status_type().RUNNING
        status = sandbox.status
        if status is None or status == running:
            return
        if _is_terminal(status):
            raise RuntimeError(f"Sandbox entered terminal state: {status}")
        try:
            sandbox.wait_for_status(running, timeout=max(timeout, timedelta(seconds=1)),
                                    poll_interval=timedelta(milliseconds=250))
        except TimeoutError as exc:
            status = sandbox.status
            if _is_terminal(status):
                raise RuntimeError(f"Sandbox entered terminal state: {status}") from exc
            raise RuntimeError(f"Sandbox did not reach running state (last status: {status})") from exc

    @staticmethod
    def _close_sandbox_client(sandbox: Sandbox | None) -> None:
        with contextlib.suppress(Exception):  # None sandbox -> AttributeError -> no-op
            sandbox.client.close()

    @staticmethod
    def _stop_sandbox(sandbox: Sandbox | None) -> None:
        with contextlib.suppress(Exception):  # None sandbox -> AttributeError -> no-op
            try:
                sandbox.stop(blocking=True, timeout=timedelta(seconds=15), poll_interval=timedelta(milliseconds=500))
            except TypeError:  # older SDKs: stop() takes no arguments
                sandbox.stop()

    def _snapshot_sandbox(self, sandbox: Sandbox) -> None:
        if not self._persistent or not self._task_id:
            return
        try:
            snapshot_id = _extract_snapshot_id(sandbox.snapshot())
        except Exception as exc:
            logger.warning("Vercel: filesystem snapshot failed for task %s: %s", self._task_id, exc)
            return
        if not snapshot_id:
            logger.warning("Vercel: filesystem snapshot for task %s did not return a snapshot id", self._task_id)
            return
        # snapshot() already stopped the sandbox: a failed metadata write must not escape cleanup
        # (it would skip the stop below and leave the closed env's processes unsettled).
        try:
            _store_snapshot(self._task_id, snapshot_id)
        except Exception as exc:
            logger.warning("Vercel: saving snapshot %s for task %s failed: %s", snapshot_id, self._task_id, exc,
                           exc_info=True)
            return
        logger.info("Vercel: saved filesystem snapshot %s for task %s", snapshot_id, self._task_id)

    def _ensure_sandbox_ready(self) -> None:
        """Reuse a healthy sandbox; recreate when refresh fails or it hit a terminal state."""
        sandbox = self._sandbox
        requested_cwd = self.cwd or self._requested_cwd or DEFAULT_VERCEL_CWD
        if sandbox is not None:
            try:
                sandbox.refresh()
            except Exception as exc:
                logger.warning("Vercel: sandbox refresh failed for task %s: %s; recreating", self._task_id, exc)
            else:
                status = sandbox.status
                if not _is_terminal(status):
                    self._wait_for_running()
                    return
                logger.warning("Vercel: sandbox entered state %s for task %s; recreating", status, self._task_id)
            self._close_sandbox_client(sandbox)
            self._mark_recreated()
        self._attach_fresh_sandbox(requested_cwd)

    def _run_checked(self, script: str, label: str) -> None:
        output, returncode = _result_parts(
            self._require_sandbox().run_command("bash", ["-lc", script], cwd=self._workspace_root))
        if returncode != 0:
            raise RuntimeError(f"Vercel {label} failed: {output.strip()}")

    def _vercel_bulk_upload(self, files: list[tuple[str, str]]) -> None:
        if not files:
            return
        payload: list[WriteFile] = [
            {"path": remote_path, "content": Path(host_path).read_bytes()} for host_path, remote_path in files]
        sandbox = self._require_sandbox()
        _retry_vercel_call("write_files", lambda: sandbox.write_files(payload), attempts=3)

    def _vercel_delete(self, remote_paths: list[str]) -> None:
        if remote_paths:
            self._run_checked(quoted_rm_command(remote_paths), "delete")

    def _vercel_bulk_download(self, dest_tar_path: Path) -> None:
        archive_member = self._remote_hermes_dir().lstrip("/")
        remote_tar = f"/tmp/.hermes_sync.{os.getpid()}.tar"  # no-tmp: ok — remote sandbox path
        sandbox = self._require_sandbox()
        try:
            # Exclude live sockets ("socket ignored") and host-canonical archive dirs.
            self._run_checked(
                f"tar cf {shlex.quote(remote_tar)} {sync_back_tar_excludes(archive_member)} -C / {shlex.quote(archive_member)}",
                "bulk download")
            sandbox.download_file(remote_tar, dest_tar_path)
        finally:
            with contextlib.suppress(Exception):
                sandbox.run_command("bash", ["-lc", f"rm -f {shlex.quote(remote_tar)}"], cwd=self._workspace_root)

    def _before_execute(self) -> None:
        with self._lock:
            self._ensure_sandbox_ready()
            if self._sync_manager is not None:
                self._sync_manager.sync()

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120, stdin_data: str | None = None):
        """``timeout`` is enforced by the base ``_wait_for_process`` via ``cancel_fn`` (the SDK has no
        per-exec timeout). Payload stdin is staged through the SDK so it never becomes a shell argv."""
        del timeout
        sandbox, workspace_root, lock = self._require_sandbox(), self._workspace_root, self._lock

        # Guarded by ``lock`` so cancel() and dispatch agree on whether the shell
        # has taken ownership of (opened + unlinked) the staged stdin file.
        state: dict[str, Any] = {"cancelled": False, "staged": None, "dispatched": False}

        def scrub_staged() -> None:  # caller holds ``lock``
            if state["staged"] and not state["dispatched"]:
                # Staged but never dispatched: scrub the payload (may hold a
                # sudo password). Once dispatched the user shell unlinks it
                # itself, so kill() sends no extra command.
                with contextlib.suppress(Exception):
                    sandbox.write_files([{"path": state["staged"], "content": b"", "mode": 0o600}])
                state["staged"] = None

        def cancel() -> None:
            with lock:
                state["cancelled"] = True
                scrub_staged()
                self._stop_sandbox(sandbox)

        def exec_fn() -> tuple[str, int]:
            command = cmd_string
            if stdin_data:  # empty stdin == no stdin, as on base (heredoc skipped it)
                with lock:
                    if state["cancelled"]:
                        return ("", 130)
                remote_stdin = self._staged_stdin_path()
                _retry_vercel_call(
                    "stdin upload",
                    lambda: sandbox.write_files([{
                        "path": remote_stdin,
                        "content": stdin_data.encode("utf-8", "surrogateescape"),
                        "mode": 0o600,
                    }]),
                    attempts=_WRITE_RETRY_ATTEMPTS,
                )
                command = self._redirect_stdin_from_file(cmd_string, remote_stdin)
                with lock:
                    state["staged"] = remote_stdin
            with lock:
                if state["cancelled"]:
                    # cancel() may have run mid-upload, before ``staged`` was set.
                    scrub_staged()
                    return ("", 130)
                state["dispatched"] = True
            return _result_parts(sandbox.run_command(
                "bash", ["-lc" if login else "-c", command], cwd=workspace_root))
        return _ThreadedProcessHandle(exec_fn, cancel_fn=cancel)

    def cleanup(self):
        with self._lock:
            sandbox, sync_manager = self._sandbox, self._sync_manager
            if sandbox is not None and sync_manager is not None:
                try:
                    sync_manager.sync_back()
                except Exception as exc:
                    logger.warning("Vercel: sync_back failed for task %s: %s", self._task_id, exc)
            self._sandbox = None
            self._sync_manager = None
        if sandbox is None:
            return
        self._snapshot_sandbox(sandbox)
        # Always stop the sandbox during cleanup to avoid resource leaks (matches Modal/Daytona).
        self._stop_sandbox(sandbox)
        self._close_sandbox_client(sandbox)
