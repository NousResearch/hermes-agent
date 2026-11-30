"""SSH remote execution environment with ControlMaster connection persistence."""

import contextlib
import contextvars
import hashlib
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

from hermes_constants import SCRATCH_DIR_MARKER_ENV, get_hermes_home, socket_safe_tmpdir
from tools.environments.base import BaseEnvironment, EnvironmentConnectionError
from tools.environments.base_output import _popen_bash
from tools.environments.file_sync import (
    FileSyncManager, iter_sync_files, quoted_mkdir_command, quoted_rm_command, unique_parent_dirs)
from tools.environments.remote_common import (
    bash_argv, client_env_with, load_hermes_env_vars, prepend_unset, resolve_passthrough_env, run_capture)
from tools.spill_safety import ensure_owned_private_dir

logger = logging.getLogger(__name__)

# Windows OpenSSH has no Unix-socket ControlMaster: ControlPath/ControlMaster options
# fail the connection outright ('getsockname failed: Not a socket'). Skip multiplexing there.
# Skip multiplexing there; each command pays a fresh connection but the backend works. See #73927.
_SSH_MULTIPLEX = os.name != "nt"


def _ensure_ssh_available() -> None:
    """Fail fast with a clear error when the SSH client is unavailable."""
    for tool in ("ssh", "scp"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool.upper()} is not installed or not in PATH. "
                               "Install OpenSSH client: apt install openssh-client")


def _sync_error(reason: str, subject: str, what: str = "the SSH connection") -> EnvironmentConnectionError:
    return EnvironmentConnectionError(
        reason, retry_hint=f"{subject} failed — verify {what} is healthy, then retry.")


# A control dir must leave room for ``/<16 hex>.sock`` plus the 17-byte suffix OpenSSH appends to
# its temporary ControlMaster listener, inside macOS's 103 usable ``sun_path`` bytes (Linux: 107).
_CONTROL_DIR_MAX_BYTES = 103 - len("/0123456789abcdef.sock") - 17
_CONTROL_DIR_ENV = "HERMES_SSH_CONTROL_DIR"
_SHORT_TMP_ROOT = "/tmp"  # no-tmp: ok — AF_UNIX sun_path budget; every dir under it is ownership-checked
_SSH_CONTROL_BIND_RE = re.compile(r"unix_listener:\s+cannot bind to path\s+(.+?):\s")

# Per-call (values, unset_names, [control_socket]) passed from SSHEnvironment.execute() across
# BaseEnvironment's deadline worker thread (run_bounded_sync copies contextvars).
_CALL_SSH_PLAN: contextvars.ContextVar[
    tuple[dict[str, str], tuple[str, ...], list[Path]] | None
] = contextvars.ContextVar("_hermes_ssh_call_plan", default=None)


def _is_scratch_dir(path: Path | str) -> bool:
    """True when *path* sits inside Hermes' auto-pruned cache/scratch directory."""
    roots: list[Path] = []
    marker = os.environ.get(SCRATCH_DIR_MARKER_ENV, "").strip()
    if marker:
        roots.append(Path(marker))
    with contextlib.suppress(RuntimeError, OSError):
        roots.append(get_hermes_home() / "cache" / "scratch")
    if not roots:
        return False
    p = Path(path)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = None
    norm_path = os.path.normpath(os.fspath(p))
    for root in roots:
        if resolved is not None:
            try:
                resolved_root = root.resolve()
                if resolved == resolved_root or resolved_root in resolved.parents:
                    return True
                continue
            except OSError:
                pass
        norm_root = os.path.normpath(os.fspath(root))
        if norm_path == norm_root or norm_path.startswith(norm_root + os.sep):
            return True
    return False


def _is_control_socket_bind_error(
    returncode: int | None,
    output: str | None,
    socket_path: Path | None = None,
) -> bool:
    """True when OpenSSH exited 255 with a unix_listener bind error matching *socket_path*."""
    if returncode != 255 or not output:
        return False
    target = os.fspath(socket_path) if socket_path is not None else None
    for line in output.splitlines():
        match = _SSH_CONTROL_BIND_RE.search(line)
        if not match:
            continue
        if target is None:
            return True
        bound_path = match.group(1).strip().strip('"')
        if bound_path == target or (
            bound_path.startswith(target + ".") and "/" not in bound_path[len(target) + 1:]
        ):
            return True
    return False


def _is_private_runtime_dir(path: str) -> bool:
    """``$XDG_RUNTIME_DIR`` as the spec promises it (a real dir we own, no group/other access), the same
    test the gateway's control socket applies: an inherited or mis-set value naming a shared dir must
    not host a ``hermes-ssh`` leaf another user could create first."""
    try:
        # Path drops trailing / and /. before lstat (which would otherwise follow a symlink),
        # while retaining .. components so lstat checks the actual traversed directory.
        st = Path(path).lstat()
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077  # windows-footgun: ok — POSIX only (_SSH_MULTIPLEX)


def _open_control_dir(*, exclude: Iterable[Path] = ()) -> tuple[Path, bool]:
    """Per-user ControlMaster socket dir that fits ``sun_path`` (#133436) and is proven ours (#80284).

    Candidates, best first: explicit ``$HERMES_SSH_CONTROL_DIR``, ``$XDG_RUNTIME_DIR`` (per-user
    0700), then a per-uid name under a non-scratch socket-safe temp root and under ``/tmp`` (Hermes'
    ``cache/scratch`` is auto-pruned after 24h idle and a deep profile scratch TMPDIR exceeds
    ``sun_path``). Those names are predictable and the roots may be shared, so a candidate that is
    not a real directory we own (pre-created by another user, or a planted symlink) is refused rather
    than adopted; when every one is squatted, a fresh ``mkdtemp`` dir keeps the backend up. The flag
    is True only for that fallback: it belongs to this instance alone and goes when the instance does."""
    if not _SSH_MULTIPLEX:  # no Unix-socket ControlMaster; %TEMP% is per-user
        return Path(ensure_owned_private_dir(Path(tempfile.gettempdir()) / "hermes-ssh")), False
    per_user = f"hermes-ssh-{os.getuid()}"  # windows-footgun: ok — POSIX only (_SSH_MULTIPLEX)
    excluded = {os.path.normpath(os.fspath(p)) for p in exclude}
    tmp_candidates = [r for r in (socket_safe_tmpdir(), _SHORT_TMP_ROOT) if os.path.isdir(r) and not _is_scratch_dir(r)]
    if not tmp_candidates and os.path.isdir(_SHORT_TMP_ROOT):
        tmp_candidates = [_SHORT_TMP_ROOT]
    roots = list(dict.fromkeys(tmp_candidates))
    candidates = [Path(root) / per_user for root in roots]
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg and os.path.isabs(xdg) and not _is_scratch_dir(xdg) and _is_private_runtime_dir(xdg):
        candidates.insert(0, Path(xdg) / "hermes-ssh")
    explicit = os.environ.get(_CONTROL_DIR_ENV, "").strip()
    if explicit and os.path.isabs(explicit) and not _is_scratch_dir(explicit):
        candidates.insert(0, Path(explicit))
    for candidate in candidates:
        if os.path.normpath(os.fspath(candidate)) in excluded:
            continue
        if len(os.fsencode(candidate)) > _CONTROL_DIR_MAX_BYTES:
            continue
        try:
            return Path(ensure_owned_private_dir(candidate)), False
        except OSError as exc:
            logger.warning("SSH: not using control-socket dir %s: %s", candidate, exc)
    return Path(tempfile.mkdtemp(prefix="hssh-", dir=min(roots, key=len))), True


class SSHEnvironment(BaseEnvironment):
    """Run commands on a remote machine over SSH.

    Spawn-per-call: every execute() spawns a fresh ``ssh ... bash -c`` process.
    Session snapshot preserves exported env vars across calls (unless
    ``persistent=False``); CWD persists via in-band
    stdout markers. Uses SSH ControlMaster for connection reuse.
    """

    # Passthrough values are re-forwarded on every command (see _run_bash), so like docker/local
    # they stay out of the remote snapshot under multiplex.
    _profile_scoped_passthrough = True
    _passwordless_sudo_probe_supported = True
    # cleanup() only closes the ControlMaster sockets: a nohup'd background job keeps running on
    # the host and the next execute() reconnects, so its poller still collects the real exit.
    cleanup_stops_processes = False

    def __init__(self, host: str, user: str, cwd: str = "~",
                 timeout: int = 60, port: int = 22, key_path: str = "",
                 probe_only: bool = False, sync_files: bool = True, persistent: bool = True):
        from tools.terminal_tool_config import coerce_ssh_remote_cwd

        # cwd may be a raw terminal.cwd naming a directory on the machine running Hermes; coercion is
        # idempotent, so callers that already coerced are unaffected.
        super().__init__(cwd=coerce_ssh_remote_cwd(cwd, "ssh"), timeout=timeout, persist_env=persistent)
        self.host, self.user, self.port, self.key_path = host, user, port, key_path
        self.control_dir, self._owns_control_dir = _open_control_dir()
        # Short, deterministic socket name: the path must stay under macOS's 104-byte sun_path
        # limit (raw user@host:port + SSH's 16-byte suffix under a deep $TMPDIR exceeds it), and
        # stability across reconnects keeps ControlMaster reuse working. A probe gets its own
        # per-instance socket so its cleanup() can never close the agent's shared master.
        socket_key = f"{user}@{host}:{port}"
        if probe_only:
            socket_key = f"{socket_key}:probe:{self._session_id}"
        _socket_id = hashlib.sha256(socket_key.encode()).hexdigest()[:16]
        self._socket_id = _socket_id
        self.control_socket = self.control_dir / f"{_socket_id}.sock"
        self._sync_manager = None  # cleanup() reads it; set before anything below can raise
        try:
            _ensure_ssh_available()
            self._establish_connection()
        except BaseException:
            if self._owns_control_dir:  # no instance survives to clean up this private fallback
                shutil.rmtree(self.control_dir, ignore_errors=True)
            raise
        if probe_only:
            return
        self._remote_home_detected = False
        self._remote_home = self._detect_remote_home()
        if sync_files:
            self._ensure_remote_dirs()
            self._sync_manager = FileSyncManager(
                get_files_fn=lambda: iter_sync_files(f"{self._remote_home}/.hermes"),
                upload_fn=self._scp_upload, delete_fn=self._ssh_delete,
                bulk_upload_fn=self._ssh_bulk_upload, bulk_download_fn=self._ssh_bulk_download)
            self._sync_manager.sync(force=True)
        self.init_session()

    def _control_socket_for(self, send_env: tuple[str, ...]) -> Path:
        """One ControlMaster per SendEnv name-set, beside the plain target socket: a mux master only
        relays the env names it was itself started with and silently drops the rest, so a passthrough
        command must ride a master that knows its names. scp/sync/probes keep the plain socket."""
        plain = Path(self.control_socket)
        if not send_env:
            return plain
        # <target-id[:8]><names-hash[:8]>.sock: same length as the plain socket (macOS's 104-byte
        # sun_path cap) and prefix-globbable so cleanup() finds every sibling without extra state.
        digest = hashlib.sha256(" ".join(send_env).encode()).hexdigest()[:8]
        return plain.with_name(f"{plain.stem[:8]}{digest}.sock")

    def _control_sockets(self) -> list[Path]:
        """The plain socket plus every SendEnv-set sibling (shared 8-char target prefix)."""
        plain = Path(self.control_socket)
        siblings = sorted(plain.parent.glob(f"{plain.stem[:8]}*.sock")) if plain.parent.is_dir() else []
        return [plain, *(s for s in siblings if s != plain)]

    def _target_flags(self, port_flag: str) -> list:
        """Port/key flags shared by ssh (``-p``) and scp (``-P``)."""
        flags = [port_flag, str(self.port)] if self.port != 22 else []
        return flags + (["-i", self.key_path] if self.key_path else [])

    def _set_control_dir(self, control_dir: Path, owns: bool) -> Path:
        old_dir = getattr(self, "control_dir", None)
        if getattr(self, "_owns_control_dir", False) and old_dir is not None and old_dir != control_dir:
            shutil.rmtree(old_dir, ignore_errors=True)
        self.control_dir = control_dir
        self._owns_control_dir = owns
        socket_id = getattr(self, "_socket_id", None) or Path(self.control_socket).stem
        self.control_socket = control_dir / f"{socket_id}.sock"
        return control_dir

    def _ensure_control_dir(self) -> Path:
        """Ensure the ControlMaster socket directory exists before spawning ssh/scp."""
        if not _SSH_MULTIPLEX:
            return self.control_dir
        try:
            return Path(ensure_owned_private_dir(self.control_dir))
        except OSError:
            return self._set_control_dir(*_open_control_dir())

    def _reopen_control_dir(self) -> Path:
        """Recreate or switch the ControlMaster directory after a listener bind failure."""
        if not _SSH_MULTIPLEX:
            return self.control_dir
        current = Path(self.control_dir)
        existed = current.exists()
        if not existed and not _is_scratch_dir(current):
            with contextlib.suppress(OSError):
                return Path(ensure_owned_private_dir(current))
        return self._set_control_dir(*_open_control_dir(exclude=(current,) if existed else ()))

    def _control_master_is_alive(self, socket_path: Path) -> bool:
        """Return True when the ControlMaster at *socket_path* responds to ``ssh -O check``."""
        if not _SSH_MULTIPLEX:
            return False
        try:
            st = socket_path.lstat()
        except OSError:
            return False
        if not stat.S_ISSOCK(st.st_mode):
            return False
        cmd = ["ssh", "-o", f"ControlPath={socket_path}", "-O", "check"]
        cmd.extend(self._target_flags("-p"))
        cmd.append(f"{self.user}@{self.host}")
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=5, stdin=subprocess.DEVNULL, check=False)
        except (OSError, subprocess.SubprocessError):
            return False
        return res.returncode == 0

    def _handle_control_bind_failure(
        self,
        socket_path: Path,
        returncode: int | None,
        output: str | None,
    ) -> None:
        """Rebuild control dir and raise EnvironmentConnectionError on dead-master bind failure.

        Never silently replays the remote command: a post-return probe cannot prove the remote
        command did not already execute before the control dir or master disappeared. If the
        ControlMaster at *socket_path* is still alive, the remote command itself exited 255 and
        we return its result untouched without eviction.
        """
        if not (_SSH_MULTIPLEX and _is_control_socket_bind_error(returncode, output, socket_path)):
            return
        if self._control_master_is_alive(socket_path):
            return
        logger.warning(
            "SSH control socket bind failed for %s; reopening control dir and evicting backend without replay",
            self.control_dir,
        )
        self._reopen_control_dir()
        detail = (output or "").strip()
        raise EnvironmentConnectionError(
            f"SSH control socket bind failed: {detail}",
            retry_hint="SSH control socket directory was rebuilt and the stale backend will be evicted — retry the command.",
        )

    def _build_ssh_command(
        self,
        extra_args: list | None = None,
        send_env: Iterable[str] = (),
        *,
        control_socket_box: list[Path] | None = None,
    ) -> list:
        send_env = tuple(sorted(send_env))
        cmd = ["ssh"]
        if _SSH_MULTIPLEX:
            self._ensure_control_dir()
            if control_socket_box is not None and control_socket_box[0].parent == self.control_dir:
                socket_path = control_socket_box[0]
            else:
                socket_path = self._control_socket_for(send_env)
                if control_socket_box is not None:
                    control_socket_box[0] = socket_path
            cmd.extend(["-o", f"ControlPath={socket_path}",
                        "-o", "ControlMaster=auto", "-o", "ControlPersist=300"])
        cmd.extend(["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10"])
        # Names only; values ride the ssh client's own environment (never the remote command text).
        cmd.extend(arg for name in send_env for arg in ("-o", f"SendEnv={name}"))
        cmd.extend(self._target_flags("-p"))
        cmd.extend(extra_args or [])
        cmd.append(f"{self.user}@{self.host}")
        return cmd

    def _run_ssh(self, remote_cmd: str, timeout: float) -> subprocess.CompletedProcess:
        """Run one remote shell command over the multiplexed connection, capturing output."""
        if _SSH_MULTIPLEX:
            self._ensure_control_dir()
        socket_box = [self._control_socket_for(())]
        result = run_capture(
            self._build_ssh_command(control_socket_box=socket_box) + [remote_cmd],
            timeout=timeout,
        )
        self._handle_control_bind_failure(socket_box[0], result.returncode, result.stderr)
        return result

    def _run_ssh_checked(self, remote_cmd: str, timeout: float, reason: str, subject: str) -> None:
        result = self._run_ssh(remote_cmd, timeout=timeout)
        if result.returncode != 0:
            raise _sync_error(f"{reason}: {result.stderr.strip()}", subject)

    def _establish_connection(self):
        try:
            result = self._run_ssh("echo 'SSH connection established'", timeout=15)
        except subprocess.TimeoutExpired:
            raise EnvironmentConnectionError(
                f"SSH connection to {self.user}@{self.host} timed out",
                retry_hint=(f"Check that {self.host} is up and reachable on port {self.port} "
                            "and that sshd is running, then retry."))
        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip()
            raise EnvironmentConnectionError(
                f"SSH connection failed: {error_msg}",
                retry_hint=(f"Check that {self.host} is up, sshd is running on port {self.port}, and "
                            f"{self.user} can log in with the configured key, then retry — "
                            "the connection is re-established automatically."))

    def _detect_remote_home(self) -> str:
        """Detect the remote user's home directory."""
        with contextlib.suppress(Exception):
            result = self._run_ssh("echo $HOME", timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                logger.debug("SSH: remote home = %s", result.stdout.strip())
                self._remote_home_detected = True
                return result.stdout.strip()
        return "/root" if self.user == "root" else f"/home/{self.user}"

    def _ensure_remote_dirs(self) -> None:
        """Create base ~/.hermes directory tree on remote in one SSH call."""
        base = f"{self._remote_home}/.hermes"
        self._run_ssh(quoted_mkdir_command([base, f"{base}/skills", f"{base}/credentials", f"{base}/cache"]),
                      timeout=10)

    def _scp_upload(self, host_path: str, remote_path: str) -> None:
        """Upload a single file via scp over ControlMaster."""
        self._run_ssh(f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}", timeout=10)
        if _SSH_MULTIPLEX:
            self._ensure_control_dir()
        scp_cmd = ["scp"] + (["-o", f"ControlPath={self.control_socket}"] if _SSH_MULTIPLEX else [])
        scp_cmd += self._target_flags("-P") + [host_path, f"{self.user}@{self.host}:{remote_path}"]
        result = run_capture(scp_cmd, timeout=30)
        if result.returncode != 0:
            raise _sync_error(f"scp failed: {result.stderr.strip()}", f"File sync to {self.user}@{self.host}")

    def _ssh_bulk_upload(self, files: list[tuple[str, str]]) -> None:
        """Upload many files in one tar-over-SSH stream: local ``tar c`` piped through one SSH
        connection to remote ``tar x``, after a single batched ``mkdir -p``."""
        if not files:
            return
        base = f"{self._remote_home}/.hermes"
        parents = unique_parent_dirs(files)
        if parents:
            self._run_ssh_checked(quoted_mkdir_command(parents), 30, "remote mkdir failed",
                                  f"Remote directory setup on {self.host}")

        # Symlink staging avoids fragile GNU tar --transform rules. On Windows
        # without Developer Mode symlink creation raises OSError winerror 1314;
        # only that case falls back to a plain copy, other OSErrors re-raise.
        with tempfile.TemporaryDirectory(prefix="hermes-ssh-bulk-") as staging:
            for host_path, remote_path in files:
                try:
                    rel_remote = os.path.relpath(remote_path, base)
                except ValueError as exc:
                    raise RuntimeError(f"remote path {remote_path!r} is not under sync base {base!r}") from exc
                if rel_remote == "." or rel_remote.startswith("../"):
                    raise RuntimeError(f"remote path {remote_path!r} escapes sync base {base!r}")
                staged = os.path.join(staging, rel_remote)
                os.makedirs(os.path.dirname(staged), exist_ok=True)
                try:
                    os.symlink(os.path.abspath(host_path), staged)
                except OSError as e:
                    if getattr(e, "winerror", None) != 1314:
                        raise
                    shutil.copy2(host_path, staged)

            # --no-overwrite-dir keeps tar from stamping the staging dir's mode onto
            # existing dirs (e.g. /home/<user>); a umask-002 0775 home breaks sshd StrictModes.
            ssh_cmd = self._build_ssh_command() + [f"tar xf - --no-overwrite-dir -C {shlex.quote(base)}"]
            tar_proc = subprocess.Popen(["tar", "-chf", "-", "-C", staging, "."], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                ssh_proc = subprocess.Popen(ssh_cmd, stdin=tar_proc.stdout,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except Exception:
                tar_proc.kill()
                tar_proc.wait()
                raise
            tar_proc.stdout.close()  # let tar_proc receive SIGPIPE if ssh_proc exits early
            try:
                _, ssh_stderr = ssh_proc.communicate(timeout=120)
                # communicate() (not wait()) drains stderr so tar can't deadlock on >PIPE_BUF errors.
                if tar_proc.poll() is None:
                    _, tar_stderr_raw = tar_proc.communicate(timeout=10)
                else:
                    tar_stderr_raw = tar_proc.stderr.read() if tar_proc.stderr else b""
            except subprocess.TimeoutExpired:
                for proc in (tar_proc, ssh_proc):
                    proc.kill()
                for proc in (tar_proc, ssh_proc):
                    proc.wait()  # kill both first, then reap: never wait on one while the other blocks
                raise EnvironmentConnectionError(
                    "SSH bulk upload timed out",
                    retry_hint=f"Bulk file sync to {self.host} timed out — check the connection and retry.")
            if tar_proc.returncode != 0:
                raise RuntimeError(f"tar create failed (rc={tar_proc.returncode}): "
                                   f"{tar_stderr_raw.decode(errors='replace').strip()}")
            if ssh_proc.returncode != 0:
                raise _sync_error(f"tar extract over SSH failed (rc={ssh_proc.returncode}): "
                                  f"{ssh_stderr.decode(errors='replace').strip()}",
                                  f"File sync over SSH to {self.host}", what="the connection")
        logger.debug("SSH: bulk-uploaded %d file(s) via tar pipe", len(files))

    def _ssh_bulk_download(self, dest: Path) -> None:
        """Download remote .hermes/ as a tar archive."""
        # Tar from / with the full path so archive entries keep absolute paths
        # (home/user/.hermes/skills/f.py), matching _pushed_hashes keys.
        rel_base = f"{self._remote_home}/.hermes".lstrip("/")
        # Live sockets inside .hermes (gateway.sock and friends) cannot be archived: tar prints
        # "socket ignored" and some builds exit 2, which failed every sync-back and left a
        # multi-GB temp tar behind on each retry. Exclude them up front.
        ssh_cmd = self._build_ssh_command() + [
            f"tar cf - --exclude='*.sock' -C / {shlex.quote(rel_base)}"]
        with open(dest, "wb") as f:
            result = subprocess.run(ssh_cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.PIPE, timeout=120, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode(errors="replace").strip()
            # A socket not named *.sock is the only rc=2 we knowingly accept, and only when
            # nothing else was reported — anchored to the diagnostic suffix so a filename merely
            # containing "socket ignored" cannot sneak through. Every other status still fails.
            diagnostic_lines = [line for line in stderr.splitlines() if line.strip()]
            tolerated = result.returncode == 2 and bool(diagnostic_lines) and all(
                line.endswith(": socket ignored") for line in diagnostic_lines)
            if not tolerated:
                raise _sync_error(f"SSH bulk download failed: {stderr}",
                                  f"File sync from {self.host}")

    def _ssh_delete(self, remote_paths: list[str]) -> None:
        self._run_ssh_checked(quoted_rm_command(remote_paths), 10, "remote rm failed",
                              f"Remote file cleanup on {self.host}")

    def _before_execute(self) -> None:
        if self._sync_manager is not None:
            self._sync_manager.sync()  # rate-limited internally

    def execute(self, command: str, cwd: str = "", **kwargs) -> dict:
        values, unset_names = resolve_passthrough_env(hermes_env_loader=load_hermes_env_vars)
        if _SSH_MULTIPLEX:
            self._ensure_control_dir()
        socket_box = [self._control_socket_for(tuple(sorted(values)))]
        token = _CALL_SSH_PLAN.set((values, unset_names, socket_box))
        try:
            result = super().execute(command, cwd=cwd, **kwargs)
        finally:
            _CALL_SSH_PLAN.reset(token)
        self._handle_control_bind_failure(
            socket_box[0], result.get("returncode"), result.get("output"),
        )
        return result

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        """Forward the passthrough allowlist (skill ``required_environment_variables`` +
        ``terminal.env_passthrough``) the way docker does: ``SendEnv`` carries the names, the ssh
        client's env carries the values, so secrets never enter the remote ``bash -c`` argv. The
        remote sshd must ``AcceptEnv`` them (#14091). Profile-scoped names missing from the active
        scope are unset remotely so a shared host cannot serve another profile's value."""
        plan = _CALL_SSH_PLAN.get()
        if plan is not None:
            values, unset_names, socket_box = plan
        else:
            values, unset_names = resolve_passthrough_env(hermes_env_loader=load_hermes_env_vars)
            socket_box = None
        cmd = self._build_ssh_command(send_env=values, control_socket_box=socket_box) + bash_argv(
            shlex.quote(prepend_unset(cmd_string, unset_names)), login,
        )
        client_env = client_env_with(values)
        return _popen_bash(cmd, stdin_data, env=client_env) if client_env is not None else _popen_bash(cmd, stdin_data)

    def __del__(self):
        # The fallback dir goes only after the LAST cleanup() (a poller still reconnects through a
        # cleaned-up env), and after it, not before: a weakref finalizer runs ahead of __del__ in
        # cyclic GC and at exit, and sync_back() would then connect through a deleted ControlPath.
        super().__del__()
        if getattr(self, "_owns_control_dir", False):
            shutil.rmtree(self.control_dir, ignore_errors=True)

    def cleanup(self):
        self.stop_all_processes()
        if self._sync_manager:
            logger.info("SSH: syncing files from sandbox...")
            self._sync_manager.sync_back()
        for socket in self._control_sockets():
            if not socket.exists():
                continue
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                cmd = ["ssh", "-o", f"ControlPath={socket}", "-O", "exit", f"{self.user}@{self.host}"]
                subprocess.run(cmd, capture_output=True, timeout=5, stdin=subprocess.DEVNULL, check=False)
            with contextlib.suppress(OSError):
                socket.unlink()
