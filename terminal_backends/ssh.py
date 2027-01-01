"""SSH remote execution environment with ControlMaster connection persistence."""

import contextlib
import functools
import hashlib
import logging
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Iterable

from hermes_constants import socket_safe_tmpdir
from terminal_backends.environment import BaseEnvironment, EnvironmentConnectionError
from terminal_backends.environment_output import _popen_bash
from terminal_backends.file_sync import (
    FileSyncManager, iter_sync_files, quoted_mkdir_command, quoted_rm_command, unique_parent_dirs)
from terminal_backends.remote_common import (
    client_env_with, copy_after_begin_marker, exec_group_kill_script, launch_remote_kill, load_hermes_env_vars,
    posix_exec_command, prepend_unset, record_exec_group, resolve_passthrough_env, run_capture, ssh_connect_timeout,
    unframe_exec_output, wait_remote_kills)
from utils.path_safety import has_traversal_component
from utils.spill_safety import ensure_owned_private_dir

logger = logging.getLogger(__name__)

_SLOW_JUMP_HINT = " Behind a slow jump host, set ConnectTimeout for this host in your ~/.ssh/config."

# Windows OpenSSH has no Unix-socket ControlMaster: ControlPath/ControlMaster options
# fail the connection outright ('getsockname failed: Not a socket'). Skip multiplexing there.
# Skip multiplexing there; each command pays a fresh connection but the backend works. See #73927.
_SSH_MULTIPLEX = os.name != "nt"


def _drop_login_shell_preamble(proc: subprocess.Popen) -> None:
    """Point ``proc.stdout`` at a pipe fed from ssh's stdout minus everything before the script's
    begin line: the remote login shell's startup output and ssh's own notices (merged stderr).
    A real pipe fd, so the select()-based drains and the process registry read it unchanged."""
    source = proc.stdout
    try:
        source_fd = source.fileno()  # ty: ignore[missing-union-attribute]
    except (AttributeError, OSError, ValueError):
        return  # an in-memory stream (no OS pipe) has no login shell in front of it
    read_fd, write_fd = os.pipe()
    proc.stdout = open(read_fd, encoding="utf-8", errors="replace")  # windows-footgun: ok — a pipe like _popen_bash's own, not a file

    def _write(data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(write_fd, view):]

    def _pump() -> None:
        try:
            copy_after_begin_marker(lambda: os.read(source_fd, 65536), _write)
        except (OSError, ValueError):
            pass  # the reader closed its end, or ssh's pipe was closed under us
        finally:
            os.close(write_fd)
            with contextlib.suppress(OSError):
                source.close()  # ty: ignore[missing-union-attribute]

    threading.Thread(target=_pump, name="ssh-stdout-preamble", daemon=True).start()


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
_SHORT_TMP_ROOT = "/tmp"  # no-tmp: ok — AF_UNIX sun_path budget; every dir under it is ownership-checked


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


def _open_control_dir() -> tuple[Path, bool]:
    """Per-user ControlMaster socket dir that fits ``sun_path`` (#133436) and is proven ours (#80284).

    Candidates, best first: ``$XDG_RUNTIME_DIR`` (per-user 0700), then a per-uid name under the
    socket-safe temp root and under ``/tmp`` (a deep profile scratch TMPDIR does not fit). Those
    names are predictable and the roots may be shared, so a candidate that is not a real directory
    we own (pre-created by another user, or a planted symlink) is refused rather than adopted;
    when every one is squatted, a fresh ``mkdtemp`` dir keeps the backend up. The flag is True
    only for that fallback: it belongs to this instance alone and goes when the instance does."""
    if not _SSH_MULTIPLEX:  # no Unix-socket ControlMaster; %TEMP% is per-user
        return Path(ensure_owned_private_dir(Path(tempfile.gettempdir()) / "hermes-ssh")), False
    per_user = f"hermes-ssh-{os.getuid()}"  # windows-footgun: ok — POSIX only (_SSH_MULTIPLEX)
    roots = list(dict.fromkeys(r for r in (socket_safe_tmpdir(), _SHORT_TMP_ROOT) if os.path.isdir(r)))
    candidates = [Path(root) / per_user for root in roots]
    xdg = os.environ.get("XDG_RUNTIME_DIR", "")
    if os.path.isabs(xdg) and _is_private_runtime_dir(xdg):
        candidates.insert(0, Path(xdg) / "hermes-ssh")
    for candidate in candidates:
        if len(os.fsencode(candidate)) > _CONTROL_DIR_MAX_BYTES:
            continue
        try:
            return Path(ensure_owned_private_dir(candidate)), False
        except OSError as exc:
            logger.warning("SSH: not using control-socket dir %s: %s", candidate, exc)
    return Path(tempfile.mkdtemp(prefix="hssh-", dir=min(roots, key=len))), True


_CONTROL_SOCKET_LOCK = threading.Lock()
_CONTROL_SOCKET_REFS: dict[str, int] = {}


def _acquire_control_socket_ref(socket_path: Path) -> None:
    key = str(socket_path)
    with _CONTROL_SOCKET_LOCK:
        _CONTROL_SOCKET_REFS[key] = _CONTROL_SOCKET_REFS.get(key, 0) + 1


def _release_control_socket_ref(socket_path: Path) -> bool:
    """Decrement refcount for *socket_path*; return True when the last holder released it."""
    key = str(socket_path)
    with _CONTROL_SOCKET_LOCK:
        remaining = _CONTROL_SOCKET_REFS.get(key, 0) - 1
        if remaining > 0:
            _CONTROL_SOCKET_REFS[key] = remaining
            return False
        _CONTROL_SOCKET_REFS.pop(key, None)
        return True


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
    # ``remote_drive_mount``'s answer, once the target has given one.
    _drive_mount: str | None = None
    _drive_mount_probed = False

    def __init__(self, host: str, user: str, cwd: str = "~",
                 timeout: int = 60, port: int = 22, key_path: str = "",
                 probe_only: bool = False, sync_files: bool = True, persistent: bool = True,
                 passthrough_env: bool = True):
        from terminal_backends.config import coerce_ssh_remote_cwd

        # cwd may be a raw terminal.cwd naming a directory on the machine running Hermes; coercion is
        # idempotent, so callers that already coerced are unaffected.
        super().__init__(cwd=coerce_ssh_remote_cwd(cwd, "ssh"), timeout=timeout, persist_env=persistent)
        self._passthrough_env = passthrough_env
        if not passthrough_env:
            self._profile_scoped_passthrough = False
        self.host, self.user, self.port, self.key_path = host, user, port, key_path
        self.control_dir, self._owns_control_dir = _open_control_dir()
        # Short, deterministic socket name: the path must stay under macOS's 104-byte sun_path
        # limit (raw user@host:port + SSH's 16-byte suffix under a deep $TMPDIR exceeds it), and
        # stability across reconnects keeps ControlMaster reuse working. A probe gets its own
        # per-instance socket so its cleanup() can never close the agent's shared master.
        socket_key = f"{user}@{host}:{port}:{key_path or ''}"
        if probe_only:
            socket_key = f"{socket_key}:probe:{self._session_id}"
        _socket_id = hashlib.sha256(socket_key.encode()).hexdigest()[:16]
        self.control_socket = self.control_dir / f"{_socket_id}.sock"
        _acquire_control_socket_ref(self.control_socket)
        self._socket_ref_held = True
        self._sync_manager = None  # cleanup() reads it; set before anything below can raise
        self._pending_remote_kills: list[subprocess.Popen] = []  # cleanup() lets these land first
        try:
            _ensure_ssh_available()
            self._establish_connection()
        except BaseException:
            if self._socket_ref_held:
                self._socket_ref_held = False
                _release_control_socket_ref(self.control_socket)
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

    @property
    def _target(self) -> str:
        """``user@host`` when a login user is set, else ``host`` (lets ``~/.ssh/config`` supply ``User``)."""
        return f"{self.user}@{self.host}" if self.user else self.host

    def _target_flags(self, port_flag: str) -> list:
        """Port/key flags shared by ssh (``-p``) and scp (``-P``)."""
        flags = [port_flag, str(self.port)] if self.port != 22 else []
        return flags + (["-o", "IdentitiesOnly=yes", "-i", self.key_path] if self.key_path else [])

    @functools.cached_property
    def _connect_budget(self) -> tuple[list[str], int]:
        """ConnectTimeout options and the seconds they allow: 10, or what the user's ssh config sets."""
        return ssh_connect_timeout([*self._target_flags("-p"), "--", self._target], default=10)

    def _build_ssh_command(self, extra_args: list | None = None, send_env: Iterable[str] = ()) -> list:
        send_env = tuple(sorted(send_env))
        cmd = ["ssh"]
        if _SSH_MULTIPLEX:
            cmd.extend(["-o", f"ControlPath={self._control_socket_for(send_env)}",
                        "-o", "ControlMaster=auto", "-o", "ControlPersist=300"])
        cmd.extend(["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", *self._connect_budget[0]])
        # A peer that stops answering (NAT/firewall idle expiry, a suspended host) is dropped after
        # ~45 s instead of every command riding the dead master until its own timeout; the probes
        # also keep NAT mappings from idling out. Same values as the Desktop SSH tunnel.
        cmd.extend(["-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"])
        # Names only; values ride the ssh client's own environment (never the remote command text).
        cmd.extend(arg for name in send_env for arg in ("-o", f"SendEnv={name}"))
        cmd.extend(self._target_flags("-p"))
        cmd.extend(extra_args or [])
        cmd.extend(["--", self._target])
        return cmd

    def _run_ssh(self, remote_cmd: str, timeout: float) -> subprocess.CompletedProcess:
        """Run one remote shell command over the multiplexed connection, capturing only its own
        stdout (``posix_exec_command``: whatever the login shell prints while starting is cut).
        *timeout* allows for a 10 s connect; a longer ConnectTimeout gets the difference on top."""
        timeout += max(0, self._connect_budget[1] - 10)
        result = run_capture(self._build_ssh_command() + [posix_exec_command(remote_cmd)], timeout=timeout)
        result.stdout = unframe_exec_output(result.stdout or "")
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
                f"SSH connection to {self._target} timed out",
                retry_hint=(f"Check that {self.host} is up and reachable on port {self.port} "
                            "and that sshd is running, then retry." + _SLOW_JUMP_HINT))
        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip()
            raise EnvironmentConnectionError(
                f"SSH connection failed: {error_msg}",
                retry_hint=(f"Check that {self.host} is up, sshd is running on port {self.port}, and "
                            f"{self.user or 'your SSH user'} can log in with the configured key, then retry — "
                            "the connection is re-established automatically."
                            + (_SLOW_JUMP_HINT if "timed out" in error_msg else "")))

    def _detect_remote_home(self) -> str:
        """Detect the remote user's home directory."""
        with contextlib.suppress(Exception):
            result = self._run_ssh("echo $HOME", timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                logger.debug("SSH: remote home = %s", result.stdout.strip())
                self._remote_home_detected = True
                return result.stdout.strip()
        if self.user == "root":
            return "/root"
        return f"/home/{self.user}" if self.user else "~"

    def remote_drive_mount(self) -> str | None:
        """Where a Windows target's bash mounts drives: ``""`` for Git Bash/MSYS2 (``/c``), ``"/cygdrive"`` for
        Cygwin, None when the target has no ``cygpath``. Probed on first use; a failed connection is not cached."""
        if self._drive_mount_probed:
            return self._drive_mount
        try:
            result = self._run_ssh("cygpath -u C:/", timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode == 255:  # ssh's own failure, not the remote command's
            return None
        # The answer is the last line: the target's startup files may print above it.
        root = (result.stdout.strip().splitlines() or [""])[-1].rstrip("/")
        if result.returncode == 0 and root.startswith("/") and root.endswith("/c"):
            self._drive_mount = root.removesuffix("/c")
        self._drive_mount_probed = True
        return self._drive_mount

    def _ensure_remote_dirs(self) -> None:
        """Create base ~/.hermes directory tree on remote in one SSH call."""
        base = f"{self._remote_home}/.hermes"
        self._run_ssh(quoted_mkdir_command([base, f"{base}/skills", f"{base}/credentials", f"{base}/cache"]),
                      timeout=10)

    def _scp_upload(self, host_path: str, remote_path: str) -> None:
        """Upload a single file via scp over ControlMaster."""
        self._run_ssh(f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}", timeout=10)
        scp_cmd = ["scp"] + (["-o", f"ControlPath={self.control_socket}"] if _SSH_MULTIPLEX else [])
        scp_cmd += self._target_flags("-P") + ["--", host_path, f"{self._target}:{remote_path}"]
        result = run_capture(scp_cmd, timeout=30)
        if result.returncode != 0:
            raise _sync_error(f"scp failed: {result.stderr.strip()}", f"File sync to {self._target}")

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
                # By component: relpath uses host separators, so an escape is ``..\`` on Windows.
                if rel_remote == "." or has_traversal_component(rel_remote):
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
            ssh_cmd = self._build_ssh_command() + [
                posix_exec_command(f"tar xf - --no-overwrite-dir -C {shlex.quote(base)}", frame="none")]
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
        # frame="begin": the archive starts after the begin line, so login-shell output never lands in it.
        ssh_cmd = self._build_ssh_command() + [posix_exec_command(
            f"tar cf - --exclude='*.sock' -C / {shlex.quote(rel_base)}", frame="begin")]
        with open(dest, "wb") as f, tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(ssh_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
            stdout = proc.stdout
            assert stdout is not None  # spawned with stdout=PIPE
            timed_out = threading.Event()
            watchdog = threading.Timer(120, lambda: (timed_out.set(), proc.kill()))
            watchdog.start()
            try:
                copy_after_begin_marker(lambda: stdout.read(65536), f.write)
                returncode = proc.wait(timeout=10)  # stdout hit EOF: ssh is exiting (the watchdog bounds the copy)
            except BaseException:  # a failed write (disk full) or timeout: never leave ssh running behind us
                proc.kill()
                proc.wait(timeout=10)
                raise
            finally:
                watchdog.cancel()
                stdout.close()
            if timed_out.is_set():
                raise subprocess.TimeoutExpired(ssh_cmd, 120)
            err.seek(0)
            stderr_raw = err.read()
        if returncode != 0:
            stderr = stderr_raw.decode(errors="replace").strip()
            # A socket not named *.sock is the only rc=2 we knowingly accept, and only when
            # nothing else was reported — anchored to the diagnostic suffix so a filename merely
            # containing "socket ignored" cannot sneak through. Every other status still fails.
            diagnostic_lines = [line for line in stderr.splitlines() if line.strip()]
            tolerated = returncode == 2 and bool(diagnostic_lines) and all(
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

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        """Forward the passthrough allowlist (skill ``required_environment_variables`` +
        ``terminal.env_passthrough``) the way docker does: ``SendEnv`` carries the names, the ssh
        client's env carries the values, so secrets never enter the remote ``bash -c`` argv. The
        remote sshd must ``AcceptEnv`` them (#14091). Profile-scoped names missing from the active
        scope are unset remotely so a shared host cannot serve another profile's value."""
        values, unset_names = (
            resolve_passthrough_env(hermes_env_loader=load_hermes_env_vars)
            if getattr(self, "_passthrough_env", True) else ({}, set())
        )
        pidfile = f"{self.get_temp_dir().rstrip('/')}/.hermes-exec-{uuid.uuid4().hex}.pid"
        script = record_exec_group(prepend_unset(cmd_string, unset_names), pidfile)
        # One line for any login shell; on a POSIX host the output also starts after the begin line
        # (the Windows drain polls the ssh pipe handle itself, so there it stays as ssh wrote it).
        preamble = os.name != "nt"
        runner = "bash -l -c" if login else "bash -c"
        cmd = self._build_ssh_command(send_env=values) + [
            posix_exec_command(script, runner=runner, frame="begin" if preamble else "none")]
        client_env = client_env_with(values)
        proc = _popen_bash(cmd, stdin_data, env=client_env) if client_env is not None else _popen_bash(cmd, stdin_data)
        if preamble:
            _drop_login_shell_preamble(proc)
        proc._hermes_exec_pidfile = pidfile  # ty: ignore[missing-attribute]  # kill metadata, not a pipe
        return proc

    def _kill_process(self, proc):
        """Kill ``proc``'s remote command over a separate ssh (the ControlMaster when one is up),
        then the local client. Killing only the client closes the channel: sshd does not signal a
        session without a pty, so the command kept running on the host. Never waits for the round
        trip (``launch_remote_kill``); the base ``_force_kill_process`` (hard exit) lands here too."""
        pidfile = getattr(proc, "_hermes_exec_pidfile", None)
        if pidfile:
            argv = self._build_ssh_command() + [posix_exec_command(exec_group_kill_script(pidfile), runner="bash -c",
                                                                   frame="none")]
            killer = launch_remote_kill(argv, label="ssh-remote-kill")
            if killer is not None:
                self._pending_remote_kills = [*(p for p in self._pending_remote_kills if p.poll() is None), killer]
        super()._kill_process(proc)

    def _finalizer_cleanup(self) -> None:
        # The fallback dir goes only after the LAST cleanup() (a poller still reconnects through a
        # cleaned-up env), and after it, not before: a weakref finalizer runs ahead of __del__ in
        # cyclic GC and at exit, and sync_back() would then connect through a deleted ControlPath.
        # This runs on the finalizer worker when __del__ hands the cleanup off.
        super()._finalizer_cleanup()
        if getattr(self, "_owns_control_dir", False):
            shutil.rmtree(self.control_dir, ignore_errors=True)

    def cleanup(self):
        self.stop_all_processes()
        if self._sync_manager:
            logger.info("SSH: syncing files from sandbox...")
            self._sync_manager.sync_back()
        # Kills still in flight may ride the ControlMaster ``-O exit`` closes below: let them land
        # first (bounded once for all of them; they were launched concurrently).
        wait_remote_kills(self._pending_remote_kills)
        self._pending_remote_kills = []
        close_shared = True
        if getattr(self, "_socket_ref_held", False):
            self._socket_ref_held = False
            close_shared = _release_control_socket_ref(self.control_socket)
        if not close_shared:
            return
        for socket in self._control_sockets():
            if not socket.exists():
                continue
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                cmd = ["ssh", "-o", f"ControlPath={socket}", "-O", "exit", "--", self._target]
                subprocess.run(cmd, capture_output=True, timeout=5, stdin=subprocess.DEVNULL, check=False)
            with contextlib.suppress(OSError):
                socket.unlink()
