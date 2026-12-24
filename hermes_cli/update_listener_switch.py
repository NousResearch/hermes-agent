"""Compatible isolated Linux Webapp listener switch and pre-move check (HACORE-893 D7a)."""

from __future__ import annotations

import ast
import os
import stat
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

LISTENER_ACCEPT_RELPATH = "gateway/listener/accept.py"
LISTENER_PROTOCOL_VERSION = 2
_REGULAR_GIT_MODES = frozenset({"100644", "100755"})
_HEX_DIGITS = frozenset("0123456789abcdef")

ListenerSwitchStatus = Literal["replaced", "deferred", "unsupported", "failed"]


@dataclass(frozen=True, slots=True)
class ListenerSwitchResult:
    status: ListenerSwitchStatus
    profile: str
    gateway_pid: int | None
    old_listener_pid: int | None = None
    new_listener_pid: int | None = None
    instance_id: str | None = None
    reason: str = ""
    needs_full_restart: bool = False
    indeterminate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "profile": self.profile,
            "gateway_pid": self.gateway_pid,
            "old_listener_pid": self.old_listener_pid,
            "new_listener_pid": self.new_listener_pid,
            "instance_id": self.instance_id,
            "reason": self.reason,
            "needs_full_restart": self.needs_full_restart,
            "indeterminate": self.indeterminate,
        }


def _positive_int(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def _profile_name(home: Path | str | None, fallback: str | None = None) -> str:
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip()
    if home is not None:
        with suppress(Exception):
            from gateway.status import _profile_label_for_home

            label = _profile_label_for_home(home)
            if label:
                return label
    return "default"


def _blocked(
    status: ListenerSwitchStatus,
    profile: str,
    gateway_pid: int | None,
    reason: str,
    *,
    old_listener_pid: int | None = None,
    instance_id: str | None = None,
    needs_full_restart: bool = False,
    indeterminate: bool = False,
) -> ListenerSwitchResult:
    return ListenerSwitchResult(
        status=status,
        profile=profile,
        gateway_pid=gateway_pid,
        old_listener_pid=old_listener_pid,
        instance_id=instance_id,
        reason=reason,
        needs_full_restart=needs_full_restart,
        indeterminate=indeterminate,
    )


def make_deferred_listener_result(
    entry: dict[str, Any], *, reason: str, indeterminate: bool = False,
) -> ListenerSwitchResult:
    """Build a non-mutating deferred status for an isolated owner without contacting its socket."""
    return _blocked(
        "deferred",
        _profile_name(entry.get("home"), entry.get("profile")),
        _positive_int(entry.get("pid")),
        reason,
        old_listener_pid=_positive_int(entry.get("_listener_pid")),
        instance_id=entry.get("_listener_instance_id") if isinstance(entry.get("_listener_instance_id"), str) else None,
        needs_full_restart=False,
        indeterminate=indeterminate,
    )


def capture_runtime_fingerprint(root: Path) -> dict[str, Any]:
    """Capture the committed interpreter and PM venv identity for ``root``."""
    from pm.environments import own_state_committed_venv, venv_python, venv_python_version

    venv = own_state_committed_venv(Path(root))
    if venv is not None:
        python = venv_python(venv)
        if not python.exists():
            raise RuntimeError(f"selected PM interpreter missing: {python}")
        version = venv_python_version(venv)
        if version is None:
            raise RuntimeError(f"cannot determine Python version for {venv}")
        return {
            "python_real": os.path.realpath(python),
            "python_version": [version[0], version[1]],
            "venv": str(venv.resolve()),
        }
    return {
        "python_real": os.path.realpath(sys.executable),
        "python_version": [sys.version_info.major, sys.version_info.minor],
        "venv": None,
    }


def _valid_fingerprint(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    python_real = value.get("python_real")
    version = value.get("python_version")
    venv = value.get("venv")
    return (
        isinstance(python_real, str)
        and bool(python_real)
        and isinstance(version, list)
        and len(version) == 2
        and all(type(part) is int for part in version)
        and "venv" in value
        and (venv is None or isinstance(venv, str))
    )


def _venv_for_executable(executable: str) -> str | None:
    if not executable:
        return None
    try:
        # Avoid resolving the python symlink itself so venv/bin/python stays inside its venv.
        candidate = Path(executable).parent.parent
        if (candidate / "pyvenv.cfg").is_file():
            return str(candidate.resolve())
    except OSError:
        return None
    return None


def _venv_from_pythonpath(raw_path: str) -> str | None:
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        try:
            path = Path(entry)
            if path.name == "site-packages" and len(path.parents) >= 3:
                candidate = path.parents[2]
                if (candidate / "pyvenv.cfg").is_file():
                    return str(candidate.resolve())
        except OSError:
            continue
    return None


def _process_executable(pid: int) -> str | None:
    if sys.platform != "linux":
        return None
    try:
        return os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None


def _install_state_for_venv(venv: str | Path | None) -> Path | None:
    if not venv:
        return None
    path = Path(venv)
    if path.name != "venv" or path.parent.parent.name != "environments":
        return None
    state = path.parent.parent.parent
    if state == path.parent.parent:
        return None
    try:
        return state.resolve()
    except OSError:
        return None


def _is_regular_file_no_symlink(base: Path, parts: tuple[str, ...]) -> bool:
    current = base
    try:
        for part in parts[:-1]:
            current = current / part
            st = os.lstat(current)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                return False
        st = os.lstat(current / parts[-1])
        return not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode)
    except OSError:
        return False


def _has_env_lease_outside_prefix(raw: str, expected_state: Path) -> bool:
    parts = raw.split("/")
    expected_str = str(expected_state)
    expected_parts = expected_str.split("/")
    common = 0
    limit = min(len(parts), len(expected_parts))
    while common < limit and parts[common] == expected_parts[common]:
        common += 1
    start = max(1, common)
    if raw.startswith(expected_str + "/"):
        for idx in range(start, len(parts) - 1):
            if parts[idx] == "leases" and parts[idx + 1] == "environments":
                return True
            if idx + 2 < len(parts) and parts[idx] == "environments" and parts[idx + 2] == ".leases":
                return True
        return False
    for idx in range(start, len(parts) - 1):
        if parts[idx] == "leases" and parts[idx + 1] == "environments":
            if len(parts) - (idx + 2) == 2 or (idx >= 2 and parts[idx - 2] == "installs"):
                return True
    return len(parts) >= 5 and len(parts) - 4 >= start and parts[-4] == "environments" and parts[-2] == ".leases"


def _classify_lease_fd(
    target: str,
    expected_state: Path,
) -> tuple[Literal["ignore", "invalid", "match"], str | None]:
    if not target.startswith("/"):
        return "ignore", None
    deleted = target.endswith(" (deleted)")
    raw = target[: -len(" (deleted)")] if deleted else target
    leases_root = f"{expected_state}/leases/environments"
    if raw == leases_root:
        return "invalid", None
    leases_prefix = f"{leases_root}/"
    if raw.startswith(leases_prefix):
        rel = raw[len(leases_prefix) :].split("/")
        if deleted or len(rel) != 2 or any(seg in ("", ".", "..") or "\x00" in seg for seg in rel):
            return "invalid", None
        gen, lease_id = rel
        # runtime_state.lease_directory always names active lease files with uuid.uuid4().hex.
        if len(lease_id) != 32 or any(ch not in _HEX_DIGITS for ch in lease_id):
            return "invalid", None
        if not _is_regular_file_no_symlink(expected_state, ("leases", "environments", gen, lease_id)):
            return "invalid", None
        if not _is_regular_file_no_symlink(expected_state, ("environments", gen, "venv", "pyvenv.cfg")):
            return "invalid", None
        try:
            return "match", str((expected_state / "environments" / gen / "venv").resolve())
        except OSError:
            return "invalid", None
    if _has_env_lease_outside_prefix(raw, expected_state):
        return "invalid", None
    return "ignore", None


def _venv_from_lease_fds(
    pid: int,
    install_state: Path | str,
) -> tuple[Literal["none", "ambiguous", "ok"], str | None]:
    try:
        expected = Path(install_state).resolve()
    except OSError:
        return "ambiguous", None
    if expected == expected.parent:
        return "ambiguous", None
    matched: set[str] = set()
    try:
        with os.scandir(f"/proc/{pid}/fd") as entries:
            for entry in entries:
                if not entry.name.isdigit():
                    continue
                try:
                    target = os.readlink(entry.path)
                except FileNotFoundError:
                    continue
                except OSError:
                    return "ambiguous", None
                kind, venv = _classify_lease_fd(target, expected)
                if kind == "invalid":
                    return "ambiguous", None
                if kind == "match" and venv is not None:
                    matched.add(venv)
    except OSError:
        return "ambiguous", None
    if not matched:
        return "none", None
    if len(matched) != 1:
        return "ambiguous", None
    return "ok", next(iter(matched))


def _is_isolated_python(args: list[str]) -> bool:
    skip_next = False
    for arg in args[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            skip_next = True
            continue
        if arg in ("-c", "-m", "--", "-") or not arg.startswith("-"):
            return False
        if not arg.startswith("--") and "I" in arg[1:]:
            return True
    return False


def _process_venv(pid: int, argv: Any = None, *, install_state: Path | str | None = None) -> str | None:
    cmdline_args: list[str] = []
    cmdline_venv: str | None = None
    if sys.platform == "linux":
        with suppress(OSError):
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            raw_parts = raw.rstrip(b"\0").split(b"\0") if raw else []
            cmdline_args = [part.decode("utf-8", "surrogateescape") for part in raw_parts]
            if cmdline_args and cmdline_args[0]:
                cmdline_venv = _venv_for_executable(cmdline_args[0])
    if cmdline_venv is None and isinstance(argv, (list, tuple)) and argv:
        if not cmdline_args:
            cmdline_args = [str(part) for part in argv]
        cmdline_venv = _venv_for_executable(str(argv[0]))
    if sys.platform == "linux" and install_state is not None:
        # Require a kernel-pinned PM lease FD for PM-managed generations: Linux keeps execve's
        # initial envp after the launcher strips VIRTUAL_ENV/PYTHONPATH and an unleased venv
        # invocation cannot prove the running generation or pin it against GC.
        lease_state, lease_venv = _venv_from_lease_fds(pid, install_state)
        if lease_state != "ok":
            return None
        return lease_venv if cmdline_venv in (None, lease_venv) else None
    if cmdline_venv is not None:
        return cmdline_venv
    if sys.platform == "linux" and not _is_isolated_python(cmdline_args):
        with suppress(OSError):
            raw_env = Path(f"/proc/{pid}/environ").read_bytes()
            env_map: dict[str, str] = {}
            for item in raw_env.split(b"\0"):
                key, sep, val = item.partition(b"=")
                if sep and key in (b"VIRTUAL_ENV", b"PYTHONPATH"):
                    env_map[key.decode("ascii")] = val.decode("utf-8", "surrogateescape")
            if v_env := env_map.get("VIRTUAL_ENV"):
                with suppress(OSError):
                    if (Path(v_env) / "pyvenv.cfg").is_file():
                        return str(Path(v_env).resolve())
            if py_path := env_map.get("PYTHONPATH"):
                return _venv_from_pythonpath(py_path)
    return None


def _check_accept_script(root: Path) -> str | None:
    current = Path(root)
    for part in Path(LISTENER_ACCEPT_RELPATH).parts:
        current = current / part
        try:
            st = os.lstat(current)
        except OSError as exc:
            return f"cannot inspect {LISTENER_ACCEPT_RELPATH} ({exc})"
        if stat.S_ISLNK(st.st_mode):
            return f"refusing symlink in listener acceptor path: {LISTENER_ACCEPT_RELPATH}"
    if not stat.S_ISREG(st.st_mode):
        return f"{LISTENER_ACCEPT_RELPATH} is not a regular file"
    try:
        source = current.read_bytes()
        compile(source, str(current), "exec", dont_inherit=True)
    except (OSError, SyntaxError, ValueError) as exc:
        return f"{LISTENER_ACCEPT_RELPATH} is unreadable or invalid ({exc})"
    return None


def _is_regular_git_blob(raw: bytes, relpath: str) -> bool:
    records = [rec for rec in raw.split(b"\0") if rec]
    if len(records) != 1:
        return False
    meta, sep, path_bytes = records[0].partition(b"\t")
    parts = meta.split(b" ")
    if not sep or len(parts) != 3:
        return False
    try:
        return (
            parts[0].decode("ascii") in _REGULAR_GIT_MODES
            and parts[1].decode("ascii") == "blob"
            and path_bytes.decode("utf-8") == relpath
        )
    except UnicodeDecodeError:
        return False


def is_listener_only_commit_move(
    git_cmd: Any,
    root: Path,
    pre: str,
    target: str,
    *,
    require_ancestor: bool = True,
) -> bool:
    """True only when ``pre -> target`` changes strictly ``gateway/listener/accept.py`` as a valid blob."""
    if sys.platform != "linux":
        return False
    from hermes_cli._early_recovery import is_object_id
    from hermes_cli.update_cmd_commit import read_target_files
    from hermes_cli.update_custody import run_git

    if not is_object_id(pre) or not is_object_id(target) or pre == target:
        return False
    try:
        status = run_git(
            git_cmd, ["status", "--porcelain=v1", "-z", "--untracked-files=no"],
            cwd=str(root), capture_output=True, stdin=subprocess.DEVNULL, timeout=30, check=False,
        )
        if status.returncode != 0 or status.stdout:
            return False
        if require_ancestor:
            anc = run_git(
                git_cmd, ["merge-base", "--is-ancestor", pre, target],
                cwd=str(root), capture_output=True, stdin=subprocess.DEVNULL, timeout=30, check=False,
            )
            if anc.returncode != 0:
                return False
        diff = run_git(
            git_cmd, ["diff", "--name-only", "-z", "--no-renames", pre, target, "--"],
            cwd=str(root), capture_output=True, stdin=subprocess.DEVNULL, timeout=60, check=False,
        )
        if diff.returncode != 0:
            return False
        changed = [item.decode("utf-8") for item in (diff.stdout or b"").split(b"\0") if item]
        if changed != [LISTENER_ACCEPT_RELPATH]:
            return False
        listed = run_git(
            git_cmd, ["ls-tree", "-z", "--full-tree", target, "--", LISTENER_ACCEPT_RELPATH],
            cwd=str(root), capture_output=True, stdin=subprocess.DEVNULL, timeout=60, check=False,
        )
        if listed.returncode != 0 or not _is_regular_git_blob(listed.stdout or b"", LISTENER_ACCEPT_RELPATH):
            return False
        blob = read_target_files(git_cmd, Path(root), target, (LISTENER_ACCEPT_RELPATH,)).get(LISTENER_ACCEPT_RELPATH)
        if blob is None:
            return False
        ast.parse(blob, filename=LISTENER_ACCEPT_RELPATH, feature_version=(3, 11))
        compile(blob, LISTENER_ACCEPT_RELPATH, "exec", dont_inherit=True)
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError, SyntaxError, ValueError):
        return False
    return True


def _check_runtime_compat(
    entry: dict[str, Any],
    *,
    pid: int,
    home: Path,
    root: Path,
    pre_runtime: Any,
    profile: str,
    check_accept_on_disk: bool,
    check_state_compat: bool,
) -> ListenerSwitchResult | None:
    from hermes_cli import update_pause_record as pause_record

    if pause_record.runs_on_previous_dependencies(root):
        return _blocked("deferred", profile, pid, "dependency sync failed for the updated code", needs_full_restart=True)
    if not _valid_fingerprint(pre_runtime):
        return _blocked(
            "deferred", profile, pid,
            "pre-update runtime fingerprint is unavailable; cannot confirm compatibility",
            needs_full_restart=True,
        )
    try:
        post_runtime = capture_runtime_fingerprint(root)
    except Exception as exc:  # health: allow BLE001 -- fail closed when target PM environment cannot be read
        return _blocked("deferred", profile, pid, f"could not read target runtime environment ({exc})", needs_full_restart=True)
    if pre_runtime["venv"] != post_runtime["venv"]:
        return _blocked("deferred", profile, pid, "dependency generation changed across the update", needs_full_restart=True)
    if (pre_runtime["python_version"] != post_runtime["python_version"]
            or pre_runtime["python_real"] != post_runtime["python_real"]):
        return _blocked("deferred", profile, pid, "Python interpreter changed across the update", needs_full_restart=True)
    proc_exe = _process_executable(pid)
    if proc_exe is None:
        return _blocked("deferred", profile, pid, "could not verify the running gateway's Python interpreter", needs_full_restart=True)
    if proc_exe != post_runtime["python_real"]:
        return _blocked(
            "deferred", profile, pid,
            "running gateway uses a different Python interpreter than the target runtime",
            needs_full_restart=True,
        )
    if post_runtime["venv"] is not None:
        proc_venv = _process_venv(
            pid, entry.get("argv"), install_state=_install_state_for_venv(post_runtime["venv"]),
        )
        if proc_venv is None:
            return _blocked(
                "deferred", profile, pid,
                "could not verify the running gateway's PM dependency generation",
                needs_full_restart=True,
            )
        if proc_venv != post_runtime["venv"]:
            return _blocked(
                "deferred", profile, pid,
                "running gateway uses a different PM dependency generation than the target runtime",
                needs_full_restart=True,
            )
    if check_accept_on_disk and (accept_err := _check_accept_script(root)):
        return _blocked("deferred", profile, pid, accept_err)
    if check_state_compat:
        from hermes_cli.update_state_compat import check_state_compat_for_tree

        report = check_state_compat_for_tree(Path(root), home=home)
        if not report.compatible:
            detail = "; ".join(f"{p.profile}: {p.reason}" for p in report.profiles if not p.compatible and p.reason)
            return _blocked(
                "deferred", profile, pid,
                f"saved-state compatibility check blocked ({detail or report.reason})",
                needs_full_restart=True,
            )
    return None


def _validate_owner_identity(
    owner: Any,
    *,
    profile: str,
    expected_pid: int | None,
    expected_instance_id: str | None,
    require_ready: bool,
) -> tuple[tuple[int, str, int] | None, ListenerSwitchResult | None]:
    from gateway.control_socket import CONTROL_PROTOCOL_VERSION

    if not isinstance(owner, dict):
        return None, _blocked("failed", profile, expected_pid, "gateway control socket did not answer")
    protocol = owner.get("protocol")
    if protocol is not None and protocol != CONTROL_PROTOCOL_VERSION:
        return None, _blocked(
            "unsupported", profile, expected_pid,
            f"unsupported control protocol {protocol!r}",
            needs_full_restart=True,
        )
    lproto = owner.get("listener_protocol")
    if lproto is not None and lproto != LISTENER_PROTOCOL_VERSION:
        return None, _blocked(
            "unsupported", profile, expected_pid,
            f"incompatible listener protocol {lproto!r}",
            needs_full_restart=True,
        )
    pid = _positive_int(owner.get("pid"))
    if pid is None:
        return None, _blocked("failed", profile, expected_pid, "gateway identity missing valid PID")
    if expected_pid is not None and pid != expected_pid:
        return None, _blocked("deferred", profile, expected_pid, f"gateway PID changed (expected {expected_pid}, saw {pid})")
    if "listener_pid" not in owner:
        return None, _blocked(
            "unsupported", profile, pid,
            "gateway does not report an isolated listener_pid",
            needs_full_restart=True,
        )
    instance_id = owner.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id:
        return None, _blocked("failed", profile, pid, "gateway identity missing instance_id")
    if expected_instance_id is not None and instance_id != expected_instance_id:
        return None, _blocked("deferred", profile, pid, "gateway instance_id changed", instance_id=instance_id)
    listener_pid = _positive_int(owner.get("listener_pid"))
    if listener_pid is None:
        return None, _blocked("deferred", profile, pid, "gateway does not report an active isolated listener_pid", instance_id=instance_id)
    state = owner.get("state")
    if state == "draining":
        return None, _blocked("deferred", profile, pid, "gateway is draining", old_listener_pid=listener_pid, instance_id=instance_id)
    if owner.get("restart_requested") is True:
        return None, _blocked("deferred", profile, pid, "gateway has a restart already requested", old_listener_pid=listener_pid, instance_id=instance_id)
    if require_ready and state != "ready":
        return None, _blocked("deferred", profile, pid, f"gateway state is {state!r}, not 'ready'", old_listener_pid=listener_pid, instance_id=instance_id)
    return (pid, instance_id, listener_pid), None


def probe_listener_owner_eligible(
    entry: dict[str, Any],
    *,
    root: Path,
    pre_runtime: Any,
    check_accept_on_disk: bool = True,
    check_state_compat: bool = True,
) -> tuple[dict[str, Any] | None, ListenerSwitchResult | None]:
    """Verify an isolated owner entry is eligible for an in-place listener replacement."""
    from gateway.control_socket import identify_gateway
    from gateway.status import get_process_start_time

    home_raw = entry.get("home")
    pid = _positive_int(entry.get("pid"))
    profile = _profile_name(home_raw, entry.get("profile"))
    if sys.platform != "linux":
        return None, _blocked("unsupported", profile, pid, "isolated Webapp listener replacement is only supported on Linux",
                              needs_full_restart=True)
    if not home_raw:
        return None, _blocked("failed", profile, pid, "gateway Hermes home is unknown")
    if pid is None:
        return None, _blocked("failed", profile, None, "gateway PID is unknown")
    expected_ct = entry.get("ct")
    if expected_ct is not None and get_process_start_time(pid) != expected_ct:
        return None, _blocked("deferred", profile, pid, f"gateway PID {pid} incarnation changed")
    home = Path(home_raw)
    if runtime_block := _check_runtime_compat(
        entry, pid=pid, home=home, root=root, pre_runtime=pre_runtime, profile=profile,
        check_accept_on_disk=check_accept_on_disk, check_state_compat=check_state_compat,
    ):
        return None, runtime_block
    owner = identify_gateway(home)
    _, owner_block = _validate_owner_identity(
        owner,
        profile=profile,
        expected_pid=pid,
        expected_instance_id=entry.get("_listener_instance_id"),
        require_ready=True,
    )
    if owner_block is not None:
        return None, owner_block
    assert isinstance(owner, dict)
    return owner, None


def _identity_matches(
    current: Any, *, pid: int, instance_id: str, expected_ct: int | None, get_start_time: Any,
) -> bool:
    return (
        isinstance(current, dict)
        and _positive_int(current.get("pid")) == pid
        and current.get("instance_id") == instance_id
        and (expected_ct is None or get_start_time(pid) == expected_ct)
    )


_INDETERMINATE_ERROR_TOKENS = (
    "timeout",
    "timed out",
    "malformed gateway control response",
    "response serialization failed",
    "response_too_large",
)


def _is_indeterminate_error(error: str | None) -> bool:
    if error is None:
        return True
    lower = error.lower()
    return any(tok in lower for tok in _INDETERMINATE_ERROR_TOKENS)


def _reconcile_missing_reply(
    home_path: Path,
    *,
    reason: str,
    profile: str,
    pid: int,
    old_listener_pid: int,
    instance_id: str,
    expected_ct: int | None,
) -> ListenerSwitchResult:
    from gateway.control_socket import identify_gateway
    from gateway.status import get_process_start_time

    current = identify_gateway(home_path)
    if _identity_matches(current, pid=pid, instance_id=instance_id, expected_ct=expected_ct, get_start_time=get_process_start_time):
        assert isinstance(current, dict)
        cur_listener = _positive_int(current.get("listener_pid"))
        if cur_listener is not None and cur_listener != old_listener_pid:
            return ListenerSwitchResult(
                status="replaced",
                profile=profile,
                gateway_pid=pid,
                old_listener_pid=old_listener_pid,
                new_listener_pid=cur_listener,
                instance_id=instance_id,
                reason="listener replacement confirmed on identity recheck after missing reply",
            )
    # replace_listener_verb does not cancel the coroutine on timeout, so an unchanged PID cannot rule out in-flight swap.
    return _blocked(
        "failed", profile, pid, reason,
        old_listener_pid=old_listener_pid, instance_id=instance_id, indeterminate=True,
    )


def _classify_control_failure(
    home_path: Path,
    *,
    reached: bool,
    error: str | None,
    profile: str,
    pid: int,
    old_listener_pid: int,
    instance_id: str,
    expected_ct: int | None,
) -> ListenerSwitchResult:
    if not reached:
        return _blocked("failed", profile, pid, "control socket unreachable or refused connection",
                        old_listener_pid=old_listener_pid, instance_id=instance_id)
    if error and "unknown verb" in error.lower():
        return _blocked("unsupported", profile, pid, "gateway does not support replace-listener",
                        old_listener_pid=old_listener_pid, instance_id=instance_id, needs_full_restart=True)
    if error and "not accepting a listener replacement" in error.lower():
        return _blocked("deferred", profile, pid, error, old_listener_pid=old_listener_pid, instance_id=instance_id)
    if error is None or _is_indeterminate_error(error):
        return _reconcile_missing_reply(
            home_path,
            reason=error or "replace-listener timed out or returned no reply",
            profile=profile, pid=pid, old_listener_pid=old_listener_pid,
            instance_id=instance_id, expected_ct=expected_ct,
        )
    return _blocked("failed", profile, pid, error, old_listener_pid=old_listener_pid, instance_id=instance_id)


def _verify_replaced_identity(
    home_path: Path,
    result: dict[str, Any],
    *,
    profile: str,
    pid: int,
    old_listener_pid: int,
    instance_id: str,
    expected_ct: int | None,
) -> ListenerSwitchResult:
    from gateway.control_socket import identify_gateway
    from gateway.status import get_process_start_time

    new_listener_pid = _positive_int(result.get("listener_pid"))
    if (new_listener_pid is None or new_listener_pid == old_listener_pid
            or result.get("pid") not in (None, pid)
            or result.get("instance_id") not in (None, instance_id)):
        unchanged = (
            new_listener_pid == old_listener_pid
            and result.get("pid") in (None, pid)
            and result.get("instance_id") in (None, instance_id)
        )
        return _blocked(
            "failed", profile, pid, "replace-listener returned an unexpected or unchanged listener_pid",
            old_listener_pid=old_listener_pid, instance_id=instance_id, indeterminate=not unchanged,
        )
    current = identify_gateway(home_path)
    matched = _identity_matches(
        current, pid=pid, instance_id=instance_id, expected_ct=expected_ct, get_start_time=get_process_start_time,
    )
    if not matched or not isinstance(current, dict) or _positive_int(current.get("listener_pid")) != new_listener_pid:
        still_old = matched and isinstance(current, dict) and _positive_int(current.get("listener_pid")) == old_listener_pid
        return _blocked(
            "failed", profile, pid, "listener replacement not confirmed by gateway identity check",
            old_listener_pid=old_listener_pid, instance_id=instance_id, indeterminate=not still_old,
        )
    return ListenerSwitchResult(
        status="replaced",
        profile=profile,
        gateway_pid=pid,
        old_listener_pid=old_listener_pid,
        new_listener_pid=new_listener_pid,
        instance_id=instance_id,
        reason="listener replaced without restarting live gateway",
    )


def replace_isolated_listener(
    home: Path | str,
    *,
    expected_pid: int | None = None,
    expected_instance_id: str | None = None,
    expected_ct: int | None = None,
    require_ready: bool = True,
    owner: dict[str, Any] | None = None,
    profile: str | None = None,
    timeout: float = 10.0,
) -> ListenerSwitchResult:
    """Invoke ``replace-listener`` and confirm ``pid``/``instance_id`` stayed unchanged while ``listener_pid`` moved."""
    from gateway.control_socket import identify_gateway, query_gateway_control_response
    from gateway.status import get_process_start_time

    home_path = Path(home)
    label = _profile_name(home_path, profile)
    if sys.platform != "linux":
        return _blocked("unsupported", label, expected_pid, "isolated Webapp listener replacement is only supported on Linux",
                        needs_full_restart=True)
    observed = identify_gateway(home_path) if owner is None else owner
    verified, owner_block = _validate_owner_identity(
        observed, profile=label, expected_pid=expected_pid,
        expected_instance_id=expected_instance_id, require_ready=require_ready,
    )
    if owner_block is not None or verified is None:
        return owner_block or _blocked("failed", label, expected_pid, "gateway identity check failed")
    pid, instance_id, old_listener_pid = verified
    if expected_ct is not None and get_process_start_time(pid) != expected_ct:
        return _blocked("deferred", label, pid, f"gateway PID {pid} incarnation changed",
                        old_listener_pid=old_listener_pid, instance_id=instance_id)
    result, reached, error = query_gateway_control_response(
        home_path, "replace-listener", params={"instance_id": instance_id, "listener_pid": old_listener_pid},
        timeout=timeout,
    )
    if result is None:
        return _classify_control_failure(
            home_path, reached=reached, error=error, profile=label, pid=pid,
            old_listener_pid=old_listener_pid, instance_id=instance_id, expected_ct=expected_ct,
        )
    return _verify_replaced_identity(
        home_path, result, profile=label, pid=pid,
        old_listener_pid=old_listener_pid, instance_id=instance_id, expected_ct=expected_ct,
    )


def switch_isolated_listener_after_update(
    entry: dict[str, Any],
    *,
    root: Path,
    pre_runtime: Any,
    timeout: float = 10.0,
) -> ListenerSwitchResult:
    """Validate post-swap compatibility and replace the isolated listener without stopping the gateway."""
    owner, block = probe_listener_owner_eligible(
        entry, root=root, pre_runtime=pre_runtime, check_accept_on_disk=True, check_state_compat=True,
    )
    if block is not None or owner is None:
        return block or _blocked("failed", _profile_name(entry.get("home"), entry.get("profile")), entry.get("pid"),
                                 "listener compatibility check failed")
    pinned, current = _positive_int(entry.get("_listener_pid")), owner["listener_pid"]
    if pinned is not None and current != pinned:
        # A completion lost after its switch leaves the parent resuming the pre-switch entry.
        return make_deferred_listener_result(
            entry, reason=f"its listener already changed from PID {pinned} to PID {current} during this update",
            indeterminate=True,
        )
    return replace_isolated_listener(
        entry["home"],
        expected_pid=entry["pid"],
        expected_instance_id=entry.get("_listener_instance_id"),
        expected_ct=entry.get("ct"),
        require_ready=True,
        owner=owner,
        profile=entry.get("profile"),
        timeout=timeout,
    )


def format_listener_switch_status(result: ListenerSwitchResult) -> str:
    """Format an explicit user-facing line for a completed or paused isolated listener switch."""
    if result.status == "replaced":
        return (
            f"  ↻ Webapp listener switched for profile '{result.profile}' (gateway PID {result.gateway_pid}): "
            f"listener {result.old_listener_pid} → {result.new_listener_pid}; live gateway kept running "
            "(deferred runtime restart remains pending until idle)."
        )
    profile_arg = result.profile.strip() if isinstance(result.profile, str) and result.profile.strip() else "default"
    prefix = f"hermes -p {profile_arg}"
    cmd = f"{prefix} gateway restart" if result.needs_full_restart else f"{prefix} gateway restart --listener-only"
    pid_text = f"gateway PID {result.gateway_pid}" if result.gateway_pid is not None else "gateway PID unknown"
    if result.indeterminate:
        return (
            f"  ⚠ Automatic listener switch paused for profile '{result.profile}' ({pid_text}): {result.reason}. "
            f"Replacement outcome could not be confirmed; run `{prefix} gateway status` before restarting "
            f"(deferred restart stays pending; run `{cmd}` once ready)."
        )
    return (
        f"  ⚠ Automatic listener switch paused for profile '{result.profile}' ({pid_text}): {result.reason}. "
        f"Live gateway and existing listener remain running untouched; deferred restart stays pending until "
        f"active work ends (or run `{cmd}` once ready)."
    )
