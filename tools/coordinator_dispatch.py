"""Fail-closed, profile-local dispatch for operator-configured coordinators."""

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from hermes_constants import get_default_hermes_root, get_hermes_home
from hermes_cli.config import load_config_readonly
from tools.registry import registry

_MAX_TIMEOUT_SECONDS = 300.0
_MAX_OUTPUT_CHARS = 8192
_SHELL_SYNTAX = re.compile(r"[;&|`$()<>{}\n\r]")
_ROUTE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class _DispatchConfigError(ValueError):
    """The profile does not contain a safe coordinator route configuration."""


def _safe_token(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or _SHELL_SYNTAX.search(value):
        raise _DispatchConfigError(f"{label} must be a non-empty shell-free string")
    return value


def _route_config(route_name: str) -> tuple[list[str], list[str], float]:
    if not isinstance(route_name, str) or not _ROUTE_NAME.fullmatch(route_name):
        raise _DispatchConfigError("route must be a safe configured route name")
    try:
        config = load_config_readonly()
    except Exception as exc:
        raise _DispatchConfigError(
            "coordinator_dispatch config could not be read"
        ) from exc
    section = config.get("coordinator_dispatch")
    if not isinstance(section, dict) or not isinstance(section.get("routes"), dict):
        raise _DispatchConfigError(
            "coordinator_dispatch.routes is missing or malformed"
        )
    raw = section["routes"].get(route_name)
    if raw is None:
        raise _DispatchConfigError(f"unknown coordinator route: {route_name}")
    if not isinstance(raw, dict):
        raise _DispatchConfigError(f"route {route_name!r} is malformed")
    argv, allowed_args = raw.get("argv"), raw.get("allowed_args", [])
    timeout = raw.get("timeout_seconds", 60.0)
    if not isinstance(argv, list) or not argv:
        raise _DispatchConfigError(
            f"route {route_name!r}.argv must be a non-empty list"
        )
    argv = [
        _safe_token(value, f"route {route_name!r}.argv[{index}]")
        for index, value in enumerate(argv)
    ]
    executable = Path(argv[0])
    if not executable.is_absolute():
        raise _DispatchConfigError(
            f"route {route_name!r} executable must be an absolute executable"
        )
    if executable.is_symlink() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise _DispatchConfigError(
            f"route {route_name!r} executable must be a regular, non-symlink executable"
        )
    if not isinstance(allowed_args, list) or any(
        not isinstance(value, str) for value in allowed_args
    ):
        raise _DispatchConfigError(
            f"route {route_name!r}.allowed_args must be a list of strings"
        )
    allowed_args = [
        _safe_token(value, f"route {route_name!r}.allowed_args")
        for value in allowed_args
    ]
    try:
        timeout = float(timeout)
    except (TypeError, ValueError) as exc:
        raise _DispatchConfigError(
            f"route {route_name!r}.timeout_seconds is malformed"
        ) from exc
    if not 0 < timeout <= _MAX_TIMEOUT_SECONDS:
        raise _DispatchConfigError(
            f"route {route_name!r}.timeout_seconds must be between 0 and 300"
        )
    return argv, allowed_args, timeout


@contextmanager
def _bound_executable(path: str) -> Iterator[tuple[str, int]]:
    """Open and validate the inode that the child will execute, or refuse the host."""
    if not sys.platform.startswith("linux") or not Path("/proc/self/fd").is_dir():
        raise _DispatchConfigError(
            "this platform cannot bind coordinator validation to the executed inode"
        )
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise _DispatchConfigError(
            "configured coordinator executable could not be opened safely"
        ) from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o111 == 0:
            raise _DispatchConfigError(
                "configured coordinator executable must be a regular, executable file"
            )
        yield f"/proc/self/fd/{descriptor}", descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _route_lock(executable: str) -> Iterator[None]:
    canonical = str(Path(executable).resolve(strict=True))
    lock_name = hashlib.sha256(os.fsencode(canonical)).hexdigest()
    lock_dir = get_default_hermes_root(home=get_hermes_home()) / "cache" / "coordinator_dispatch"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{lock_name}.lock").open("a+") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise _DispatchConfigError(
                    f"coordinator launcher {canonical!r} is busy"
                ) from exc
            unlock = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except BlockingIOError as exc:
            raise _DispatchConfigError(
                f"coordinator launcher {canonical!r} is busy"
            ) from exc
        try:
            yield
        finally:
            unlock()


def coordinator_dispatch(route: str, args: list[str] | None = None) -> str:
    """Run one configured route with optional arguments explicitly allowed by that route."""
    try:
        argv, allowed_args, timeout = _route_config(route)
        supplied = [] if args is None else args
        if not isinstance(supplied, list) or any(
            not isinstance(value, str) for value in supplied
        ):
            raise _DispatchConfigError("args must be a list of strings")
        if any(value not in allowed_args for value in supplied):
            raise _DispatchConfigError(
                "one or more args are not allowed by the configured route"
            )
        with _route_lock(argv[0]), _bound_executable(argv[0]) as (executable, descriptor):
            result = subprocess.run(
                [*argv, *supplied],
                executable=executable,
                pass_fds=(descriptor,),
                shell=False,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                env=os.environ.copy(),
            )
        return json.dumps(
            {
                "success": result.returncode == 0,
                "route": route,
                "returncode": result.returncode,
                "stdout": result.stdout[-_MAX_OUTPUT_CHARS:],
                "stderr": result.stderr[-_MAX_OUTPUT_CHARS:],
            }
        )
    except subprocess.TimeoutExpired:
        return json.dumps(
            {"success": False, "route": route, "error": "route timed out"}
        )
    except (OSError, _DispatchConfigError) as exc:
        return json.dumps({"success": False, "route": route, "error": str(exc)})


COORDINATOR_DISPATCH_SCHEMA = {
    "name": "coordinator_dispatch",
    "description": "Run an operator-configured coordinator route; no shell commands are accepted.",
    "parameters": {
        "type": "object",
        "properties": {
            "route": {"type": "string", "description": "Configured route name."},
            "args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional configured arguments.",
            },
        },
        "required": ["route"],
        "additionalProperties": False,
    },
}

registry.register(
    name="coordinator_dispatch",
    toolset="coordinator_dispatch",
    schema=COORDINATOR_DISPATCH_SCHEMA,
    handler=lambda args, **_: coordinator_dispatch(args.get("route"), args.get("args")),
    execution_timeout=_MAX_TIMEOUT_SECONDS + 5,
)
