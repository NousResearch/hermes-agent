"""The ``device`` terminal backend: commands run on the user's own computer through the Desktop app.

Only a ``device="user"`` tool call creates one (``tools.user_device.dispatch`` keys its task to this
backend; ``terminal.backend`` never names it). Like the SDK backends there is no local subprocess:
``_run_bash`` sends one ``device.exec`` server request to the connection that declared the device
(``gateway/user_device_bridge.py``) and the app runs the script with that computer's POSIX shell
(bash; Git Bash on Windows), so the base class's snapshot, cwd tracking and timeout handling, and
every file tool that runs through ``execute``, work there unchanged. Each exec carries the grant
the app minted for the current tool call (or the chat's standing grant for a background process's
output polls); the app refuses anything else.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import shlex
import threading
from functools import partial
import uuid
from pathlib import Path

from terminal_backends.environment import BaseEnvironment, FileFetchError
from terminal_backends.environment_output import _ThreadedProcessHandle
from tools.user_device.routes import may_ask_user
from tools.user_device.routes import (
    NOT_RUN_PREFIX, UNANSWERED_PREFIX, DeviceRequestError, DeviceRoute, current_call, renew_standing_grant, route_for_env_key)

_EXEC_GRACE_S = 30
_CANCEL_TIMEOUT_S = 10
_MAX_TIMEOUT_S = 86_400
# Exit code for an exec the app refused or could not start (the command never ran).
_NOT_RUN_EXIT = 126
# Raw bytes per fetch exec: ~700 KB of base64, under the app's ~1 MiB output cap.
_FETCH_CHUNK_BYTES = 512 * 1024


class DeviceEnvironment(BaseEnvironment):
    _stdin_mode = "payload"
    stdin_carries_bytes = False
    is_local = False
    uses_host_filesystem = False
    exact_read_chunk_bytes = _FETCH_CHUNK_BYTES
    # The app defines this (electron/user-device/executor.ts): it adds the tools it supplies to PATH. The saved PATH
    # is from the chat's first command, and the tools may have been installed or moved by an app update since.
    _after_snapshot = "declare -F _hermes_device_tools >/dev/null && _hermes_device_tools"

    def __init__(self, route: DeviceRoute, cwd: str, timeout: int):
        self._route = route
        self._temp_dir = str(route.descriptor.get("temp_dir") or "/tmp")  # no-tmp: ok — the user's device's temp dir
        super().__init__(cwd=cwd or str(route.descriptor.get("cwd") or "~"), timeout=timeout)
        self.init_session()

    @property
    def uses_windows_native_paths(self) -> bool:
        return self._route.descriptor.get("os") == "windows"

    def get_temp_dir(self) -> str:
        return self._temp_dir

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120, stdin_data: str | None = None):
        route = self._route
        device_id = route.descriptor.get("device_id")
        exec_id = uuid.uuid4().hex
        stopped = threading.Event()
        # Read on the calling thread: the handle's worker thread does not inherit the call's context.
        call = current_call.get()
        call_grant = call.current() if call is not None else None
        # A grant the app forgot (it restarted) is asked for again: by the call itself, or outside any call (a
        # background command's poll) as the route's standing grant.
        renew = call.reauthorize if call is not None and call_grant else partial(renew_standing_grant, route)
        if not may_ask_user.get():
            renew = lambda *_: None  # cleanup: no card, neither now nor after a refused grant
        # Asked here, before the command's timer starts (a poll allows seconds, a card waits for the person).
        first_grant = call_grant or route.grants.standing() or renew()
        timeout_s = max(1, min(int(timeout or self.timeout), _MAX_TIMEOUT_S))
        params = {"device_id": device_id, "exec_id": exec_id, "command": cmd_string, "login": bool(login),
                  "timeout_s": timeout_s}
        if stdin_data is not None:
            params["stdin"] = stdin_data

        def exec_fn() -> tuple[str, int]:
            grant = first_grant
            for last in (False, True):
                if stopped.is_set():  # checked before anything is sent: a stopped command never starts late
                    return f"{NOT_RUN_PREFIX}: it was stopped before it started]", _NOT_RUN_EXIT
                if not grant:
                    return f"{NOT_RUN_PREFIX}: it has not allowed this action]", _NOT_RUN_EXIT
                try:
                    answer = route.request("device.exec", {**params, "grant": grant}, timeout=timeout_s + _EXEC_GRACE_S,
                                           cancelled=stopped.is_set)
                except DeviceRequestError as exc:
                    if exc.code == 4403 and not last:
                        route.grants.drop(grant)  # the app forgot it (a restart, a setting change): ask once more,
                        grant = renew(stopped.is_set)  # withdrawn if the command times out or is stopped meanwhile
                        continue
                    if exc.code == 4403:
                        route.grants.drop(grant)
                    prefix = UNANSWERED_PREFIX if exc.outcome_unknown else NOT_RUN_PREFIX
                    return f"{prefix}: {exc.message}]", _NOT_RUN_EXIT
                output = str(answer.get("output") or "")
                if answer.get("truncated"):
                    output = "[earlier output was cut by the Hermes Desktop app]\n" + output
                return output, int(answer.get("exit_code", 1))
            return f"{NOT_RUN_PREFIX}]", _NOT_RUN_EXIT

        def cancel() -> None:
            stopped.set()
            try:
                route.request("device.cancel", {"device_id": device_id, "exec_id": exec_id}, timeout=_CANCEL_TIMEOUT_S)
            except DeviceRequestError:
                pass  # gone with its connection, or already finished

        return _ThreadedProcessHandle(exec_fn, cancel_fn=cancel)

    def fetch_file(self, remote_path: str, local_dest: Path, *, max_bytes: int) -> None:
        """``BaseEnvironment.fetch_file`` in chunks: the app keeps only the tail of an exec's output (about
        1 MiB), so a file sent as one base64 blob past ~750 KiB would lose its head. Raises ``FileFetchError``."""
        quoted = shlex.quote(remote_path)
        sized = self.execute(f"[ -f {quoted} ] && wc -c < {quoted}", timeout=30, rewrite_compound_background=False)
        tail = str(sized.get("output") or "").strip().splitlines()[-1:] or [""]
        if int(sized.get("returncode") or 0) != 0 or not tail[0].strip().isdigit():
            raise FileFetchError(f"could not read {remote_path!r} on the user's computer")
        size = int(tail[0].strip())
        if size > max_bytes:
            raise FileFetchError(f"{remote_path!r} exceeds the {max_bytes // (1024 * 1024)} MB delivery limit")
        Path(local_dest).write_bytes(self.fetch_file_chunks(remote_path, size))

    def fetch_file_chunks(self, remote_path: str, size: int, prefix: bytes = b"") -> bytes:
        """Complete a size-checked transfer, optionally continuing a file tool's first read."""
        quoted = shlex.quote(remote_path)
        data = bytearray(prefix)
        for offset in range(len(prefix), size, _FETCH_CHUNK_BYTES):
            marker = f"__HERMES_FETCH_{uuid.uuid4().hex[:12]}__"
            chunk = self.execute(f"echo {marker}; tail -c +{offset + 1} < {quoted} | head -c {_FETCH_CHUNK_BYTES} | base64; "
                                 f"echo {marker}", timeout=60, rewrite_compound_background=False)
            output = str(chunk.get("output") or "")
            first, last = output.find(marker), output.rfind(marker)
            if chunk.get("returncode") != 0 or first == -1 or last <= first:
                raise FileFetchError(f"transfer of {remote_path!r} from the user's computer was cut off")
            try:
                data += base64.b64decode("".join(output[first + len(marker):last].split()), validate=True)
            except (ValueError, binascii.Error) as exc:
                raise FileFetchError(f"transfer of {remote_path!r} was corrupted in transit: {exc}") from exc
            if len(data) != min(offset + _FETCH_CHUNK_BYTES, size):
                raise FileFetchError(f"transfer of {remote_path!r} returned a wrong-sized chunk")
        if prefix:
            # An edit must not persist a splice of two same-sized versions across execs.
            check = self.execute(
                f"(if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi) < {quoted}",
                timeout=60, rewrite_compound_background=False)
            digest = str(check.get("output") or "").split()[:1]
            if check.get("returncode") != 0 or digest != [hashlib.sha256(data).hexdigest()]:
                raise FileFetchError(f"could not verify the complete contents of {remote_path!r}")
        return bytes(data)

    def _prepare_command(self, command: str) -> tuple[str, str | None]:
        """Sent as written: this host's SUDO_PASSWORD / sudo cache belong to this machine, never the user's
        computer (a sudo there with no terminal fails plainly), and the macOS ``open`` ladder is this host's."""
        return command, None

    def can_run_unasked(self) -> bool:
        """True when work outside a tool call would run without asking the user (a standing grant is held)."""
        call = current_call.get()
        held = call.current() if call is not None else None
        return (held is not None or self._route.grants.standing() is not None) and self._route.connected()

    @staticmethod
    def not_run(result: dict) -> bool:
        """True when an ``execute`` result is the app's refusal (or no answer), not the command's own output:
        a background poll that got it never reached the process (``process_registry_env_log.unreachable_tick``)."""
        return result.get("returncode") == _NOT_RUN_EXIT and str(result.get("output") or "").lstrip().startswith(
            (NOT_RUN_PREFIX, UNANSWERED_PREFIX))

    def cleanup(self):
        """Nothing to stop on this side: the app owns its processes and kills them with the chat."""


def build_device_environment(*, cwd: str, timeout: int, task_id: str) -> DeviceEnvironment:
    """The environment for a device task key; refuses (never falls back to this machine) when no
    route is registered for it."""
    route = route_for_env_key(task_id)
    if route is None:
        raise ValueError("The user's computer is not connected to this chat (no device route for this task).")
    if not may_ask_user.get() and (route.grants.standing() is None or not route.connected()):
        raise ValueError("The user's computer cannot be reached without asking the user.")
    return DeviceEnvironment(route, cwd, timeout)
