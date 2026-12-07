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

import threading
import uuid

from terminal_backends.environment import BaseEnvironment
from terminal_backends.environment_output import _ThreadedProcessHandle
from tools.user_device.routes import (
    NOT_RUN_PREFIX, DeviceRequestError, DeviceRoute, current_call, renew_standing_grant, route_for_env_key)

_EXEC_GRACE_S = 30
_CANCEL_TIMEOUT_S = 10
_MAX_TIMEOUT_S = 86_400
# Exit code for an exec the app refused or could not start (the command never ran).
_NOT_RUN_EXIT = 126


class DeviceEnvironment(BaseEnvironment):
    _stdin_mode = "payload"
    is_local = False
    uses_host_filesystem = False

    def __init__(self, route: DeviceRoute, cwd: str, timeout: int):
        self._route = route
        self._temp_dir = str(route.descriptor.get("temp_dir") or "/tmp")  # no-tmp: ok — the user's device's temp dir
        super().__init__(cwd=cwd or str(route.descriptor.get("cwd") or "~"), timeout=timeout)
        self.init_session()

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
        renew = call.reauthorize if call is not None and call_grant else (lambda: renew_standing_grant(route))
        timeout_s = max(1, min(int(timeout or self.timeout), _MAX_TIMEOUT_S))
        params = {"device_id": device_id, "exec_id": exec_id, "command": cmd_string, "login": bool(login),
                  "timeout_s": timeout_s}
        if stdin_data is not None:
            params["stdin"] = stdin_data

        def exec_fn() -> tuple[str, int]:
            grant = call_grant or route.grants.standing()
            for last in (False, True):
                grant = grant or renew()
                if not grant:
                    return f"{NOT_RUN_PREFIX}: it has not allowed this action]", _NOT_RUN_EXIT
                try:
                    answer = route.request("device.exec", {**params, "grant": grant}, timeout=timeout_s + _EXEC_GRACE_S,
                                           cancelled=stopped.is_set)
                except DeviceRequestError as exc:
                    if exc.code == 4403:
                        route.grants.drop(grant)  # the app forgot it (a restart, a setting change)
                        grant = None
                        if not last:
                            continue  # ask once more
                    return f"{NOT_RUN_PREFIX}: {exc.message}]", _NOT_RUN_EXIT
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

    def _prepare_command(self, command: str) -> tuple[str, str | None]:
        """Sent as written: this host's SUDO_PASSWORD / sudo cache belong to this machine, never the user's
        computer (a sudo there with no terminal fails plainly), and the macOS ``open`` ladder is this host's."""
        return command, None

    @staticmethod
    def not_run(result: dict) -> bool:
        """True when an ``execute`` result is the app's refusal (or no answer), not the command's own output:
        a background poll that got it never reached the process (``process_registry_env_log.unreachable_tick``)."""
        return result.get("returncode") == _NOT_RUN_EXIT and str(result.get("output") or "").lstrip().startswith(
            NOT_RUN_PREFIX)

    def cleanup(self):
        """Nothing to stop on this side: the app owns its processes and kills them with the chat."""


def build_device_environment(*, cwd: str, timeout: int, task_id: str) -> DeviceEnvironment:
    """The environment for a device task key; refuses (never falls back to this machine) when no
    route is registered for it."""
    route = route_for_env_key(task_id)
    if route is None:
        raise ValueError("The user's computer is not connected to this chat (no device route for this task).")
    return DeviceEnvironment(route, cwd, timeout)
