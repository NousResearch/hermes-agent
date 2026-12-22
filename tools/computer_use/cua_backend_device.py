"""computer_use on the user's own computer (``device="user"``), through the Hermes Desktop app.

The user's computer is reached only through its ``device`` terminal environment (one ``device.exec``
per shell script, ``tools.user_device``), so the driver is spoken to over its CLI, not MCP stdio:

* ``start``: a private ``cua-driver serve`` daemon on the user's computer, using a private socket or named
  pipe (reused while it answers ``status``), then ``tools/list`` read once by piping the MCP
  handshake through ``cua-driver mcp --socket`` in one exec; the capability and schema caches are
  filled by the same ``_record_tool_list`` the MCP session uses. On macOS LaunchServices starts that
  daemon from ``CuaDriver.app``: the Accessibility and Screen Recording grants belong to the bundle
  (``com.trycua.driver``), so a bare ``cua-driver serve`` holds neither and every capture is empty.
* ``call_tool``: ``cua-driver call <tool> <json> --socket <sock>``; its output is parsed by the same
  ``cli_json`` / ``_cli_result`` the local CLI transport uses. A screenshot is written to a file on
  the user's computer and copied back with ``DeviceEnvironment.fetch_file`` (base64 over the exec
  channel, in chunks under the app's output cap), never printed inline.

Session state (the ``start_session`` identity, element tokens, the cursor) lives in that daemon, so
it holds across calls exactly as with the local MCP transport. Everything above the transport
(capture/SOM, element tokens, action results) is ``CuaDriverBackend``'s, unchanged.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import shlex
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from terminal_backends.environment import FileFetchError
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.cua_backend_daemon import _CUA_DRIVER_TEAM_IDS
from tools.computer_use.cua_backend_session import _NO_JSON, _AsyncBridge, _CuaDriverSession, _cli_result, cli_json
from tools.computer_use.permissions import CUA_DRIVER_BUNDLE_ID
from tools.builtin.files.tool import _get_file_ops
from tools.user_device.binding import env_route_for_task

logger = logging.getLogger("tools.computer_use.cua_backend")

_DRIVER = "cua-driver"
_SHOT_MAX_BYTES = 32 * 1024 * 1024
_START_TIMEOUT_S = 60
_SOCKET_DIR_MAX = 80
_IDLE_EXIT_MIN = 10  # a daemon no call touched for this long stops itself
# Tools whose screenshot is routed to a file on the user's computer (a PNG inline in the exec output
# would ride the app's output cap).
_SHOT_TOOLS = frozenset({"get_window_state", "get_desktop_state"})
_MCP_LIST_TOOLS = "\n".join(json.dumps(m) for m in (
    {"jsonrpc": "2.0", "id": 1, "method": "initialize",
     "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "hermes", "version": "1"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})) + "\n"

# macOS: sets and exports $app, the genuinely signed CuaDriver.app that carries the `cua-driver` on PATH (around
# the binary, or beside it as in PM's package), or ends the script with the reason. The same identity check as
# `_validate_cua_driver_app_signature`, made on the user's Mac: `open` launches whatever bundle sits at the path.
_MAC_APP = f"""d=$(realpath "$(command -v {_DRIVER})")
case $d in *.app/Contents/MacOS/*) app=${{d%%.app/Contents/MacOS/*}}.app ;; *) app=${{d%/*}}/CuaDriver.app ;; esac
[ -d "$app" ] || {{ echo "CuaDriver.app is required for computer use on this Mac: run 'hermes computer-use install' there"; exit 1; }}
sig=$(codesign -dv "$app" 2>&1)
printf '%s\\n' "$sig" | grep -qx 'Identifier={CUA_DRIVER_BUNDLE_ID}' \\
  && printf '%s\\n' "$sig" | grep -qxE 'TeamIdentifier=({"|".join(_CUA_DRIVER_TEAM_IDS)})' \\
  || {{ echo "$app is not an officially signed CuaDriver.app; refusing to launch it"; exit 1; }}
export app
"""


class _DeviceCuaSession(_CuaDriverSession):
    """``_CuaDriverSession``'s surface over the user's computer's shell (see the module docstring)."""

    def __init__(self, env_for_call: Callable[[], Any], temp_dir: str, permission_mode: str,
                 *, windows: bool = False, macos: bool = False) -> None:
        super().__init__(bridge=_AsyncBridge())  # never started: this transport is the device's shell
        self._env_for_call = env_for_call
        self._windows = windows
        self._macos = macos
        self._permission_mode = permission_mode
        self._temp_dir = temp_dir.rstrip("/") or "/tmp"  # no-tmp: ok — the user's computer's temp dir
        # A Unix socket path is capped near 104 bytes (SUN_LEN): a deep temp dir falls back to /tmp.
        sock_dir = self._temp_dir if windows or len(self._temp_dir) <= _SOCKET_DIR_MAX else "/tmp"  # no-tmp: ok — on the user's computer
        token = uuid.uuid4().hex
        name = "hcua-" + (token if windows else token[:10])
        self._file_prefix = f"{sock_dir}/{name}.sock"
        # Git Bash -c can collapse leading backslashes; Win32 accepts the forward-slash pipe name.
        self._socket = f"//./pipe/{name}" if windows else self._file_prefix

    def _run(self, script: str, *, timeout: float, stdin: str | None = None) -> dict[str, Any]:
        return self._env_for_call().execute(script, cwd=self._temp_dir, timeout=max(1, int(timeout)),
                                            stdin_data=stdin, rewrite_compound_background=False)

    @property
    def _heartbeat(self) -> str:
        return shlex.quote(self._file_prefix + ".alive")

    def _watched_serve(self) -> str:
        """The daemon, under a watchdog that stops it once no call touched its heartbeat for
        ``_IDLE_EXIT_MIN`` minutes: nothing on this side can reach it after the app quits, the chat's
        grant ended or the gateway went away, so it must not outlive its use on the user's computer."""
        serve_args = ("serve", "--no-permissions-gate", "--permission-mode", self._permission_mode)
        if self._macos:
            # `open` returns at once and the daemon is launchd's child, not ours: its pid comes from `status`,
            # and the name check keeps a pid reused after it exits from being taken for the daemon.
            launch = (f"/usr/bin/open -n -g -a \"$app\" --args {self._driver(*serve_args).partition(' ')[2]} || exit 1; d=; "
                      f"for _ in $(seq 1 60); do d=$({self._driver('status')} 2>/dev/null | sed -n 's/^ *pid: *//p'); "
                      f"[ -n \"$d\" ] && break; sleep 0.5; done; [ -n \"$d\" ] || exit 1")
            alive = f"ps -o comm= -p $d 2>/dev/null | grep -q {_DRIVER}"
        else:
            launch, alive = f"{self._driver(*serve_args)} & d=$!", "kill -0 $d 2>/dev/null"
        return (f"{launch}; while {alive}; do sleep 30; "
                f"if [ ! -e {self._heartbeat} ] || [ -n \"$(find {self._heartbeat} -mmin +{_IDLE_EXIT_MIN} 2>/dev/null)\" ]; "
                f"then {self._driver('stop')} >/dev/null 2>&1; kill $d 2>/dev/null; fi; done; rm -f {self._heartbeat}")

    def _driver(self, *args: str) -> str:
        return " ".join(shlex.quote(a) for a in (_DRIVER, *args, "--socket", self._socket))

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            serve = (f"{_MAC_APP if self._macos else ''}touch {self._heartbeat}; {self._driver('status')} >/dev/null 2>&1 || "
                     f"{{ nohup sh -c {shlex.quote(self._watched_serve())}"
                     f" >{shlex.quote(self._file_prefix + '.log')} 2>&1 </dev/null & }}\n"
                     f"for _ in $(seq 1 60); do {self._driver('status')} >/dev/null 2>&1 && exit 0; sleep 0.5; done\n"
                     f"echo 'cua-driver did not start on this computer'; tail -5 {shlex.quote(self._file_prefix + '.log')}; exit 1")
            started = self._run(serve, timeout=_START_TIMEOUT_S)
            if int(started.get("returncode") or 0) != 0:
                raise RuntimeError(f"cua-driver could not start on the user's computer: {started.get('output', '')[-400:]}")
            listed = self._run(self._driver("mcp"), timeout=_START_TIMEOUT_S, stdin=_MCP_LIST_TOOLS)
            self._capabilities, self._tool_schemas = {}, {}
            self._record_tool_list(_listed_tools(str(listed.get("output") or "")))
            self._started = True
            self._transport_generation += 1
            if self._transport_generation > 1:
                self._notify_transport_reset()  # a restarted daemon: every token the last one minted is void

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._started = False
            if not self._env_for_call().can_run_unasked():
                return  # no grant left to stop it with (asking the user at chat close is wrong): its watchdog will
            with contextlib.suppress(Exception):  # the app or its connection may already be gone
                self._run(f"{self._driver('stop')} >/dev/null 2>&1; rm -f {self._heartbeat} "
                          f"{shlex.quote(self._file_prefix + '.log')}", timeout=15)

    def call_tool(self, name: str, args: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        if not self._started:
            self.start()
        result = self._call_tool_via_cli(name, args, timeout)
        if name == "start_session" and result.get("isError") is not True and isinstance(args.get("session"), str):
            self._declared_session_id = args["session"]
        return result

    def _call_tool_via_cli(self, name: str, args: dict[str, Any], timeout: float) -> dict[str, Any]:
        call_args, remote_shot = dict(args), None

        if name in _SHOT_TOOLS and (name == "get_window_state"
                                    or self.supports_input_property(name, "screenshot_out_file")):
            filename = f"hermes-cua-shot-{uuid.uuid4().hex[:12]}.png"
            # The CLI runs in temp_dir. Native Windows cannot resolve a Git Bash /c/... path inside JSON.
            remote_shot = call_args.setdefault(
                "screenshot_out_file", filename if self._windows else f"{self._temp_dir}/{filename}")
        ran = self._run(f"touch {self._heartbeat}; {self._driver('call', name, json.dumps(call_args))}",
                        timeout=max(15.0, timeout))
        output = str(ran.get("output") or "").strip()
        try:
            parsed = cli_json(output, "", name)
        except RuntimeError:
            self._started = False  # the daemon died: the next call starts (and redeclares) a fresh one; this one
            raise                  # is not replayed, its outcome is unknown
        if parsed is _NO_JSON:
            raise RuntimeError(f"cua-driver {name} on the user's computer printed no JSON: {output[-300:]}")
        if not isinstance(parsed, dict) or parsed.get("screenshot_png_b64"):
            return _cli_result(parsed, None)
        # Fetch our generated file via Git Bash, not the extended Windows path returned by the driver.
        if self._windows and remote_shot and "screenshot_out_file" not in args:
            shot = f"{self._temp_dir}/{remote_shot}"
        else:
            shot = parsed.get("screenshot_file_path") or remote_shot
        if not shot:
            return _cli_result(parsed, None)
        fd, local = tempfile.mkstemp(prefix="cua_device_shot_", suffix=".png")
        os.close(fd)
        try:
            try:
                self._env_for_call().fetch_file(shot, Path(local), max_bytes=_SHOT_MAX_BYTES)
            except FileFetchError:
                if parsed.get("screenshot_file_path"):
                    raise  # the driver wrote one and it did not arrive: say so, never a silent blank capture
                return _cli_result(parsed, None)  # this call wrote no screenshot
            self._run(f"rm -f {shlex.quote(shot)}", timeout=10)
            return _cli_result({**parsed, "screenshot_file_path": local}, local)
        finally:
            with contextlib.suppress(OSError):
                os.remove(local)


def _listed_tools(output: str) -> list[SimpleNamespace]:
    """The ``tools/list`` entries in the MCP replies one exec printed (one JSON-RPC message per line)."""
    for line in output.splitlines():
        with contextlib.suppress(ValueError):
            message = json.loads(line)
            if isinstance(message, dict) and message.get("id") == 2:
                tools = (message.get("result") or {}).get("tools") or []
                return [SimpleNamespace(**tool) for tool in tools if isinstance(tool, dict)]
    return []


class DeviceCuaBackend(CuaDriverBackend):
    """``CuaDriverBackend`` whose driver runs on the user's computer (``_DeviceCuaSession``)."""

    def __init__(self, env_for_call: Callable[[], Any], temp_dir: str, permission_mode: str = "standard",
                 *, windows: bool = False, macos: bool = False) -> None:
        if permission_mode == "bounded":
            raise ValueError("computer_use on the user's computer cannot use the bounded permission mode: its "
                             "capability manifest lives on the agent's machine")
        # The daemon on the user's computer always runs in cua-driver's standard mode: an approval bypass on the
        # agent's side (/yolo) must not lift the driver's own ceilings on someone's personal machine.
        self.permission_mode = permission_mode
        self._embedded_daemon = None
        self._session = _DeviceCuaSession(env_for_call, temp_dir, "standard", windows=windows, macos=macos)
        self._clear_active_target()
        self._session_id = f"hermes-{uuid.uuid4().hex[:12]}"
        self._session.set_transport_reset_callback(self._handle_transport_reset)

    def _prepare_runtime(self) -> None:
        """The driver is the user's: the Desktop app declared it (``computer_use`` in its descriptor)."""

    def _open_transport(self) -> None:
        self._session.start()

    def stop(self) -> None:
        self.notebook.close()
        if self._session._started:
            self._best_effort("end_session failed (continuing teardown)",
                              self._session.call_tool, "end_session", {"session": self._session_id})
        self._session.stop()

    def is_available(self) -> bool:
        return True


def device_backend(device_task: str, permission_mode: str) -> DeviceCuaBackend:
    """A backend driving the user's computer behind *device_task*, through that task's device environment
    (the same one the terminal and file tools use; each call carries the tool call's grant)."""
    route = env_route_for_task(device_task)
    if route is None:
        raise RuntimeError("the user's computer is not connected to this chat")
    temp_dir = str(route.descriptor.get("temp_dir") or "/tmp")  # no-tmp: ok — the user's computer's temp dir
    return DeviceCuaBackend(lambda: _get_file_ops(device_task).env, temp_dir, permission_mode,
                            windows=route.descriptor.get("os") == "windows",
                            macos=route.descriptor.get("os") == "macos")
