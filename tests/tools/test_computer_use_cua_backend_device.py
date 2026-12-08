"""Regression tests for #166200.

Verifies remote ``device="user"`` cua-driver transport behavior across Windows
named-pipe endpoints, POSIX Unix-domain sockets (including SUN_LEN fallback),
temp-dir normalization, and real Windows ``cua-driver.exe`` execution over Git Bash.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tools.computer_use import cua_backend_device
from tools.user_device.paths import shell_path

# Valid 1x1 transparent PNG so _png_metrics / Image parsing succeed cleanly.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

_TOOLS_LIST = [
    {
        "name": "start_session",
        "inputSchema": {"type": "object", "properties": {"session": {"type": "string"}}},
    },
    {
        "name": "end_session",
        "inputSchema": {"type": "object", "properties": {"session": {"type": "string"}}},
    },
    {
        "name": "list_windows",
        "inputSchema": {
            "type": "object",
            "properties": {"on_screen_only": {"type": "boolean"}, "session": {"type": "string"}},
        },
    },
    {
        "name": "get_window_state",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pid": {"type": "integer"},
                "window_id": {"type": "integer"},
                "session": {"type": "string"},
                "max_elements": {"type": "integer"},
                "tree_format": {"type": "string", "enum": ["markdown", "elements"]},
                "screenshot_out_file": {"type": "string"},
            },
        },
    },
    {
        "name": "get_desktop_state",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string"},
                "screenshot_out_file": {"type": "string"},
            },
        },
    },
    {
        "name": "click",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pid": {"type": "integer"},
                "window_id": {"type": "integer"},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {"type": "string"},
                "session": {"type": "string"},
            },
        },
    },
    {
        "name": "set_config",
        "inputSchema": {
            "type": "object",
            "properties": {"session": {"type": "string"}, "max_image_dimension": {"type": "integer"}},
        },
    },
    {
        "name": "set_agent_cursor_enabled",
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"},
                "cursor_id": {"type": "string"},
                "session": {"type": "string"},
            },
        },
    },
]


class _RecordingDeviceEnv:
    """Fake ``DeviceEnvironment`` recording every shell script and ``fetch_file`` call."""

    def __init__(self) -> None:
        self.commands: list[dict[str, Any]] = []
        self.fetched: list[tuple[str, Path, int]] = []
        self.call_args: list[tuple[str, dict[str, Any]]] = []
        self.daemon_running = False

    def can_run_unasked(self) -> bool:
        return True

    def execute(
        self,
        script: str,
        *,
        cwd: str | None = None,
        timeout: int = 120,
        stdin_data: str | None = None,
        rewrite_compound_background: bool = True,
    ) -> dict[str, Any]:
        self.commands.append(
            {
                "script": script,
                "cwd": cwd,
                "timeout": timeout,
                "stdin_data": stdin_data,
                "rewrite_compound_background": rewrite_compound_background,
            }
        )
        if "nohup sh -c" in script and " serve " in script:
            self.daemon_running = True
            return {"returncode": 0, "output": ""}
        if "cua-driver status " in script:
            return {"returncode": 0 if self.daemon_running else 1, "output": ""}
        if "cua-driver mcp " in script:
            return {
                "returncode": 0,
                "output": json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": _TOOLS_LIST}}),
            }
        if "cua-driver stop " in script:
            self.daemon_running = False
            return {"returncode": 0, "output": ""}
        if "cua-driver call " in script:
            return self._handle_driver_call(script)
        return {"returncode": 0, "output": ""}

    def _handle_driver_call(self, script: str) -> dict[str, Any]:
        _, _, call_part = script.partition("cua-driver call ")
        tokens = shlex.split(call_part)
        tool_name = tokens[0]
        args = json.loads(tokens[1])
        self.call_args.append((tool_name, args))
        if tool_name == "list_windows":
            payload: dict[str, Any] = {
                "windows": [
                    {
                        "app_name": "TestApp",
                        "pid": 101,
                        "window_id": 202,
                        "is_on_screen": True,
                        "title": "Test",
                        "z_index": 1,
                    }
                ]
            }
        elif tool_name == "get_window_state":
            payload = {
                "content": [{"type": "text", "text": "ok"}],
                "structuredContent": {"window": "Test"},
                "window_title": "Test",
                "tree_markdown": '[0] AXWindow "Test"',
                "element_count": 1,
                "elements": [
                    {
                        "element_index": 0,
                        "role": "AXWindow",
                        "label": "Test",
                        "frame": {"x": 0, "y": 0, "w": 100, "h": 100},
                    }
                ],
                "screenshot_file_path": args.get("screenshot_out_file"),
            }
        else:
            payload = {"content": [{"type": "text", "text": "ok"}], "structuredContent": {"window": "Test"}}
        return {"returncode": 0, "output": json.dumps(payload)}

    def fetch_file(self, remote_path: str, local_dest: Path, *, max_bytes: int) -> None:
        self.fetched.append((remote_path, Path(local_dest), max_bytes))
        Path(local_dest).write_bytes(_PNG_1X1)


def _wire_fake_device(monkeypatch: pytest.MonkeyPatch, descriptor: dict[str, Any]) -> _RecordingDeviceEnv:
    fake_env = _RecordingDeviceEnv()
    route = SimpleNamespace(descriptor=dict(descriptor))
    monkeypatch.setattr(cua_backend_device, "env_route_for_task", lambda task: route if task == "dev-task" else None)
    monkeypatch.setattr(cua_backend_device, "_get_file_ops", lambda task: SimpleNamespace(env=fake_env))
    return fake_env


def _extract_cua_sockets(commands: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return ``(verb, socket_value)`` pairs across outer and ``sh -c`` driver invocations."""
    found: list[tuple[str, str]] = []

    def _scan(text: str) -> None:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        try:
            tokens = list(lexer)
        except ValueError:
            return
        for idx, tok in enumerate(tokens):
            if tok == "sh" and idx + 2 < len(tokens) and tokens[idx + 1] == "-c":
                _scan(tokens[idx + 2])
            elif tok == "cua-driver" and idx + 1 < len(tokens):
                verb = tokens[idx + 1]
                j = idx + 2
                while j < len(tokens) and tokens[j] not in {";", "&&", "||", "|", "&", "cua-driver"}:
                    if tokens[j] == "--socket" and j + 1 < len(tokens):
                        found.append((verb, tokens[j + 1]))
                        break
                    j += 1

    for cmd in commands:
        _scan(cmd["script"])
    return found


def test_windows_device_uses_named_pipe_and_temp_heartbeat_log(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_env = _wire_fake_device(
        monkeypatch,
        {"os": "windows", "temp_dir": "/c/Users/alice/AppData/Local/Temp"},
    )
    backend = cua_backend_device.device_backend("dev-task", "standard")
    backend.start()
    cap = backend.capture(mode="som")
    clicked = backend.click(x=10, y=20)
    backend.stop()

    assert cap.png_b64
    assert (cap.width, cap.height) == (1, 1)
    assert clicked.ok is True

    sockets = _extract_cua_sockets(fake_env.commands)
    verbs = {verb for verb, _ in sockets}
    assert {"serve", "status", "mcp", "call", "stop"} <= verbs

    unique_sockets = {sock for _, sock in sockets}
    assert len(unique_sockets) == 1
    pipe_path = next(iter(unique_sockets))
    match = re.fullmatch(r"//\./pipe/hcua-([0-9a-f]+)", pipe_path)
    assert match is not None, f"expected Windows named pipe, got {pipe_path!r}"
    assert not any(sock.endswith(".sock") for _, sock in sockets)

    token = match.group(1)
    expected_alive = f"/c/Users/alice/AppData/Local/Temp/hcua-{token}.alive"
    expected_log = f"/c/Users/alice/AppData/Local/Temp/hcua-{token}.log"
    all_scripts = "\n".join(c["script"] for c in fake_env.commands)

    assert f"{pipe_path}.alive" not in all_scripts
    assert f"{pipe_path}.log" not in all_scripts
    assert f"touch {expected_alive}" in all_scripts
    assert f"[ ! -e {expected_alive} ]" in all_scripts
    assert f"find {expected_alive} -mmin" in all_scripts
    assert f">{expected_log} 2>&1" in all_scripts
    assert f"tail -5 {expected_log}" in all_scripts
    assert f"rm -f {expected_alive} {expected_log}" in all_scripts

    gws_calls = [args for name, args in fake_env.call_args if name == "get_window_state"]
    assert len(gws_calls) == 1
    shot_path = gws_calls[0].get("screenshot_out_file")
    assert isinstance(shot_path, str)
    assert re.fullmatch(r"C:/Users/alice/AppData/Local/Temp/hermes-cua-shot-[0-9a-f]+\.png", shot_path)
    assert [r for r, _, _ in fake_env.fetched] == [shot_path]
    assert any(f"rm -f {shlex.quote(shot_path)}" in c["script"] for c in fake_env.commands)


@pytest.mark.parametrize("device_os", ["linux", "macos"])
@pytest.mark.parametrize(
    ("temp_dir", "expected_sock_dir"),
    [
        ("/var/folders/hermes_short", "/var/folders/hermes_short"),
        ("/" + "a" * 90, "/tmp"),  # no-tmp: ok -- remote POSIX device temp_dir fallback
    ],
)
def test_posix_device_keeps_unix_socket_and_sun_len_fallback(
    monkeypatch: pytest.MonkeyPatch,
    device_os: str,
    temp_dir: str,
    expected_sock_dir: str,
) -> None:
    fake_env = _wire_fake_device(monkeypatch, {"os": device_os, "temp_dir": temp_dir})
    backend = cua_backend_device.device_backend("dev-task", "standard")
    backend.start()
    backend.capture(mode="som")
    backend.stop()

    sockets = _extract_cua_sockets(fake_env.commands)
    unique_sockets = {sock for _, sock in sockets}
    assert len(unique_sockets) == 1
    sock_path = next(iter(unique_sockets))
    match = re.fullmatch(rf"{re.escape(expected_sock_dir)}/hcua-([0-9a-f]+)\.sock", sock_path)
    assert match is not None, f"expected POSIX socket in {expected_sock_dir!r}, got {sock_path!r}"

    token = match.group(1)
    all_scripts = "\n".join(c["script"] for c in fake_env.commands)
    assert f"touch {temp_dir}/hcua-{token}.alive" in all_scripts
    assert f">{temp_dir}/hcua-{token}.log 2>&1" in all_scripts
    assert f"rm -f {temp_dir}/hcua-{token}.alive {temp_dir}/hcua-{token}.log" in all_scripts

    gws_calls = [args for name, args in fake_env.call_args if name == "get_window_state"]
    assert len(gws_calls) == 1
    shot_path = gws_calls[0].get("screenshot_out_file")
    assert isinstance(shot_path, str)
    assert re.fullmatch(rf"{re.escape(temp_dir)}/hermes-cua-shot-[0-9a-f]+\.png", shot_path)


def test_windows_backslash_temp_dir_normalizes_for_shell_and_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_env = _wire_fake_device(
        monkeypatch,
        {"os": "windows", "temp_dir": r"C:\Users\alice\AppData\Local\Temp\\"},
    )
    backend = cua_backend_device.device_backend("dev-task", "standard")
    backend.start()
    backend.capture(mode="som")
    backend.stop()

    assert all(c["cwd"] == "/c/Users/alice/AppData/Local/Temp" for c in fake_env.commands)
    sockets = _extract_cua_sockets(fake_env.commands)
    unique_sockets = {sock for _, sock in sockets}
    assert len(unique_sockets) == 1
    pipe_path = next(iter(unique_sockets))
    match = re.fullmatch(r"//\./pipe/hcua-([0-9a-f]+)", pipe_path)
    assert match is not None

    token = match.group(1)
    all_scripts = "\n".join(c["script"] for c in fake_env.commands)
    assert f"/c/Users/alice/AppData/Local/Temp/hcua-{token}.alive" in all_scripts
    assert f"/c/Users/alice/AppData/Local/Temp/hcua-{token}.log" in all_scripts

    gws_calls = [args for name, args in fake_env.call_args if name == "get_window_state"]
    assert len(gws_calls) == 1
    shot_path = gws_calls[0].get("screenshot_out_file")
    assert isinstance(shot_path, str)
    assert re.fullmatch(r"C:/Users/alice/AppData/Local/Temp/hermes-cua-shot-[0-9a-f]+\.png", shot_path)


def _find_windows_cua_driver() -> Path | None:
    on_path = shutil.which("cua-driver")
    if on_path:
        return Path(on_path)
    tools_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "hermes" / "tools"
    if tools_dir.is_dir():
        for exe in sorted(tools_dir.glob("cua-driver-*/cua-driver.exe")):
            if exe.is_file():
                return exe
    return None


def _find_git_bash() -> Path | None:
    candidate = Path(r"C:\Program Files\Git\bin\bash.exe")
    return candidate if candidate.is_file() else None


@pytest.mark.platforms("windows")
@pytest.mark.skipif(
    not (_find_windows_cua_driver() and _find_git_bash()),
    reason="requires cua-driver.exe and Git Bash on Windows",
)
def test_windows_real_cua_driver_session_over_named_pipe(tmp_path: Path) -> None:
    driver_exe = _find_windows_cua_driver()
    git_bash = _find_git_bash()
    assert driver_exe is not None and git_bash is not None

    bash_temp_dir = shell_path(str(tmp_path), windows=True)
    driver_bash_dir = shell_path(str(driver_exe.parent), windows=True)

    class _GitBashDeviceEnv:
        def can_run_unasked(self) -> bool:
            return True

        def execute(
            self,
            script: str,
            *,
            cwd: str | None = None,
            timeout: int = 120,
            stdin_data: str | None = None,
            rewrite_compound_background: bool = True,
        ) -> dict[str, Any]:
            env = {
                **os.environ,
                "MSYS_NO_PATHCONV": "1",
                "MSYS2_ARG_CONV_EXCL": "*",
                "PATH": f"{driver_bash_dir}:{os.environ.get('PATH', '')}",
            }
            proc = subprocess.run(
                [str(git_bash), "-lc", script],
                cwd=str(tmp_path),
                env=env,
                input=stdin_data,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            return {"returncode": proc.returncode, "output": (proc.stdout or "") + (proc.stderr or "")}

    env_stub = _GitBashDeviceEnv()
    session = None
    try:
        session = cua_backend_device._DeviceCuaSession(
            lambda: env_stub,
            bash_temp_dir,
            "standard",
            device_os="windows",
        )
        session.start()
        result = session.call_tool("list_windows", {})
        assert result.get("isError") is not True
    finally:
        if session is not None:
            if session._started:
                session.stop()
            else:
                try:
                    env_stub.execute(
                        f"{session._driver('stop')} >/dev/null 2>&1; rm -f {session._heartbeat} {shlex.quote(session._log_path)}",
                        timeout=15,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
