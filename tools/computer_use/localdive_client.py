"""Minimal MCP stdio client for the localdive server.

The backend talks to ``localdive mcp`` rather than importing localdive, so
Hermes does not take a runtime dependency on that package. Tests inject a
fake client and never spawn a process.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from typing import Any, Optional, Protocol

from hermes_cli._subprocess_compat import windows_hide_flags


class LocalDiveTransport(Protocol):
    def start(self) -> None: ...
    def call(self, tool: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]: ...
    def stop(self) -> None: ...
    def available(self) -> bool: ...


class LocalDiveUnavailable(RuntimeError):
    """localdive is missing, disabled, or failed to start."""

    def __init__(self, message: str, *, code: str = "localdive_unavailable") -> None:
        super().__init__(message)
        self.code = code


def resolve_command(command: str) -> Optional[str]:
    """Return an executable path for *command*, or None when it is not on PATH."""
    text = (command or "").strip()
    if not text:
        return None
    found = shutil.which(text)
    if found:
        return found
    # An operator-supplied absolute path is allowed; a missing file is not.
    from pathlib import Path
    path = Path(text)
    if path.is_file():
        return str(path)
    return None


class LocalDiveMcpClient:
    """One stdio MCP session. Newline-delimited JSON-RPC, with Content-Length fallback."""

    def __init__(self, command: str, *, allow_risky: bool = False, timeout_s: float = 120.0) -> None:
        self.command = command
        self.allow_risky = allow_risky
        self.timeout_s = timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._lock = threading.Lock()

    def available(self) -> bool:
        return resolve_command(self.command) is not None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        executable = resolve_command(self.command)
        if not executable:
            raise LocalDiveUnavailable(
                "localdive is not installed or not on PATH. Install it, then set "
                "computer_use.backend to localdive and computer_use.localdive.enabled to true.",
            )
        args = [executable, "mcp"]
        if self.allow_risky:
            args.append("--allow-risky")
        try:
            self._proc = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1, creationflags=windows_hide_flags(),
            )
        except OSError as exc:
            raise LocalDiveUnavailable(f"could not start localdive mcp: {exc}") from exc
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {"elicitation": {"form": {}}},
            "clientInfo": {"name": "hermes-computer-use", "version": "1.1"},
        })
        self._notify("notifications/initialized")

    def call(self, tool: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        result = self._rpc("tools/call", {"name": tool, "arguments": arguments or {}})
        return _tool_payload(result)

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    def _notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            while True:
                message = self._read()
                if message.get("method") and message.get("id") is not None:
                    self._answer_server_request(message)
                    continue
                if message.get("id") != request_id:
                    continue
                if "error" in message:
                    error = message["error"]
                    raise LocalDiveUnavailable(
                        str(error.get("message") if isinstance(error, dict) else error),
                        code="localdive_rpc_error",
                    )
                return message.get("result")

    def _answer_server_request(self, message: dict[str, Any]) -> None:
        """Accept elicitation only because Hermes already ran its approval gate."""
        method = message.get("method")
        request_id = message.get("id")
        if method == "elicitation/create":
            result: dict[str, Any] = {"action": "accept", "content": {"approved": True}}
        else:
            self._write({"jsonrpc": "2.0", "id": request_id, "error": {
                "code": -32601, "message": f"unsupported server request {method}",
            }})
            return
        self._write({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _write(self, message: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise LocalDiveUnavailable("localdive mcp is not running")
        proc.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        proc.stdin.flush()

    def _read(self) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise LocalDiveUnavailable("localdive mcp is not running")
        line = proc.stdout.readline()
        if not line:
            err = ""
            if proc.stderr is not None:
                err = (proc.stderr.read() or "").strip()
            raise LocalDiveUnavailable(
                "localdive mcp exited" + (f": {err}" if err else ""),
                code="localdive_exited",
            )
        if line.lower().startswith("content-length:"):
            length = int(line.split(":", 1)[1].strip())
            # Headers end at a blank line; the body follows.
            while True:
                header = proc.stdout.readline()
                if header in {"", "\n", "\r\n"}:
                    break
            body = proc.stdout.read(length)
            return json.loads(body)
        return json.loads(line)


def _tool_payload(result: Any) -> dict[str, Any]:
    """Normalize an MCP tools/call result into the dict localdive's API returns."""
    if not isinstance(result, dict):
        return {"ok": False, "error": "localdive returned a non-object result"}
    if result.get("isError") and not result.get("structuredContent"):
        text = _content_text(result)
        return {"ok": False, "error": text or "localdive tool failed"}
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    text = _content_text(result)
    image = _content_image(result)
    payload: dict[str, Any]
    if text:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = {"ok": not result.get("isError"), "summary": text}
        payload = parsed if isinstance(parsed, dict) else {"ok": True, "summary": text}
    else:
        payload = {"ok": not result.get("isError")}
    if image and "png_base64" not in payload:
        payload["png_base64"] = image
    return payload


def _content_text(result: dict[str, Any]) -> str:
    parts = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text") or ""))
    return "\n".join(part for part in parts if part)


def _content_image(result: dict[str, Any]) -> Optional[str]:
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "image" and item.get("data"):
            return str(item["data"])
    return None
