"""PM-backed cua-driver selection, MCP discovery and the runtime contract gate.
Config-derived policy (``_cua_no_overlay``, ``_run_driver`` ...) is looked up lazily through the facade."""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import sys
from pathlib import PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("tools.computer_use.cua_backend")

# PM owns the pinned binary; an explicit override remains externally owned.
_CUA_DRIVER_CMD_ENV = "HERMES_CUA_DRIVER_CMD"
_CUA_DRIVER_DEFAULT_CMD = "cua-driver"
_CUA_DRIVER_ARGS = ["mcp"]  # stdio MCP; fallback when the driver has no `manifest` verb
_CUA_DRIVER_RUNTIME_CONTRACT_MIN = (0, 20, 0)
_CUA_DRIVER_RUNTIME_CONTRACT_ARGS = {  # key order feeds the missing flags diagnostic
    "mcp": {"--socket", "--grant"},
    "serve": {"--socket", "--permission-mode", "--capability-manifest", "--approve-capability-manifest", "--embedded"},
    "stop": {"--socket"},
}
_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?")


def _cb():
    """Facade module (config/policy helpers), looked up lazily to avoid the import cycle."""
    from tools.computer_use import cua_backend
    return cua_backend

def _driver_json(driver_cmd: str, *args: str, timeout: float) -> Optional[dict[str, Any]]:
    """Run a driver verb and parse its stdout as a JSON object; None on spawn failure, empty stdout (older drivers
    print usage to stderr), unparseable or non-object output, or a non-zero exit."""
    proc = _cb()._run_driver(driver_cmd, *args, timeout=timeout, swallow=Exception)
    out = (proc.stdout or "").strip() if proc is not None else ""
    return None if proc is None or not out or proc.returncode != 0 else _json_object(out)

def _json_object(text: str) -> Optional[dict[str, Any]]:
    """``json.loads`` that yields a dict or None (unparseable / non-object)."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None

def _valid_mcp_args(invocation: Any) -> Optional[list[str]]:
    """``mcp_invocation.args`` when it is a list of strings (possibly empty), else None."""
    args = invocation.get("args") if isinstance(invocation, dict) else None
    return args if isinstance(args, list) and all(isinstance(a, str) for a in args) else None

def _has_path_separator(value: str) -> bool:
    return os.sep in value or (os.altsep is not None and os.altsep in value)

def _wsl_windows_path_to_posix(path: str) -> str:
    """Translate a Windows absolute manifest command to its DrvFS ``/mnt/<drive>/...`` form when Hermes runs in WSL
    (a Windows cua-driver manifest can report ``C:\\...`` while Hermes spawns via POSIX). Non-Windows paths and
    non-WSL hosts are returned unchanged."""
    if not re.match(r"^[A-Za-z]:[\\/]", path):
        return path
    try:
        from hermes_constants import is_wsl
        wsl = is_wsl()
    except Exception:
        wsl = False
    win = PureWindowsPath(path)
    drive = (win.drive or "").rstrip(":").lower()
    return "/".join(["/mnt", drive, *win.parts[1:]]) if wsl and drive else path

def resolve_cua_driver_cmd(override: Optional[str] = None) -> Optional[str]:
    """Read PM's selected binary without installing; never replace an explicit override."""
    configured = (override if override is not None else os.environ.get(_CUA_DRIVER_CMD_ENV, "")).strip()
    if configured:
        expanded = os.path.expanduser(configured)
        resolved = shutil.which(expanded)
        return expanded if resolved and _has_path_separator(expanded) else resolved
    from pm import installed_package

    installed = installed_package("cua-driver")
    return str(installed.binary) if installed and installed.binary else None

def cua_driver_binary_available() -> bool:
    """True if PM or an explicit override selects a local driver."""
    return resolve_cua_driver_cmd() is not None

def cua_driver_install_hint() -> str:
    return ("cua-driver is not installed. Install the pinned driver with:\n  hermes computer-use install\n"
            "Or run `hermes tools` and enable the Computer Use toolset to install it automatically.")

def _mcp_args_with_overlay_flag(args: list[str], driver_cmd: str = _CUA_DRIVER_DEFAULT_CMD) -> list[str]:
    """Return *args* with ``--no-overlay`` appended when configured and supported."""
    on = _cb()._cua_no_overlay() and _cua_driver_supports_no_overlay(driver_cmd)
    return [*args, "--no-overlay"] if on else list(args)

@functools.lru_cache(maxsize=1)
def _cua_driver_supports_no_overlay(driver_cmd: str) -> bool:
    """True if ``<driver> serve --help`` mentions ``--no-overlay`` (probed once); older drivers reject unknown flags, which
    would crash the MCP spawn."""
    try:
        proc = _cb()._run_driver(driver_cmd, "serve", "--help", timeout=3.0)
        return "--no-overlay" in (proc.stdout or "") + (proc.stderr or "")
    except Exception:
        return False

def _cli_flags(driver_cmd: str, timeout: float) -> dict[str, set[str]]:
    """dump-docs splits switches and value-taking options, both without leading dashes."""
    docs = _driver_json(driver_cmd, "dump-docs", "--type", "cli", timeout=timeout) or {}
    if not isinstance(commands := docs.get("commands"), list):
        return {}
    return {
        cmd["name"]: {"--" + arg["name"] for group in ("flags", "options")
                      if isinstance(cmd.get(group), list) for arg in cmd[group]
                      if isinstance(arg, dict) and isinstance(arg.get("name"), str)}
        for cmd in commands if isinstance(cmd, dict) and isinstance(cmd.get("name"), str)
    }

def _resolve_mcp_invocation(driver_cmd: str, *, timeout: float = 6.0) -> tuple[str, list[str]]:
    """Honor the driver's manifest. Without one, request the full tool registry when advertised."""
    manifest = _driver_json(driver_cmd, "manifest", timeout=timeout) or {}
    invocation = manifest.get("mcp_invocation")
    args = _valid_mcp_args(invocation)
    command = invocation.get("command") if args is not None and isinstance(invocation, dict) else None
    if args is None:
        args = list(_CUA_DRIVER_ARGS)
        flags = _cli_flags(driver_cmd, timeout).get("mcp")
        if flags is None:
            proc = _cb()._run_driver(driver_cmd, "mcp", "--help", timeout=timeout, swallow=Exception)
            flags = set((proc.stdout or proc.stderr or "").split()) if proc and not proc.returncode else set()
        if "--legacy-mcp" in flags:
            args.append("--legacy-mcp")
    # Translate a Windows ``C:\...`` command for WSL BEFORE the separator check (backslash is not a separator on
    # POSIX). A generic ``cua-driver`` name would lose the resolved user-local path under a GUI's thin PATH, so only
    # a concrete (path-bearing) command replaces the one we verified — and THAT binary is probed for `--no-overlay`,
    # not the system one.
    command = _wsl_windows_path_to_posix(command) if isinstance(command, str) and command else ""
    command = command if command and _has_path_separator(command) else driver_cmd
    return command, _mcp_args_with_overlay_flag(args, driver_cmd=command)

def _manifest_contract_reason(manifest: Optional[dict[str, Any]]) -> str:
    """Validate the manifest's launch command before checking the shared CLI contract."""
    if manifest is None:
        return "driver manifest is missing or invalid"
    if not _valid_mcp_args(manifest.get("mcp_invocation")):
        return "driver manifest does not provide an MCP launch command"
    advertised = {
        command["name"]: {arg["name"] for arg in command.get("args") or []
                          if isinstance(arg, dict) and isinstance(arg.get("name"), str)}
        for command in manifest.get("subcommands") or []
        if isinstance(command, dict) and isinstance(command.get("name"), str)
    }
    return _contract_reason(str(manifest.get("binary_version") or "").strip(), advertised)

def _contract_reason(version: str, advertised: dict[str, set[str]]) -> str:
    match = _SEMVER_RE.fullmatch(version)
    if not match:
        return "driver does not report a semantic version"
    if (tuple(map(int, match.groups())) < _CUA_DRIVER_RUNTIME_CONTRACT_MIN
            and not re.fullmatch(r"0\.0\.0-local-[\w.-]+", version)):
        return "Hermes computer use requires cua-driver 0.20.0 or newer"
    missing = [f"{command} {arg}" for command, required in _CUA_DRIVER_RUNTIME_CONTRACT_ARGS.items()
               for arg in sorted(required - advertised.get(command, set()))]
    return "driver is missing: " + ", ".join(missing) if missing else ""

def cua_driver_runtime_contract_status(binary: Optional[str] = None) -> dict[str, Any]:
    """Report whether a local driver can host Hermes' 0.20 integration."""
    resolved = binary or resolve_cua_driver_cmd()
    version: Optional[str] = None
    reason = "cua-driver is not installed"
    if resolved:
        timeout = 15.0 if sys.platform == "win32" else 5.0
        manifest = _driver_json(resolved, "manifest", timeout=timeout)
        if manifest is not None:
            version = str(manifest.get("binary_version") or "").strip() or None
            reason = _manifest_contract_reason(manifest)
        else:
            flags = _cli_flags(resolved, timeout)
            proc = _cb()._run_driver(resolved, "--version", timeout=timeout, swallow=Exception)
            if proc and not proc.returncode:
                version = proc.stdout.strip().removeprefix("cua-driver ") or None
            reason = _contract_reason(version or "", flags)
    return {"ready": not reason, "binary": resolved, "version": version, "reason": reason}

def cua_driver_update_check(*, timeout: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Historical import: upstream release polling is retired; PM owns the pin."""
    return None
