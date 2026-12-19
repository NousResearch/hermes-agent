"""Cross-platform Computer Use readiness + macOS permission helpers. "Ready to drive" differs per platform: macOS
needs explicit TCC grants (Accessibility + Screen Recording) via cua-driver ``permissions status`` / ``permissions
grant``; Windows/Linux have no TCC toggles, so readiness == driver health. The grants attach to cua-driver's OWN
identity (``com.trycua.driver``), not Hermes, so ``grant`` launches CuaDriver via LaunchServices for correct dialog
attribution. ``cua-driver doctor --json`` is the universal signal; ``computer_use_status`` folds it with the macOS
detail into one payload for the desktop card, the ``permissions`` CLI and ``/api/tools/computer-use/status``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import suppress
from typing import Any, Dict, Optional

from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli.config import load_config

_RUNTIME_PLATFORMS = frozenset({"darwin", "win32", "linux"})  # mirrors the toolset platform_gate
_BOOLS = ("accessibility", "screen_recording", "screen_recording_capturable")
CUA_DRIVER_BUNDLE_ID = "com.trycua.driver"  # the only identity TCC rows and the private daemon are keyed to
_TCC_SERVICES = {"accessibility": "Accessibility", "screen_recording": "ScreenCapture"}  # status field -> tccutil service
TCC_FIELDS = tuple(_TCC_SERVICES)

def stale_tcc_grant_hint(*missing: str) -> str:
    """Recovery text for grants the daemon reports missing while System Settings shows the CuaDriver toggle ON.

    TCC keys each row to the app's code-signing requirement, so a row written for an earlier CuaDriver build can
    stop matching after a driver update: the toggle stays ON, the daemon is denied, and flipping the toggle does
    not rewrite the requirement (trycua/cua#3170). Only a reset + re-grant recovers it, so the hint names the
    exact rows for the *missing* status fields.
    """
    resets = " && ".join(f"tccutil reset {_TCC_SERVICES[f]} {CUA_DRIVER_BUNDLE_ID}" for f in missing if f in _TCC_SERVICES)
    if not resets:
        return ""
    return ("If System Settings already shows CuaDriver ON, the stored grant is stale (it no longer matches the installed "
            f"driver's signature): run `{resets}`, then `hermes computer-use permissions grant`.")

# Per-app access (``computer_use.app_access: {<app>: read|interact}`` in the profile's config.yaml). ``read`` lets
# the agent capture the app but refuses every input/focus action aimed at it, enforced in computer_use dispatch.
# Any other value is not a mode Hermes can enforce and fails closed to ``read``; ``interact`` (or no entry) is the
# default. Toolsets that can script apps outside computer_use (osascript, xdotool, UI automation from code) make a
# read-only rule advisory, so the status payload names them and the Desktop editor only offers rules without them.
APP_ACCESS_MODES = ("read", "interact")
APP_ACCESS_BYPASS_TOOLSETS = ("terminal", "code_execution")
# ``computer_use.read_only_session: true`` is the explicit restricted profile mode: every agent built for the profile
# (delegate children inherit ``disabled_toolsets``) loses the shell, script and page-driving toolsets below, and
# computer_use refuses every input action on every app (rule ``*``). Both bind at runtime start: turning the mode off
# widens nothing until a new session / runtime is built. Off (the default) leaves a profile exactly as before.
READ_ONLY_SESSION_TOOLSETS = ("terminal", "code_execution", "browser")
READ_ONLY_SESSION_RULE = "*"
# File edits are withheld too (schemas dropped at agent build, calls refused at dispatch); reads stay available.
READ_ONLY_SESSION_TOOLS = ("write_file", "patch")


def read_only_session_refusal(tool: str) -> Optional[str]:
    """Refusal JSON for *tool* while the profile is in read-only session mode, else None. Dispatch-time, so it
    also covers chats that were already running when the mode was turned on."""
    if tool not in READ_ONLY_SESSION_TOOLS or not read_only_session():
        return None
    error = (f"{tool} refused: this profile runs read-only chats (computer_use.read_only_session); "
             "files can be read, not changed")
    return json.dumps({"error": error, "code": "read_only_session"})


def read_only_session(cfg: Optional[dict[str, Any]] = None) -> bool:
    """``computer_use.read_only_session`` for the current profile; an unreadable config is not restricted."""
    if cfg is None:
        cfg = {}
        with suppress(Exception):
            cfg = load_config() or {}
    section = (cfg.get("computer_use") or {}) if isinstance(cfg, dict) else {}
    return isinstance(section, dict) and section.get("read_only_session") is True


def _read_only_entries(cfg: Optional[dict[str, Any]]) -> tuple[list[str], dict[str, str]]:
    """Configured read-only app names as written, plus ``{app: unsupported value}``."""
    if cfg is None:
        cfg = {}
        with suppress(Exception):
            cfg = load_config() or {}
    raw = ((cfg.get("computer_use") or {}) if isinstance(cfg, dict) else {}).get("app_access") or {}
    names, unsupported = [], {}
    for app, mode in (raw.items() if isinstance(raw, dict) else ()):
        name, value = str(app or "").strip(), str(mode or "").strip().lower()
        if not name or value == "interact":
            continue
        if value != "read":
            unsupported[name] = str(mode)
        names.append(name)
    return names, unsupported


def app_access_rules(cfg: Optional[dict[str, Any]] = None) -> tuple[frozenset[str], dict[str, str]]:
    """``(read-only app names, lower-cased; {app: unsupported value})`` from ``computer_use.app_access``, plus
    ``*`` (every app) under ``computer_use.read_only_session``. Unreadable config -> no rules (opt-in)."""
    if cfg is None:
        cfg = {}
        with suppress(Exception):
            cfg = load_config() or {}
    names, unsupported = _read_only_entries(cfg)
    rules = {n.lower() for n in names} | ({READ_ONLY_SESSION_RULE} if read_only_session(cfg) else set())
    return frozenset(rules), unsupported


def read_only_rule_for(target: Optional[str], rules: frozenset[str]) -> Optional[str]:
    """The rule covering *target* (same fuzzy match as the input-target guard: either name contains the other,
    so ``Notes`` covers ``com.apple.Notes``; an over-match refuses, never allows)."""
    if READ_ONLY_SESSION_RULE in rules:
        return READ_ONLY_SESSION_RULE
    wanted = str(target or "").strip().lower()
    return next((r for r in sorted(rules) if wanted and (r in wanted or wanted in r)), None) if wanted else None


def app_access_status() -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    with suppress(Exception):
        cfg = load_config() or {}
    names, unsupported = _read_only_entries(cfg)
    session = read_only_session(cfg)
    bypass: list[str] = []
    with suppress(Exception):
        from hermes_cli.tools_config import _get_platform_tools  # health: allow PLC0415 -- pulls the toolset registry, which imports computer_use; only the status card needs it
        enabled = _get_platform_tools(cfg, "cli", include_default_mcp_servers=False)
        # read_only_session withholds those toolsets from every session of this profile, so none bypasses a rule
        bypass = [] if session else [t for t in APP_ACCESS_BYPASS_TOOLSETS if t in enabled]

    return {"read_only": sorted(names, key=str.lower), "unsupported": sorted(unsupported), "bypass_toolsets": bypass,
            "read_only_session": session, "withheld_toolsets": list(READ_ONLY_SESSION_TOOLSETS) if session else []}


def _child_env() -> dict[str, str]:
    """cua-driver child env (telemetry policy + provider secrets stripped); ``os.environ`` on import error.

    cua-driver is a third-party binary — it must never inherit provider API keys (#53503/#55709/#58889
    lineage). Each layer degrades gracefully so permission probes never break on a helper import error.
    """
    try:
        from tools.computer_use.cua_backend import sanitized_cua_driver_env
        return sanitized_cua_driver_env()
    except Exception:
        return dict(os.environ)

def _run(binary: str, *args: str, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run([binary, *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                          timeout=timeout, env=_child_env(), stdin=subprocess.DEVNULL, creationflags=windows_hide_flags(), check=False)

def _json_out(binary: str, *args: str, timeout: float) -> Any:
    """Run ``binary args`` and parse stdout as JSON (``None`` on empty output)."""
    raw = (_run(binary, *args, timeout=timeout).stdout or "").strip()
    return json.loads(raw) if raw else None

def _doctor(binary: str) -> Optional[dict[str, Any]]:
    """``cua-driver doctor --json`` → ``{ok, checks:[{label,status,message}]}`` (None on any failure)."""
    try:
        data = _json_out(binary, "doctor", "--json", timeout=12)
    except Exception:
        data = None
    if not isinstance(data, dict):
        return None
    checks = [{k: str(p.get(k, "")) for k in ("label", "status", "message")} for p in data.get("probes", []) if isinstance(p, dict)]
    return {"ok": bool(data.get("ok")), "checks": checks}

def _mac_permissions(binary: str, out: dict[str, Any]) -> None:
    """Fold ``cua-driver permissions status --json`` booleans (+ ``source``) into ``out``."""
    try:
        data = _json_out(binary, "permissions", "status", "--json", timeout=10)
    except subprocess.TimeoutExpired:
        out["error"] = "cua-driver permissions status timed out"
    except Exception as exc:  # spawn failure or malformed JSON
        out["error"] = f"cua-driver permissions status failed: {exc}"
    else:
        if isinstance(data, dict):
            out.update({k: data[k] for k in _BOOLS if isinstance(data.get(k), bool)})
            if isinstance(data.get("source"), dict):
                out["source"] = data["source"]

def computer_use_status(driver_cmd: Optional[str] = None) -> dict[str, Any]:
    """OS-aware readiness for the desktop card; key order is an API payload contract. ``ready`` is the single signal the
    UI keys off: macOS = both TCC grants, elsewhere = driver health (no TCC model); ``None`` = unknown (binary missing /
    probe failed). ``can_grant`` is macOS-only."""
    from plugins.computer_use import DEFAULT_BACKEND, configured_backend_name, get_active_provider
    from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd  # same resolver as the tool itself
    plat, name = sys.platform, configured_backend_name()
    binary = resolve_cua_driver_cmd(driver_cmd) if name == DEFAULT_BACKEND else None
    out: dict[str, Any] = {"platform": plat, "platform_supported": plat in _RUNTIME_PLATFORMS,
                           "installed": bool(binary), "version": None, "ready": None, "can_grant": plat == "darwin",
                           "checks": [], "source": None, "error": None, **{k: None for k in _BOOLS},
                           "app_access": app_access_status()}
    if name != DEFAULT_BACKEND:  # another driver is selected: cua-driver probes and TCC grants do not apply
        out.update(platform_supported=True, can_grant=False)
        try:
            provider = get_active_provider()
        except LookupError as e:
            out["error"] = str(e)
            return out
        out.update(installed=True, version=f"{provider.display_name} (computer_use.backend: {provider.name})",
                   ready=provider.is_available())
        return out
    if not binary:
        return out
    with suppress(Exception):
        out["version"] = (_run(binary, "--version", timeout=5).stdout or "").strip() or None
    doctor = _doctor(binary)
    if doctor is not None:
        out["checks"] = doctor["checks"]
    if plat == "darwin":
        _mac_permissions(binary, out)
        if out["error"] is None:
            out["ready"] = out["accessibility"] is True and out["screen_recording"] is True
    elif doctor is not None:
        out["ready"] = doctor["ok"]  # no TCC model off macOS
    return out

def request_permissions_grant(driver_cmd: Optional[str] = None) -> int:
    """Run ``cua-driver permissions grant`` (macOS), streaming its output. Returns the driver's exit code (0 ok), 2 if
    the binary is missing, 64 on a non-macOS platform (no TCC model to grant)."""
    if sys.platform != "darwin":
        print("Computer Use permissions are a macOS concept; nothing to grant here.")
        return 64
    from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd
    binary = resolve_cua_driver_cmd(driver_cmd)
    if not binary:
        print("cua-driver: not installed. Run: hermes computer-use install")
        return 2
    print("Requesting Accessibility + Screen Recording for CuaDriver.\n"
          f"macOS will show a dialog attributed to CuaDriver ({CUA_DRIVER_BUNDLE_ID}) — approve it, then return here.")
    try:
        return int(subprocess.run([binary, "permissions", "grant"], env=_child_env(), stdin=subprocess.DEVNULL, check=False).returncode)
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return 130
    except Exception as exc:  # pragma: no cover - defensive
        print(f"cua-driver permissions grant failed: {exc}", file=sys.stderr)
        return 2
