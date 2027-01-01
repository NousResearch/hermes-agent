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
import time
from contextlib import suppress
from typing import Any, Dict, Optional

from hermes_cli._subprocess_compat import windows_hide_flags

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

def _ensure_pinned_daemon(binary: str) -> bool:
    """Start the shared daemon from the pinned CuaDriver.app before a driver verb that proxies to it (macOS only;
    see ``ensure_standard_daemon_from_pinned_app``, which never raises: a failure leaves the driver's own fallback)."""
    from tools.computer_use.cua_backend_daemon import ensure_standard_daemon_from_pinned_app  # health: allow PLC0415 -- cua_backend_daemon imports CUA_DRIVER_BUNDLE_ID from this module
    return ensure_standard_daemon_from_pinned_app(binary)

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
    """Read grants from the running daemon or the bundled app, never the calling shell."""
    from tools.computer_use import cua_backend_daemon as daemon  # health: allow PLC0415 -- imports CUA_DRIVER_BUNDLE_ID here

    try:
        # An older host could ignore --status-only and request grants. Its public CLI
        # could also open a different CuaDriver.app from /Applications.
        version = (out["version"] or "").removeprefix("cua-driver ")
        app, socket = daemon.diagnostic_target(binary)
        if (app or socket) and version not in daemon.PERMISSIONS_HOST_VALIDATED_VERSIONS:
            out["error"] = ("CuaDriver.app version is unknown or unverified for read-only permission checks. "
                            "Run `hermes computer-use install` to restore the pinned driver.")
            return
        if app:
            data = daemon.run_bundled_permission_host(app, status_only=True, timeout=10)
            source = data.get("source") if data else None
            if not isinstance(source, dict) or source.get("attribution") != "driver-daemon":
                out["error"] = "CuaDriver.app did not report its own permission status"
                return
        else:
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
        if missing := [key for key in TCC_FIELDS if out[key] is None]:
            out["error"] = "cua-driver permissions status did not report a boolean for " + ", ".join(missing)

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
                           "checks": [], "source": None, "error": None, **{k: None for k in _BOOLS}}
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
        version = _run(binary, "--version", timeout=5)
        if version.returncode == 0:
            out["version"] = (version.stdout or "").strip() or None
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
    started = _ensure_pinned_daemon(binary)
    from tools.computer_use import cua_backend_daemon  # health: allow PLC0415 -- cua_backend_daemon imports CUA_DRIVER_BUNDLE_ID from this module
    try:
        host_app = cua_backend_daemon.bundled_permission_host_app(binary)
    except RuntimeError as exc:
        print(f"cua-driver permissions grant: {exc}", file=sys.stderr)
        return 1
    if host_app:  # `permissions grant` would open /Applications/CuaDriver.app, which is not there (#167160)
        return _grant_via_bundled_host(binary, host_app, cua_backend_daemon, daemon_already_running=not started)
    try:
        return int(subprocess.run([binary, "permissions", "grant"], env=_child_env(), stdin=subprocess.DEVNULL, check=False).returncode)
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return 130
    except Exception as exc:  # pragma: no cover - defensive
        print(f"cua-driver permissions grant failed: {exc}", file=sys.stderr)
        return 2


def _granted(status: Optional[dict[str, Any]], *fields: str) -> bool:
    return isinstance(status, dict) and all(status.get(f) is True for f in fields)


def _grant_is_ready(status: Optional[dict[str, Any]]) -> bool:
    """cua-driver's own verdict on a finished grant (cli.rs ``permission_grant_is_ready``, 0.52.0 through 0.82.1):
    all three booleans, a verification object, and no verification-error key at all."""
    return (_granted(status, "accessibility", "screen_recording", "screen_recording_capturable")
            and isinstance(status, dict) and "direct_capture_verification_error" not in status
            and isinstance(status.get("direct_capture_verification"), dict))


def _grant_via_bundled_host(binary: str, app_path: str, daemon_mod: Any, *, daemon_already_running: bool,
                            wait_s: float = 180.0) -> int:
    """``cua-driver permissions grant`` with the pinned bundle as the permission host (macOS with no
    ``/Applications/CuaDriver.app``, which the CLI always opens). Same order as the CLI (cli.rs
    ``run_permissions_grant``): one host request (Accessibility first), then poll ``permissions status``; once
    Accessibility is on, ask for Screen Recording once, unless a daemon started just now runs its own guide;
    then a test screenshot through the host, judged by ``permission_grant_is_ready``. 0 when ready."""
    status = daemon_mod.run_bundled_permission_host(app_path)
    asked_screen_recording = _granted(status, "accessibility") or not daemon_already_running
    deadline = time.monotonic() + wait_s
    while True:
        polled = None
        with suppress(Exception):  # poll first: the daemon reports grants the request above just produced
            polled = _json_out(binary, "permissions", "status", "--json", timeout=10)
        if isinstance(polled, dict):
            status = polled
            if _granted(polled, "accessibility", "screen_recording"):
                break  # only a successful poll ends the wait early, as in cli.rs; a failed one keeps polling
        if _granted(status, "accessibility") and not asked_screen_recording:
            asked_screen_recording = True
            print("Accessibility is on. Next: Screen Recording.")
            daemon_mod.run_bundled_permission_host(app_path)
        if time.monotonic() >= deadline:
            missing = [label for field, label in (("accessibility", "Accessibility"), ("screen_recording", "Screen Recording"))
                       if not _granted(status, field)]
            print(f"\nStill off after {wait_s:.0f} s: {' and '.join(missing)}. Turn on CuaDriver in System Settings "
                  f"→ Privacy & Security (click + and choose {app_path} if it is not listed), then run "
                  "`hermes computer-use permissions grant` again.")
            return 1
        time.sleep(2)
    print("\nAccessibility and Screen Recording are on. Taking a test screenshot (macOS may ask whether CuaDriver "
          "can take screenshots without a picker each time: click Allow)…")
    verified = daemon_mod.run_bundled_permission_host(app_path, probe_direct_capture=True)
    if not _grant_is_ready(verified):
        print("The final permission check failed (Accessibility, Screen Recording and a verified test screenshot "
              "are all required); run `hermes computer-use doctor` for details.", file=sys.stderr)
        return 1
    print("Computer use is ready.")
    return 0
