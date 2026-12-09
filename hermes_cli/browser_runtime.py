"""Read-only full-Chromium selection shared by browser launchers.

Nothing here installs, downloads or starts anything: a caller that may provision (the launcher's
one-shot ``pm.ensure("chromium")``) does so itself and then asks again.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pm

# Written by the Docker image build with the pm Chromium binary it staged. The binary's path differs
# per architecture, so the build resolves it
# once; it also survives a volume over the runtime dir that hides pm's facts.
BAKED_EXECUTABLE_FILE = Path("/etc/hermes/chromium-executable-path")

# Distribution command names for a system Chromium, used only where pm builds none for this target
# (Termux: `pkg install chromium` from x11-repo).
_SYSTEM_CHROMIUM_COMMANDS = ("chromium", "chromium-browser")

# Windows Smart App Control policy state (HKLM\...\CI\Policy\VerifiedAndReputablePolicyState):
# 0 = Off, 1 = Enforced, 2 = Evaluation. Only Enforced blocks unsigned binaries such as PM's
# first-use Chrome for Testing archive outside the signed MSIX package.
_WINDOWS_CI_POLICY_KEY = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
_WINDOWS_SAC_VALUE = "VerifiedAndReputablePolicyState"
_WINDOWS_SAC_ENFORCED = 1

# Signed Windows Chromium-family browsers tried when Windows Application Control blocks unsigned
# Chrome for Testing. Google Chrome first when installed; Microsoft Edge ships pre-installed and
# Microsoft-signed on Windows 11.
_WINDOWS_SIGNED_BROWSERS = ("chrome", "edge", "brave")


def _configured_executable() -> str | None:
    """``browser.executable_path`` from the active profile's config (managed overlay applied)."""
    from hermes_cli.config import cfg_get, load_config_readonly

    value = cfg_get(load_config_readonly(), "browser", "executable_path", default="")
    value = os.path.expanduser(value.strip()) if isinstance(value, str) else ""
    return value or None


def _pm_executable() -> str | None:
    installed = pm.installed_package("chromium")
    return str(installed.binary) if installed and installed.binary is not None else None


def _baked_executable() -> str | None:
    try:
        value = BAKED_EXECUTABLE_FILE.read_text(encoding="utf-8-sig").strip()
    except OSError:  # not a Hermes Docker image: nothing baked
        return None
    return value if value and os.path.isfile(value) else None


def _pm_has_no_chromium() -> bool:
    """pm publishes no Chromium for this target (Termux/Android, musl)."""
    return pm.get_package("chromium").missing_reason(pm.current_target()) is not None


def _system_executable() -> str | None:
    from hermes_platform.resolver import locate_command

    for name in _SYSTEM_CHROMIUM_COMMANDS:
        found = locate_command(name).command
        if found:
            return found[0]
    return None


def windows_smart_app_control_enforced() -> bool:
    """True on Windows when Smart App Control is enforced (blocks unsigned Chrome for Testing)."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WINDOWS_CI_POLICY_KEY, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, _WINDOWS_SAC_VALUE)
    except OSError:
        return False
    return value == _WINDOWS_SAC_ENFORCED


def windows_system_chromium_candidates() -> list[str]:
    """Installed Windows Chromium-family executables (Chrome, Edge, Brave), deduped in preference order."""
    from hermes_cli.browser_connect import chromium_executable as find_installed_browser

    found: list[str] = []
    seen: set[str] = set()
    for key in _WINDOWS_SIGNED_BROWSERS:
        exe = find_installed_browser(key, system="Windows")
        if not exe:
            continue
        norm = os.path.normcase(os.path.normpath(exe))
        if norm not in seen:
            seen.add(norm)
            found.append(exe)
    return found


def chromium_executable(*, allow_override: bool = True) -> str | None:
    """The full Chromium a browser launcher should run, or ``None`` when none is available.

    Order: ``browser.executable_path`` (skipped with ``allow_override=False``, for callers that need
    pm's own build) -> installed signed Windows browser when Smart App Control is enforced ->
    pm's installed ``chromium`` -> the Docker image's baked path -> a system ``chromium`` /
    ``chromium-browser`` on PATH, only on targets pm builds no Chromium for (Termux).
    """
    if allow_override and (override := _configured_executable()):
        return override
    if windows_smart_app_control_enforced():
        if candidates := windows_system_chromium_candidates():
            return candidates[0]
    if found := _pm_executable() or _baked_executable():
        return found
    return _system_executable() if _pm_has_no_chromium() else None


def chromium_missing_hint() -> str:
    """One actionable line for "no Chromium" on this machine. Never suggests npm."""
    from hermes_platform.host.runtime import is_termux

    if pinned := _configured_executable():  # the pin wins over every other source, so name it
        return (f"browser.executable_path is set to {pinned}, which is not a browser on this machine: fix the "
                "path, or clear it to use Hermes's Chromium.")
    if is_termux():
        return ("No Chromium found: pm builds none for Termux. Install one with "
                "`pkg install x11-repo && pkg install chromium`, or set browser.executable_path.")
    if BAKED_EXECUTABLE_FILE.exists():
        return ("The image's Chromium is missing: pull the current Hermes image and recreate the "
                "container (a volume mounted over the image's tool store hides it).")
    if windows_smart_app_control_enforced():
        return ("Windows Smart App Control is enforced and blocks unsigned Chrome for Testing, and no "
                "signed system browser (Chrome, Edge, or Brave) was found. Install Microsoft Edge or "
                "Google Chrome, or set browser.executable_path to a signed browser.")
    if _pm_has_no_chromium():
        return ("No Chromium found: pm builds none for this platform. Install your distribution's "
                "chromium package, or set browser.executable_path.")
    return "Chromium is not installed: run `hermes pm install chromium`."
