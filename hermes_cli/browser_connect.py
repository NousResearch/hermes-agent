"""Shared helpers for attaching Hermes to a local Chromium-family CDP port.

Resolves the default Chromium browser + real profile dir, snapshots that profile for the
``browser.use_real_profile`` consent path, and discovers/launches a debug browser on a
loopback CDP port (dual-stack: IPv4 first, then IPv6).
"""

from __future__ import annotations

import contextlib
import json
import logging
import ntpath
import os
import platform
import posixpath
import re
import shlex
import shutil
import socket
import sqlite3
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agent.deadline import poll_until
from agent.proxy_bypass import is_loopback_host
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

DEFAULT_BROWSER_CDP_PORT = 9222
DEFAULT_BROWSER_CDP_URL = f"http://127.0.0.1:{DEFAULT_BROWSER_CDP_PORT}"


@dataclass(frozen=True)
class _Browser:
    """Per-browser install/profile locations for one Chromium-family product."""
    key: str
    label: str                            # human name for pickers (`hermes doctor`, desktop)
    mac_app: str
    mac_support: tuple[str, ...]          # under ~/Library/Application Support
    win_bins: tuple[str, ...]             # shutil.which names on Windows
    win_install: tuple[tuple[str, ...], ...]  # under Program Files / LOCALAPPDATA
    win_profile: tuple[str, ...]          # under LOCALAPPDATA
    linux_bins: tuple[str, ...]           # shutil.which names on Linux
    linux_paths: tuple[str, ...]          # known absolute install paths
    linux_config: str                     # under $XDG_CONFIG_HOME
    # PATH names tried by chromium_executable() when they differ from linux_bins
    # (channel/alias binaries are launch candidates only).
    linux_exec: tuple[str, ...] | None = None


# Launch-candidate order (chrome, chromium, brave, brave-origin, edge) is the tuple
# order. ``brave-origin`` is Brave's standalone paid build: same Chromium core but a
# fully distinct install identity (Brave-Origin product path, ``BraveOHTML`` ProgId,
# ``com.brave.Browser.origin`` bundle id) that installs side-by-side with Brave. Its
# profile is NOT under Brave-Browser and must never be conflated with the ``brave``
# key — a "brave" lookup resolving to the Origin binary drives the wrong profile.
# Positional layout per entry: key, label, mac_app / mac_support, win_bins / win_install /
# win_profile / linux_bins / linux_paths / linux_config [, linux_exec].
_BROWSERS = (
    _Browser(
        "chrome", "Google Chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ("Google", "Chrome"), ("chrome.exe", "chrome"),
        (("Google", "Chrome", "Application", "chrome.exe"),),
        ("Google", "Chrome", "User Data"),
        ("google-chrome", "google-chrome-stable"),
        ("/opt/google/chrome/chrome", "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable"),
        "google-chrome"),
    _Browser(
        "chromium", "Chromium", "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ("Chromium",), ("chromium.exe", "chromium"),
        (("Chromium", "Application", "chrome.exe"), ("Chromium", "Application", "chromium.exe")),
        ("Chromium", "User Data"),
        ("chromium-browser", "chromium"),
        ("/usr/bin/chromium-browser", "/usr/bin/chromium"),
        "chromium"),
    _Browser(
        "brave", "Brave", "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        ("BraveSoftware", "Brave-Browser"), ("brave.exe", "brave"),
        (("BraveSoftware", "Brave-Browser", "Application", "brave.exe"),),
        ("BraveSoftware", "Brave-Browser", "User Data"),
        ("brave-browser", "brave-browser-stable", "brave"),
        ("/usr/bin/brave-browser", "/usr/bin/brave-browser-stable", "/usr/bin/brave",
         "/snap/bin/brave", "/opt/brave.com/brave/brave-browser", "/opt/brave.com/brave/brave",
         "/opt/brave-bin/brave"),
        "BraveSoftware/Brave-Browser"),
    _Browser(
        "brave-origin", "Brave Origin", "/Applications/Brave Origin.app/Contents/MacOS/Brave Origin",
        ("BraveSoftware", "Brave-Origin"), ("brave-origin.exe", "brave-origin"),
        (("BraveSoftware", "Brave-Origin", "Application", "brave.exe"),
         ("BraveSoftware", "Brave-Origin", "Application", "brave-origin.exe")),
        ("BraveSoftware", "Brave-Origin", "User Data"),
        ("brave-origin", "brave-origin-nightly"),
        ("/usr/bin/brave-origin", "/opt/brave.com/brave-origin/brave-origin",
         "/opt/brave.com/brave-origin-nightly/brave-origin"),
        "BraveSoftware/Brave-Origin", linux_exec=("brave-origin",)),
    _Browser(
        "edge", "Microsoft Edge", "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ("Microsoft Edge",), ("msedge.exe", "msedge"),
        (("Microsoft", "Edge", "Application", "msedge.exe"),),
        ("Microsoft", "Edge", "User Data"),
        ("microsoft-edge", "microsoft-edge-stable", "msedge"),
        ("/usr/bin/microsoft-edge", "/usr/bin/microsoft-edge-stable",
         "/opt/microsoft/msedge/microsoft-edge", "/opt/microsoft/msedge/msedge"),
        "microsoft-edge", linux_exec=("microsoft-edge", "microsoft-edge-stable")),
)
_BROWSER_BY_KEY = {b.key: b for b in _BROWSERS}


# --- Default-Chromium resolution (``browser.use_real_profile``) ------------------------
# Only Chromium-family browsers are supported; a non-Chromium default (Firefox, Safari)
# resolves to None and the caller fails closed. Each platform table is a STABLE map plus a
# CHANNEL list: Beta/Dev/Canary are recognized but unsupported (their profiles live in dirs
# the tables don't carry) and are matched FIRST so they fail closed instead of being
# swallowed into the stable family — driving the wrong profile is a wrong-principal bug
# (#95549 invariant).

# Windows UserChoice ProgId prefixes → key. Case-insensitive PREFIX match so
# version suffixes (``ChromeHTML.X``) still resolve.
_WINDOWS_PROGID_MAP = (
    ("chromehtml", "chrome"), ("msedgehtm", "edge"),
    ("braveohtml", "brave-origin"),  # Brave Origin stable (brave-core install_static)
    ("bravehtml", "brave"), ("chromiumhtm", "chromium"))

# ``ChromeBHTML`` = Beta, ``ChromeDHTML`` = Dev, ``ChromeSSHTML`` = Canary (SxS);
# ``MSEdge[BDC]HTML`` = Edge channels; Brave Origin Beta=BraveOBHTML, Dev=BraveODHTML,
# Nightly/SxS=BraveOSHTM (no trailing L — 10-char cap).
_WINDOWS_CHANNEL_PROGIDS = (
    "chromebhtml", "chromedhtml", "chromesshtml", "chromecanaryhtml",
    "msedgebhtml", "msedgedhtml", "msedgechtml",
    "bravebetahtml", "bravenightlyhtml",
    "braveobhtml", "braveodhtml", "braveoshtm")

# Linux xdg default-web-browser .desktop name fragments → key (SUBSTRING match),
# including Flatpak application ids (``com.google.Chrome.desktop``).
_LINUX_DESKTOP_MAP = (
    ("google-chrome", "chrome"), ("com.google.chrome", "chrome"), ("chromium", "chromium"),
    # ORDER MATTERS: ``brave-origin.desktop`` contains the bare ``brave`` fragment,
    # so the substring scan must hit the Origin entry first (#95549).
    ("brave-origin", "brave-origin"), ("brave", "brave"),
    ("microsoft-edge", "edge"), ("com.microsoft.edge", "edge"), ("msedge", "edge"))

_LINUX_CHANNEL_FRAGMENTS = (
    "google-chrome-beta", "google-chrome-unstable", "google-chrome-canary",
    "com.google.chrome.beta", "com.google.chrome.dev", "com.google.chrome.canary",
    "microsoft-edge-beta", "microsoft-edge-dev", "microsoft-edge-canary",
    "brave-browser-beta", "brave-browser-nightly", "brave-browser-dev",
    "brave-origin-beta", "brave-origin-nightly", "brave-origin-dev")

# Where sandboxed Linux packages keep the profile instead of $XDG_CONFIG_HOME.
_LINUX_FLATPAK_IDS = {"chrome": "com.google.Chrome", "chromium": "org.chromium.Chromium",
                      "brave": "com.brave.Browser", "edge": "com.microsoft.Edge"}
_LINUX_SNAP_PROFILE_PARTS = {
    "chromium": ("snap", "chromium", "common", "chromium"),
    "brave": ("snap", "brave", "current", ".config", "BraveSoftware", "Brave-Browser")}

# macOS LaunchServices bundle-id → key. EXACT match (not prefix): ``com.google.chrome.beta``
# must not be read as ``com.google.chrome``, nor ``com.brave.browser.origin`` (Homebrew
# cask id for Brave Origin) as plain ``com.brave.browser``.
_DARWIN_BUNDLE_MAP = (
    ("com.google.chrome", "chrome"), ("com.microsoft.edgemac", "edge"),
    ("com.brave.browser", "brave"), ("com.brave.browser.origin", "brave-origin"),
    ("org.chromium.chromium", "chromium"))

_DARWIN_CHANNEL_BUNDLES = (
    "com.google.chrome.beta", "com.google.chrome.dev", "com.google.chrome.canary",
    "com.microsoft.edgemac.beta", "com.microsoft.edgemac.dev", "com.microsoft.edgemac.canary",
    "com.brave.browser.beta", "com.brave.browser.nightly",
    "com.brave.browser.origin.beta", "com.brave.browser.origin.dev",
    "com.brave.browser.origin.nightly")

# Sentinel for a recognized-but-unsupported Chromium CHANNEL default. Distinct from
# None (non-Chromium) so the caller can give a channel-specific message.
UNSUPPORTED_CHANNEL = "__unsupported_channel__"


def real_profile_data_dir(browser: str, system: str | None = None) -> str | None:
    """Default user-data-dir for ``browser`` on ``system`` (None if unknown). Linux tries native
    ($XDG_CONFIG_HOME), snap and Flatpak — first existing wins, else native so the caller's
    error names it. Darwin/Windows paths are not stat'ed."""
    b = _BROWSER_BY_KEY.get(browser)
    if b is None:
        return None
    system = system or platform.system()
    home = os.path.expanduser("~")
    if system == "Darwin":
        return posixpath.join(home, "Library", "Application Support", *b.mac_support)
    if system == "Windows":
        local = os.environ.get("LOCALAPPDATA") or ntpath.join(home, "AppData", "Local")
        return ntpath.join(local, *b.win_profile)
    config = os.environ.get("XDG_CONFIG_HOME") or posixpath.join(home, ".config")
    linux_parts = b.linux_config.split("/")
    candidates = [posixpath.join(config, *linux_parts)]
    if browser in _LINUX_SNAP_PROFILE_PARTS:
        candidates.append(posixpath.join(home, *_LINUX_SNAP_PROFILE_PARTS[browser]))
    if browser in _LINUX_FLATPAK_IDS:
        candidates.append(posixpath.join(home, ".var", "app", _LINUX_FLATPAK_IDS[browser], "config",
                                         *linux_parts))
    return next((c for c in candidates if os.path.isdir(c)), candidates[0])


def _first_present(paths) -> str | None:
    return next((p for p in paths if p and os.path.isfile(p)), None)


def chromium_executable(browser: str, system: str | None = None) -> str | None:
    """Return the first present executable for a Chromium ``browser``."""
    b = _BROWSER_BY_KEY.get(browser)
    if b is None:
        return None
    system = system or platform.system()
    if system == "Darwin":
        return _first_present((b.mac_app,))
    if system == "Windows":
        bases = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))]
        return _first_present(os.path.join(base, *parts) for base in bases for parts in b.win_install)
    # Linux: PATH lookup first, then the known absolute install paths.
    found = next(filter(None, map(shutil.which, b.linux_exec or b.linux_bins)), None)
    return found or _first_present(b.linux_paths)


def _classify_default(value: str, channels, table, match) -> str | None:
    """Map an OS default-browser identifier to a canonical key. Channels are checked FIRST: a
    Beta/Dev/Canary id must fail closed (UNSUPPORTED_CHANNEL), never match the stable profile."""
    if any(match(value, chan) for chan in channels):
        return UNSUPPORTED_CHANNEL
    return next((browser for frag, browser in table if match(value, frag)), None)


_WINDOWS_HTTPS_ASSOC = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https"


def _windows_shell_progid(scheme: str) -> str | None:
    """Effective ProgId for a URL scheme as the Windows Shell resolves it."""
    try:
        import ctypes
        from ctypes import wintypes

        query = ctypes.WinDLL("shlwapi", use_last_error=True).AssocQueryStringW
        query.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
                          wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        query.restype = ctypes.c_long
        buf = ctypes.create_unicode_buffer(256)
        size = wintypes.DWORD(len(buf))
        # 20 = ASSOCSTR_PROGID. ASSOCSTR_EXECUTABLE can fail (0x80070483) on 25H2.
        if query(0, 20, scheme, None, buf, ctypes.byref(size)) != 0:
            return None
        return buf.value or None
    except (AttributeError, OSError):  # non-Windows host
        return None


def _windows_registry_progid() -> str | None:
    """Registry fallback. Windows 11 25H2 Settings writes only ``UserChoiceLatest\\ProgId``;
    the legacy ``UserChoice`` key can be stale, missing, or present without a value."""
    try:
        import winreg  # type: ignore
    except ImportError:
        return None
    for sub in (r"UserChoiceLatest\ProgId", "UserChoice"):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"{_WINDOWS_HTTPS_ASSOC}\{sub}") as key:
                prog_id, _ = winreg.QueryValueEx(key, "ProgId")
        except OSError:
            continue
        if prog_id:
            return str(prog_id)
    return None


def _detect_default_windows() -> str | None:
    prog_id = _windows_shell_progid("https") or _windows_registry_progid()
    if not prog_id:
        return None
    return _classify_default(prog_id.lower(), _WINDOWS_CHANNEL_PROGIDS,
                             _WINDOWS_PROGID_MAP, str.startswith)


def _run_stdout(argv: list[str]) -> str | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=5, check=False).stdout
    except Exception:
        return None


def _launchservices_https_handler(dump: str) -> str | None:
    """Bundle id registered for ``https`` in ``defaults read … LSHandlers`` output (an array of
    ``{ … }`` dicts). Only the ``LSHandlerURLScheme = https`` entry counts — a browser
    registered for another scheme or a file type must not be mistaken for the default."""
    entries: list[str] = []
    depth, buf = 0, []
    for ch in dump:
        depth += (ch == "{") - (ch == "}")
        if ch == "{" and depth == 1:
            buf = []
        elif ch == "}" and depth == 0:
            entries.append("".join(buf))
        elif depth >= 1:
            buf.append(ch)
    for entry in entries:
        low = entry.lower()
        if not re.search(r'lshandlerurlscheme\s*=\s*"?https"?\s*;', low):
            continue
        # Strip the nested LSHandlerPreferredVersions block first: on macOS 26 it carries
        # a VERSION NUMBER (LSHandlerRoleAll = "7559.97";), not the "-" placeholder older
        # releases used, and the role regex below would return it instead of the bundle id.
        # Left in, the role regex below would match that version before the real bundle id sitting at the
        # entry's own level and return "7559.97" — which maps to no browser, so detection fails on a machine
        # whose default IS Chrome (PR #95620 review).
        low = re.sub(r"lshandlerpreferredversions\s*=\s*\{[^}]*\}\s*;", "", low)
        # The real bundle id is the first non-"-" role value at this level.
        roles = re.findall(r'lshandlerrole(?:all|viewer)\s*=\s*"?([a-z0-9.\-]+)"?\s*;', low)
        return next((role for role in roles if role != "-"), None)
    return None


def _detect_default_darwin() -> str | None:
    out = _run_stdout(["defaults", "read",
                       "com.apple.LaunchServices/com.apple.launchservices.secure", "LSHandlers"])
    bundle = _launchservices_https_handler(out) if out is not None else None
    if not bundle:
        return None
    # Exact match. A non-Chromium https handler (Safari, Firefox, Arc, …) or an unknown
    # channel bundle fails closed: no "first installed Chromium wins" fallback.
    return _classify_default(bundle.lower(), _DARWIN_CHANNEL_BUNDLES, _DARWIN_BUNDLE_MAP, str.__eq__)


def _detect_default_linux() -> str | None:
    out = (_run_stdout(["xdg-settings", "get", "default-web-browser"]) or "").strip().lower()
    # Substring match; channels first because ``google-chrome-beta.desktop`` contains
    # the stable ``google-chrome`` fragment.
    return _classify_default(out, _LINUX_CHANNEL_FRAGMENTS, _LINUX_DESKTOP_MAP, str.__contains__)


def detect_default_chromium(system: str | None = None) -> str | None:
    """Return the canonical key of the default Chromium browser, or None."""
    detect = {"Windows": _detect_default_windows, "Darwin": _detect_default_darwin}
    return detect.get(system or platform.system(), _detect_default_linux)()


# Detection shells out (xdg-settings, `defaults read`), and /api/status asks on every poll; the
# default browser of a machine changes rarely, so one answer serves a few minutes. The profile dir
# is stat'ed on every call: launching the browser once creates it, and that should show at once.
_REAL_PROFILE_AVAILABLE_TTL_S = 300.0
_real_profile_available_cache: tuple[float, str | None] | None = None

# Why ``browser.use_real_profile`` cannot work on this machine: no supported, installed stable
# Chromium is the default browser (a headless host, a Hermes Cloud agent), or it is but has never
# been launched, so there is no profile directory to snapshot yet.
RealProfileBlocker = Literal["no_default_browser", "no_profile", "engine"]

ENGINE_CONFLICT = ("browser.engine is set to 'lightpanda', which cannot load a real Chromium profile. "
                   "Set browser.engine to 'auto' to use real-profile browsing")


def _installed_default_chromium() -> str | None:
    """The default browser's key when it is a supported stable Chromium whose binary is installed."""
    global _real_profile_available_cache
    now = time.monotonic()
    if _real_profile_available_cache and now - _real_profile_available_cache[0] < _REAL_PROFILE_AVAILABLE_TTL_S:
        return _real_profile_available_cache[1]
    browser = detect_default_chromium()
    installed = browser if browser not in (None, UNSUPPORTED_CHANNEL) and chromium_executable(browser) else None
    _real_profile_available_cache = (now, installed)
    return installed


def real_profile_blocker() -> RealProfileBlocker | None:
    """None when ``browser.use_real_profile`` can work on this machine, else why it cannot: the same
    preconditions ``snapshot_real_profile`` fails on later, checked before the user turns it on."""
    try:
        browser = real_profile_choice()[0]
    except RealProfileSettingsUnreadable:
        return None  # says nothing about this machine; a launch reports it
    if browser is None:
        browser = _installed_default_chromium()
    elif chromium_executable(browser) is None:
        browser = None
    if browser is None:
        return "no_default_browser"
    if not _readable_dir(real_profile_data_dir(browser)):
        return "no_profile"
    from browser.lightpanda import using_lightpanda_engine
    return "engine" if using_lightpanda_engine() else None


# --- Which browser does real-profile browsing drive? ------------------------------------
# ONE resolver, so the launch path, `hermes browser close-profile` and the desktop picker
# can never disagree about the principal. Precedence: an explicit ``browser.real_profile_browser``
# override, else the OS default. Every rung fails closed with a fixable message rather than
# falling through to another browser's profile (#95549 wrong-principal invariant).

def real_profile_browser_keys() -> tuple[str, ...]:
    """Canonical keys real-profile browsing supports, in picker order."""
    return tuple(b.key for b in _BROWSERS)


def browser_label(browser: str) -> str:
    """Human-readable product name for ``browser`` (falls back to the key)."""
    b = _BROWSER_BY_KEY.get(browser)
    return b.label if b else browser


# The user's ``(browser, profile)`` settings, each None when it follows the system / last-used one.
RealProfileChoice = tuple[str | None, str | None]


class RealProfileSettingsUnreadable(RuntimeError):
    """The saved choice is unknown. That is not "no choice": following the defaults could browse as someone else."""


class RealProfileSettingsChanged(RealProfileSettingsUnreadable):
    """They were saved while a call was using them. No browser failed, so none may stand in: the call is retried."""

    def __init__(self) -> None:
        super().__init__("the browser settings changed just now. Retry.")


def real_profile_choice() -> RealProfileChoice:
    """``browser.real_profile_browser`` and ``browser.real_profile_pin`` from ONE read of the config: Settings saves
    both together, and half of each save would name a profile nobody picked. Callers read it once and pass it on.
    Raises ``RealProfileSettingsUnreadable`` when the config can't be read."""
    return real_profile_choice_in(real_profile_settings())


def real_profile_choice_in(section: dict) -> RealProfileChoice:
    browser, pin = (v.strip() if isinstance(v := section.get(key), str) else ""
                    for key in ("real_profile_browser", "real_profile_pin"))
    return browser.lower() or None, pin or None


def real_profile_settings() -> dict:
    """The ``browser:`` config section, or ``RealProfileSettingsUnreadable``."""
    from browser.session_cloud import browser_section
    try:
        return browser_section()
    except Exception as e:  # health: allow BLE001 -- whatever the loader raised, the choice is unknown; re-raised as that
        raise RealProfileSettingsUnreadable(
            "the browser settings in config.yaml could not be read, so the chosen profile is unknown. "
            "Retry, or fix the file.") from e


def confirmed_real_profile_settings() -> dict | None:
    """The ``browser:`` section as config.yaml itself says it now ({} for an empty one), None when that can't be read.
    Deleting copies goes by this: ordinary reads recover from a broken file, with nothing to go by as an empty config,
    and an earlier read may be out of date."""
    from hermes_cli.config_effective import load_user_config_effective
    try:
        section = load_user_config_effective(fail_closed=True).get("browser")
    except Exception as e:  # health: allow BLE001 -- whatever the loader raised, the file could not be read
        logger.debug("real-profile: config.yaml can't be confirmed: %s", type(e).__name__)
        return None
    if section is None:
        return {}
    return section if isinstance(section, dict) else None


def _readable_dir(path: str | None) -> bool:
    """``path`` is a directory this account can list (one left by an elevated browser run may not be)."""
    try:
        os.listdir(path or "")
    except OSError:
        return False
    return True


def resolve_real_profile_browser(system: str | None = None, *,
                                 choice: RealProfileChoice | None = None) -> tuple[str | None, str | None]:
    """``(browser_key, error)`` for real-profile browsing, from ``choice`` (default: the saved settings).

    An explicit ``browser.real_profile_browser`` pin wins over the OS default so a Hermes
    profile can drive Brave while the machine defaults to Chrome (and two profiles on one
    machine can drive different browsers). An unknown key, or a pinned browser missing
    either half of what a launch needs — its profile directory (to snapshot) or its binary
    (to run the copy) — FAILS CLOSED. Silently falling back to the OS default would browse
    as a different identity than the one the user picked, which is exactly the
    wrong-principal bug the pin exists to prevent. Unset: the OS default, whose own
    non-Chromium / pre-release-channel outcomes the caller reports.
    """
    try:
        override = (real_profile_choice() if choice is None else choice)[0]
    except RealProfileSettingsUnreadable as e:
        return None, str(e)
    if override is None:
        return detect_default_chromium(system), None
    if override not in _BROWSER_BY_KEY:
        return None, (
            f"browser.real_profile_browser is set to '{override}', which is not a supported "
            f"Chromium browser. Use one of: {', '.join(real_profile_browser_keys())} — or clear "
            "it to follow your system default browser.")
    src = real_profile_data_dir(override, system)
    if not src or not os.path.isdir(src):
        return None, (
            f"browser.real_profile_browser is set to '{override}' but no profile directory was "
            f"found for it ({src!r}). Launch {browser_label(override)} at least once, pick a "
            "different browser, or clear the setting to follow your system default.")
    # A leftover profile dir from an uninstalled browser would pass the check above and
    # then die at launch ("binary could not be found"); catch it where it is fixable.
    if chromium_executable(override, system) is None:
        return None, (
            f"browser.real_profile_browser is set to '{override}' but {browser_label(override)} "
            "is not installed on this machine. Install it, pick a different browser, or clear "
            "the setting to follow your system default.")
    return override, None


def list_profiles_in_data_dir(src: str | None) -> list[dict]:
    """Profile directories inside a Chromium user-data-dir, sorted by directory name.

    Each row is ``{"directory", "name", "last_used"}``: ``directory`` is what
    ``browser.real_profile_pin`` takes ("Default", "Profile 2"), ``name`` the display name
    from ``Local State`` → ``profile.info_cache`` (falling back to the directory name), and
    ``last_used`` marks the one an unpinned snapshot would copy. Read-only: nothing is
    copied, launched, or written. Missing/unreadable ``Local State`` still yields the dirs
    that exist on disk, so the picker degrades to bare directory names instead of empty.
    """
    src = src or ""
    try:
        entries = sorted(os.listdir(src))
    except OSError:
        return []
    try:
        with open(os.path.join(src, "Local State"), encoding="utf-8-sig", errors="replace") as fh:
            info_cache = ((json.load(fh).get("profile") or {}).get("info_cache")) or {}
    except (OSError, ValueError, AttributeError):
        info_cache = {}
    if not isinstance(info_cache, dict):
        info_cache = {}
    last_used = _read_last_used(src)
    rows = []
    for entry in entries:
        if entry != "Default" and not entry.startswith("Profile "):
            continue
        if not _readable_dir(os.path.join(src, entry)):  # a file, or one a launch could not copy either
            continue
        meta = info_cache.get(entry)
        name = meta.get("name") if isinstance(meta, dict) else None
        rows.append({
            "directory": entry,
            "name": str(name).strip() if isinstance(name, str) and str(name).strip() else entry,
            "last_used": entry == last_used})
    return rows


def list_real_profile_candidates(system: str | None = None) -> dict:
    """Everything a picker needs to choose a browser + profile, without touching credentials.

    Returns ``{"supported", "detected_default", "resolved_browser", "resolved_profile",
    "error", "browsers": [...]}`` where each browser row carries ``key``/``label``, whether it
    is ``installed`` (binary present) and ``has_profile`` (user-data-dir present and readable; an
    unreadable one is ``access_denied``), the
    ``data_dir``, and its ``profiles`` (see ``list_profiles_in_data_dir``). ``resolved_*``
    are what the next browser call uses (this process's running browser, else what a launch would), so
    the UI can name the identity instead of saying "your default browser". ``supported`` is False on a
    platform where real-profile browsing cannot work at all, and ``error`` carries the same fail-closed message the launch path
    would give (unknown pin, missing profile dir, non-Chromium default, pre-release channel).
    """
    from browser.lightpanda import using_lightpanda_engine
    from browser.session_real_profile import running_real_profile
    system = system or platform.system()
    detected = detect_default_chromium(system)
    choice: RealProfileChoice = (None, None)
    resolved: str | None = None
    try:
        choice = real_profile_choice()
        resolved, error = resolve_real_profile_browser(system, choice=choice)
        running = running_real_profile(choice)
    except RealProfileSettingsUnreadable as e:
        error, running = str(e), None
    if using_lightpanda_engine():  # every launch is refused, whatever is chosen or still running
        resolved, running, error = None, None, f"{ENGINE_CONFLICT}."
    if error is None:
        if resolved is None:
            error = (
                "Your default browser is not a supported Chromium browser. Pick one below, or "
                "set a Chromium browser (Chrome, Edge, Brave, Brave Origin, Chromium) as your "
                "system default.")
        elif resolved == UNSUPPORTED_CHANNEL:
            error = (
                "Your default browser is a pre-release Chromium channel (Beta / Dev / Canary), "
                "which real-profile browsing does not support. Pick a stable browser below.")
        elif chromium_executable(resolved, system) is None:  # uninstalled, but still the system default
            error = (
                f"Your default browser, {browser_label(resolved)}, is not installed on this machine. Install it, or "
                "pick a different browser.")
            resolved = None
    browsers = []
    for b in _BROWSERS:
        data_dir = real_profile_data_dir(b.key, system)
        exists = bool(data_dir and os.path.isdir(data_dir))
        has_profile = exists and _readable_dir(data_dir)
        browsers.append({
            "key": b.key,
            "label": b.label,
            "installed": chromium_executable(b.key, system) is not None,
            "has_profile": has_profile,
            "access_denied": exists and not has_profile,
            "is_system_default": b.key == detected,
            "data_dir": data_dir or "",
            "profiles": list_profiles_in_data_dir(data_dir) if has_profile else []})
    resolved_key = resolved if resolved in _BROWSER_BY_KEY else None
    resolved_profile = None
    if resolved_key:
        src = real_profile_data_dir(resolved_key, system)
        if src and os.path.isdir(src):
            profile, resolve_err = _resolve_source_profile(src, choice)
            resolved_profile = profile
            error = error or resolve_err
    if running is not None:
        # An unpinned browser stays on its profile while the user switches profile in their own browser. ``error``
        # stays too: the next launch fails on it, and the user can only fix what Settings shows.
        resolved_key, resolved_profile = running
    return {
        # Real-profile browsing drives a locally-installed Chromium, so it is a desktop-OS
        # capability: Linux, macOS and Windows all work; anything else has no browser to drive.
        "supported": system in ("Linux", "Darwin", "Windows"),
        "platform": system,
        "detected_default": detected if detected in _BROWSER_BY_KEY else None,
        "detected_unsupported_channel": detected == UNSUPPORTED_CHANNEL,
        "resolved_browser": resolved_key,
        "resolved_profile": resolved_profile,
        "pinned_browser": choice[0],
        "pinned_profile": choice[1],
        "error": error,
        "browsers": browsers}


# --- Real-profile SNAPSHOT launch -------------------------------------------------------
# Never drive the live default user-data-dir: Chromium ≥136 (Google builds) refuses remote
# debugging on it, and the user's running browser holds it (SingletonLock). Instead snapshot
# the real profile into ``~/.hermes/browser-profile/`` and launch the user's real binary on
# the copy — with NO mock-keychain/basic-store switches, so OS-keyring-encrypted cookies
# decrypt exactly as in the user's own browser.

# Excluded from the snapshot: caches/telemetry AND replay-prone state that hangs a fresh
# Chromium's renderer (extensions + service workers spin up on launch and wedge JS eval;
# IndexedDB/GPUCache add hundreds of MB). Only auth/login state is kept.
_SNAPSHOT_IGNORES = (
    "*Cache*",          # Cache, Code Cache, GPUCache, GrShaderCache, ShaderCache, GraphiteDawnCache, component_crx_cache, ...
    "Extensions",       # wallets/etc.: 100s of MB, and hang the renderer headless
    "Extension*",       # Extension State, Extension Rules, Extension Scripts
    "Local Extension Settings",
    "Service Worker",   # replays on launch → wedges the renderer
    "IndexedDB", "Crash Reports", "Crashpad", "BrowserMetrics*", "Snapshots",
    "OptimizationGuide*", "optimization_guide_model_store", "Safe Browsing", "SafetyTips",
    "OnDeviceHeadSuggestModel", "segmentation_platform", "Sync Data", "Shared Dictionary",
    "History*",         # large; not needed for auth
    "Favicons*",
    "Singleton*",       # live-instance symlinks; never valid in a copy
    "RunningChromeVersion", "SingletonSocket", "*.tmp",
    "*-journal",         # SQLite rollback journals — sidecars of the auth DBs,
    "*-wal",             # which are copied via online-backup; a stale sidecar
    "*-shm",             # next to a backed-up DB corrupts it.
    "BrowserMetrics-spare.pma",
)

# Auth-bearing files re-synced from the live profile on EVERY consented launch (the full
# tree is copied only when the snapshot doesn't exist yet). RELATIVE TO A PROFILE DIR; the
# caller mirrors them into the copy's ``Default``. No ``-journal``/``-wal`` sidecars: the
# DBs come via sqlite online-backup (committed state folded in); a stale journal corrupts.
_AUTH_REFRESH_PROFILE_FILES = (
    "Cookies", "Network/Cookies", "Login Data", "Login Data For Account", "Web Data", "Preferences")


def _own_copy_dir(browser: str, source_profile: str) -> Path:
    own_name = re.sub(r"[/\\]", "_", source_profile)  # a separator could lead out of the store
    return get_hermes_home() / "browser-profile" / f"{browser}@{own_name}"


def real_profile_copy_dir(browser: str, source_profile: str) -> str:
    """The Hermes-owned copy of ``browser``'s ``source_profile``. Named by the profile inside it, never by how it was
    chosen: pinning the last-used profile is no change, and no copy ever turns into another profile's.

    Hermes used to keep one dir per browser. While that one still holds ``source_profile`` it stays in use where it
    is, with the site data only it has: an older Hermes may still run on it, so it can be neither moved nor rebuilt.
    Raises OSError when a done marker can't be read: whose copy that is, is unknown."""
    own = _own_copy_dir(browser, source_profile)
    shared = own.parent / browser
    if _snapshot_source(str(own)) is None and _snapshot_source(str(shared)) == source_profile:
        return str(shared)
    return str(own)


def _read_last_used(src: str) -> str | None:
    """Profile dir the browser last used (``Local State`` → profile.last_used); ``Default`` when none is recorded or
    the recorded one is gone, None when the record can't be read. The signed-in session usually lives in the profile
    actually browsed (``Profile 6``), not Default."""
    try:
        with open(os.path.join(src, "Local State"), encoding="utf-8-sig", errors="replace") as fh:
            last = (json.load(fh).get("profile") or {}).get("last_used")
    except (FileNotFoundError, NotADirectoryError):
        return "Default"
    except (OSError, ValueError, AttributeError):
        return None
    return last if isinstance(last, str) and last and os.path.isdir(os.path.join(src, last)) else "Default"


def _last_used_profile(src: str) -> str:
    return _read_last_used(src) or "Default"


def _secure_snapshot(path: str, *, contents: bool = False) -> None:
    """Lock down a snapshot dir (or, with ``contents``, everything INSIDE it) as a secret store.
    It holds the user's Cookies / Login Data, so it gets the same owner-only perms (managed-mode /
    NixOS group-share carve-out, HERMES_UID/GID) as every Hermes secret dir — via ``_secure_dir``/
    ``_secure_file``, not a bespoke chmod. Contents matter too (#96729): ``copy2`` keeps Chrome's
    0644 and sqlite backups land umask-wide, so cookies were world-readable under the
    ``HERMES_HOME_MODE`` hatch. Best-effort; never blocks a launch."""
    try:
        from hermes_cli.config import _secure_dir, _secure_file
        if not contents:
            _secure_dir(path)
            return
        for root, dirs, files in os.walk(path):
            for d in dirs:
                _secure_dir(os.path.join(root, d))
            for f in files:
                _secure_file(os.path.join(root, f))
    except Exception as e:
        logger.debug("could not secure real-profile snapshot %s %s: %s",
                     "contents" if contents else "dir", path, e)


# Auth files that are SQLite databases: on Windows a running Chrome holds these with an
# exclusive lock, so a raw copy raises WinError 32 and a best-effort skip leaves the copy
# signed-out. They are copied via SQLite's online-backup API instead. Matched by basename.
_SQLITE_AUTH_DBS = frozenset({"Cookies", "Login Data", "Login Data For Account", "Web Data"})
# Budget for one auth DB's online backup. A running browser holds Login Data / Login Data For
# Account / Web Data with a hot write lock, so backup makes no progress and this deadline is
# what fails — the reason users see, so it is a named constant rather than a bare string.
_AUTH_BACKUP_DEADLINE_S = 5.0
_AUTH_DB_LOCKED = ("SQLite backup made no progress within five seconds — "
                   "a running browser holds a write lock on it")
# Session cookies keep the copy signed in. Login Data / Web Data are saved passwords and
# autofill, which a running Chrome on macOS/Linux holds with a write lock even when Cookies
# copy in milliseconds; failing the snapshot over them forced users to quit Chrome before
# every browser session. They get a short best-effort budget and are skipped when locked.
_SESSION_AUTH_DBS = frozenset({"Cookies"})
_OPTIONAL_AUTH_BACKUP_DEADLINE_S = 0.5


def _copy_auth_file(src_file: str, dst_file: str, *, deadline_s: float | None = None) -> str | None:
    """Copy auth state; returns None on success, else WHY the file could not be snapshotted.
    A DB that cannot be backed up consistently within the deadline is refused, never raw-copied."""
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    try:
        if os.path.basename(src_file) in _SQLITE_AUTH_DBS:
            deadline = time.monotonic() + (_AUTH_BACKUP_DEADLINE_S if deadline_s is None else deadline_s)
            last_remaining: list[int | None] = [None]

            def check_deadline(_status: int, remaining: int, total: int) -> None:
                # A held write lock makes every step fail with ``remaining`` unchanged; a
                # large DB on a slow disk keeps shrinking it. Only the former is "locked" —
                # the all-locked message tells the user to quit the browser.
                before = total if last_remaining[0] is None else last_remaining[0]
                last_remaining[0] = remaining
                if _status != sqlite3.SQLITE_DONE and time.monotonic() >= deadline:
                    if remaining < before:
                        raise TimeoutError(f"SQLite backup exceeded {_AUTH_BACKUP_DEADLINE_S:g}s "
                                           "while still making progress")
                    raise TimeoutError(_AUTH_DB_LOCKED)

            # SQLite must coordinate both ends: immutable ignores committed source WAL,
            # while replacing only the destination file can replay its abandoned WAL.
            # Connection busy timeouts do not bound backup's retry loop; its callback does.
            with contextlib.closing(sqlite3.connect(
                    Path(src_file).resolve().as_uri() + "?mode=ro", uri=True, timeout=0.0)) as source:
                with contextlib.closing(sqlite3.connect(dst_file, timeout=0.0)) as out:
                    source.backup(out, pages=256, progress=check_deadline, sleep=0.1)
        else:
            shutil.copy2(src_file, dst_file)
        return None
    except (OSError, sqlite3.Error) as e:
        # A raw DB copy can lose committed WAL or overwrite a locked destination.
        logger.debug("real-profile: could not copy %s: %s", src_file, e)
        return str(e) or type(e).__name__


def _mirror_profile_auth(src: str, dst: str, source_profile: str) -> dict[str, str]:
    """Mirror ``source_profile``'s auth files into the copy's ``Default`` (the launched browser opens it);
    returns ``{relative name: reason}`` for the session-cookie DBs that could NOT be copied ({} =
    the signed-in state is usable). Locked password/autofill DBs are logged and skipped."""
    failed: dict[str, str] = {}
    for rel in _AUTH_REFRESH_PROFILE_FILES:
        s = os.path.join(src, source_profile, rel)
        if not os.path.isfile(s):
            continue
        base = os.path.basename(rel)
        session_db = base in _SESSION_AUTH_DBS
        reason = _copy_auth_file(s, os.path.join(dst, "Default", rel),
                                 deadline_s=None if session_db else _OPTIONAL_AUTH_BACKUP_DEADLINE_S)
        if not reason or base not in _SQLITE_AUTH_DBS:
            continue
        if session_db:
            failed[rel] = reason
        else:
            why = "the running browser holds a write lock on it" if reason == _AUTH_DB_LOCKED else reason
            logger.info("real-profile snapshot: skipped %s (%s); session cookies still copied", rel, why)
    return failed


def _unavailable_auth_dbs_error(browser: str, failed: dict[str, str]) -> str:
    """Message naming WHICH session-cookie databases could not be snapshotted and WHY, so it never
    reads as "close the browser" when the real cause is an unreadable file (and vice versa)."""
    names = ", ".join(failed)
    if all(reason == _AUTH_DB_LOCKED for reason in failed.values()):
        return (f"{browser} is running and holds the profile's {names} with a write lock, so their "
                "SQLite backup made no progress within five seconds. Hermes does not fall back to a "
                "raw file copy (it could lose committed logins). Fully quit "
                f"{browser} (including any background instance) and retry, or turn "
                "browser.use_real_profile off.")
    details = "; ".join(f"{name}: {reason}" for name, reason in failed.items())
    return (f"could not read the '{browser}' profile's login data ({details}). "
            f"Close {browser} and retry, or turn browser.use_real_profile off.")


# --- Sensitive-domain exclusions for the real-profile snapshot ---------------------------
# After the snapshot copies the auth DBs, rows whose domain matches an exclusion are DELETED from
# the Hermes-owned copy before a browser launches on it; the user's real profile is never touched.
#   browser.real_profile_exclude_sensitive: opt in to the curated list below.
#   browser.real_profile_cookie_excludes: the user's own domains, always applied when non-empty.
# Matching is label-anchored: ``chase.com`` covers ``www.chase.com`` and Chromium's ``.chase.com``
# host_key form, never ``notchase.com``. Exclusions that can't be applied refuse the snapshot.

_SENSITIVE_COOKIE_DOMAINS: tuple[str, ...] = (
    # Banking / brokerage / payments
    "chase.com", "bankofamerica.com", "wellsfargo.com", "citi.com",
    "citibank.com", "capitalone.com", "usbank.com", "pnc.com", "truist.com",
    "schwab.com", "fidelity.com", "vanguard.com", "americanexpress.com",
    "discover.com", "paypal.com", "venmo.com", "wise.com", "revolut.com",
    "coinbase.com", "kraken.com", "binance.com", "robinhood.com",
    "barclays.co.uk", "hsbc.com", "lloydsbank.com", "natwest.com",
    "santander.com", "ing.com", "bnpparibas.com", "deutschebank.de",
    "ubs.com", "monzo.com", "starlingbank.com", "n26.com",
    # Email providers (webmail hosts; add e.g. "google.com" yourself to cut
    # the whole Google session — domain-wide cookies also carry other apps)
    "mail.google.com", "outlook.live.com", "outlook.office.com",
    "outlook.office365.com", "mail.yahoo.com", "proton.me", "protonmail.com",
    "fastmail.com", "zoho.com", "gmx.net", "gmx.com", "web.de", "mail.ru",
    "aol.com", "icloud.com",
    # SSO / identity providers
    "accounts.google.com", "login.microsoftonline.com", "login.live.com",
    "okta.com", "onelogin.com", "auth0.com", "duosecurity.com",
    "pingidentity.com", "jumpcloud.com", "id.me", "login.gov",
)

# DBs in the copy's Default/ that hold logins. "Web Data" is autofill, not keyed by domain, plus the OAuth tokens
# of the browser's signed-in Google accounts, which can recreate deleted Google cookies.
_SCRUB_TARGETS = (("Cookies", "cookies"), (os.path.join("Network", "Cookies"), "cookies"),
                  ("Login Data", "logins"), ("Login Data For Account", "logins"), ("Web Data", "token_service"))


def _exclusion_host(entry: object) -> str:
    """The bare ASCII host an exclusion names, however it was written: a domain, ``*.domain``, ``host:port`` or a URL.
    Raises ``RealProfileSettingsUnreadable`` for one that names none, as it would silently exclude nothing."""
    text = entry.strip() if isinstance(entry, str) else ""
    host = ""
    with contextlib.suppress(ValueError):  # UnicodeError included
        parts = urllib.parse.urlsplit(text if "://" in text else "//" + text)
        host = (parts.hostname or "").removeprefix("*").strip(".") if parts.port != 0 else ""
        # The codec rewrites these two letters to other ones, where browsers keep them: that is another domain.
        host = "" if set(host) & set("\u00df\u03c2") else host.encode("idna").decode("ascii").lower()
    if not re.fullmatch(r"[a-z0-9_-]+(\.[a-z0-9_-]+)*", host):
        raise RealProfileSettingsUnreadable(
            f"browser.real_profile_cookie_excludes has an entry that is not a domain: {entry!r}. "
            "Write it like example.com.")
    return host


def _cookie_exclude_patterns() -> tuple[str, ...]:
    """Active exclusion domains, normalized and deduped. Raises ``RealProfileSettingsUnreadable``, also when
    config.yaml is broken: the older settings other reads fall back to may lack an exclusion."""
    section = confirmed_real_profile_settings()
    if section is None:
        raise RealProfileSettingsUnreadable("config.yaml could not be read, so the sites to keep out of the profile "
                                            "copy are unknown. Retry, or fix the file.")
    extra = section.get("real_profile_cookie_excludes")
    entries = extra if isinstance(extra, (list, tuple)) else [extra]
    patterns = list(_SENSITIVE_COOKIE_DOMAINS) if section.get("real_profile_exclude_sensitive") else []
    patterns += [_exclusion_host(e) for e in entries if e is not None and e != "" and not str(e).isspace()]
    return tuple(dict.fromkeys(patterns))


def _host_matches_exclude(host: str | None, patterns: tuple[str, ...]) -> bool:
    """True when ``host`` equals a pattern or is a subdomain of one."""
    h = (host or "").strip().lower().strip(".")
    return any(h == p or h.endswith("." + p) for p in patterns)


def _url_host(url: str | None) -> str | None:
    try:
        return urllib.parse.urlsplit(str(url or "")).hostname
    except ValueError:
        return None


def _delete_excluded(con: sqlite3.Connection, table: str, patterns: tuple[str, ...]) -> int:
    has = {name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if table == "token_service":
        google = table in has and _host_matches_exclude("accounts.google.com", patterns)
        return con.execute("DELETE FROM token_service").rowcount if google else 0
    if table == "cookies":
        hosts = [(h,) for (h,) in con.execute("SELECT DISTINCT host_key FROM cookies")
                 if _host_matches_exclude(h, patterns)]
        return con.executemany("DELETE FROM cookies WHERE host_key = ?", hosts).rowcount if hosts else 0
    ids = [(i,) for i, *urls in con.execute("SELECT id, origin_url, signon_realm FROM logins").fetchall()
           if any(_host_matches_exclude(_url_host(u), patterns) for u in urls)]
    con.executemany("DELETE FROM logins WHERE id = ?", ids)
    if "stats" not in has:
        return len(ids)
    sites = [(o,) for (o,) in con.execute("SELECT DISTINCT origin_domain FROM stats")  # usernames per site
             if _host_matches_exclude(_url_host(o), patterns)]
    con.executemany("DELETE FROM stats WHERE origin_domain = ?", sites)
    return len(ids) + len(sites)


def _scrub_auth_db(db_path: str, table: str, patterns: tuple[str, ...]) -> int:
    """Delete excluded-domain rows from one copied auth DB; returns rows removed. Raises on any failure."""
    if not os.path.isfile(db_path):
        return 0
    with contextlib.closing(sqlite3.connect(db_path, timeout=5)) as con:
        # By default SQLite leaves deleted values readable in the file, and notes linked to a deleted login in place.
        con.execute("PRAGMA secure_delete = ON")
        con.execute("PRAGMA foreign_keys = ON")
        with con:
            removed = _delete_excluded(con, table, patterns)
        if removed:
            con.execute("VACUUM")
        return removed


def scrub_snapshot_auth(dst: str, patterns: tuple[str, ...]) -> tuple[int, str | None]:
    """Remove excluded-domain auth rows from the copy at ``dst``: ``(rows_removed, error)``. On an error the
    caller must not launch on the copy: it may still carry logins the user excluded."""
    total = 0
    for rel, table in _SCRUB_TARGETS if patterns else ():
        try:
            total += _scrub_auth_db(os.path.join(dst, "Default", rel), table, patterns)
        except (OSError, sqlite3.Error) as e:
            return total, f"could not scrub excluded domains from {rel!r}: {e}"
    return total, None


def _apply_exclusions(browser: str, dst: str) -> str | None:
    """Scrub the configured domains out of the copy; an error message when that can't be done."""
    try:
        removed, err = scrub_snapshot_auth(dst, _cookie_exclude_patterns())
    except RealProfileSettingsUnreadable as e:
        return str(e)
    if err:
        return (f"the '{browser}' profile copy could not honor the configured domain exclusions ({err}). "
                "Refusing to launch with excluded credentials present.")
    if removed:
        logger.info("real-profile: scrubbed %d excluded-domain auth row(s) from the '%s' copy", removed, browser)
    return None


_SNAPSHOT_DONE_MARKER = ".hermes-snapshot-complete"
_SNAPSHOT_PARTIAL_MARKER = ".hermes-snapshot-partial"  # names the done marker it cancels
# Prefix stamped on the "profile is locked" error so the calling layer can recognize the
# needs-the-browser-closed condition and surface the close-with-approval flow.
_PROFILE_LOCKED_PREFIX = "[profile-locked] "


def _profile_is_locked(src: str, source_profile: str) -> bool:
    """True when the active profile's cookie DB can't be opened (browser running). On Windows a
    running browser holds Cookies deny-all (PermissionError); this FAST probe fails closed BEFORE
    the heavy snapshot so a locked profile never hangs the launch. Always False on POSIX."""
    db = _first_present(  # modern Network/ location first
        os.path.join(src, source_profile, rel)
        for rel in (os.path.join("Network", "Cookies"), "Cookies"))
    if not db:
        return False  # nothing to lock; let the copy path handle "no cookies"
    try:
        with open(db, "rb"):
            return False
    except OSError as e:  # other OSErrors are transient — don't declare locked; let the copy try
        return isinstance(e, PermissionError)


def _browser_setting(key: str):
    """``browser.<key>`` from the effective user config (managed overlay, ``${VAR}`` expanded); None when
    unset/unreadable."""
    try:
        from hermes_cli.config_effective import load_user_config_effective
        browser_cfg = load_user_config_effective().get("browser", {})
        return browser_cfg.get(key) if isinstance(browser_cfg, dict) else None
    except Exception as e:
        logger.debug("could not read %s: %s", key, e)
        return None


def _resolve_source_profile(src: str, choice: RealProfileChoice | None = None) -> tuple[str | None, str | None]:
    """``(profile_dir_name, error)``: the pin of ``choice`` (default: the saved settings), else last_used. A pin
    missing under ``src``, or that is not a plain directory name, FAILS CLOSED — falling back would silently
    browse as the wrong identity (wrong-principal)."""
    try:
        pin = (real_profile_choice() if choice is None else choice)[1]
    except RealProfileSettingsUnreadable as e:
        return None, str(e)
    plain = not pin or pin not in (".", "..") and not set(pin) & set("/\\")
    profile = pin or _read_last_used(src)
    for path in (src, os.path.join(src, profile)) if plain and profile else (src,):
        if os.path.isdir(path) and not _readable_dir(path):
            return None, (f"The browser's profile directory {path!r} cannot be read by this account. Fix its "
                          "permissions, or pick a different browser or profile.")
    if pin and not (plain and os.path.isdir(os.path.join(src, pin))):
        return None, (
            f"browser.real_profile_pin is set to '{pin}' but that profile directory does not "
            f"exist under {src!r}. Profile directories are named like 'Default' or 'Profile 2' "
            "— list them with: hermes browser profiles. Fix the pin, or remove it to fall back to the "
            "last-used profile.")
    if profile is None or os.path.isdir(src) and not os.path.isdir(os.path.join(src, profile)):
        return None, (f"Hermes can't tell which profile was last used under {src!r}. Pick one in Settings → Browser, "
                      "or set browser.real_profile_pin (list them with: hermes browser profiles).")
    return profile, None


def _real_profile_autoclose() -> bool:
    """Whether browser.real_profile_autoclose consent is on (config read)."""
    return bool(_browser_setting("real_profile_autoclose") or False)


def _processes_holding_profile(src: str):
    """Yield psutil.Process instances holding ``src`` open: Chromium-family binaries whose
    cmdline references THIS user-data-dir — never an unrelated same-PID process. An unreadable
    cmdline is skipped."""
    try:
        import psutil
    except ImportError:  # hard dep; defensive
        return
    norm = os.path.normcase(os.path.normpath(src))
    browser_bins = (
        "chrome", "chrome.exe", "chromium", "chromium.exe", "chrome_crashpad",
        "brave", "brave.exe", "msedge", "msedge.exe", "google chrome")
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmd = proc.info.get("cmdline") or []
            joined = " ".join(cmd)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
        argv0 = cmd[0].lower() if cmd else ""  # some platforms report a generic name
        if not any(b in name or b in argv0 for b in browser_bins):
            continue
        # Binding: the exact user-data-dir must appear in the cmdline, normalized.
        if (norm in os.path.normcase(os.path.normpath(joined))
                or f"--user-data-dir={src}".lower() in joined.lower()):
            yield proc


def close_browser_holding_profile(src: str, timeout: float = 15.0) -> tuple[bool, str]:
    """Terminate the browser process tree holding ``src`` and wait for release. CONSENTED,
    DESTRUCTIVE (unsaved tab/form state is lost): only call after the user agreed."""
    try:
        import psutil
    except ImportError:
        return False, "psutil unavailable — cannot close the browser automatically."
    procs = list(_processes_holding_profile(src))
    if not procs:
        # Already closed, or the holder is a different user / unreadable — caller re-probes.
        return False, "no matching browser process found holding the profile."
    # Include child processes (renderers, GPU, crashpad) for a full tree kill.
    gone_errs = (psutil.NoSuchProcess, psutil.AccessDenied)
    targets = list(procs)
    for p in procs:
        with contextlib.suppress(*gone_errs):
            targets.extend(p.children(recursive=True))
    for p in targets:
        with contextlib.suppress(*gone_errs):
            p.terminate()
    alive = psutil.wait_procs(targets, timeout=min(timeout, 8.0))[1]
    for p in alive:
        with contextlib.suppress(*gone_errs):
            p.kill()
    psutil.wait_procs(alive, timeout=3.0)
    # The lock releases slightly after the process exits on Windows; poll.
    source_profile = _resolve_source_profile(src)[0] or _last_used_profile(src)
    if poll_until(lambda: not _profile_is_locked(src, source_profile), timeout, 0.5):
        return True, "closed the browser and the profile lock released."
    return False, (
        "closed the browser processes but the profile is still locked — "
        "another instance may have relaunched (background/tray mode).")


def _sync_local_state(src: str, dst: str, source_profile: str) -> None:
    """Copy ``Local State`` into the snapshot and rewrite it for the single ``Default`` profile.
    Verbatim it names the SOURCE profile (last_used="Profile 2", info_cache of 2/4/7) the copy
    lacks, so Chrome would start SIGNED OUT. CRITICAL: Default's entry must be the SOURCE profile's
    identity (Default DIR holds its cookies), else Chrome demands "Continue as <name>" each launch.
    """
    ls_src, ls_dst = os.path.join(src, "Local State"), os.path.join(dst, "Local State")
    if os.path.isfile(ls_src):
        try:
            shutil.copy2(ls_src, ls_dst)
        except OSError as e:
            logger.debug("real-profile snapshot: skipped Local State: %s", e)
    try:
        with open(ls_dst, encoding="utf-8-sig") as fh:
            state = json.load(fh)
        prof = state.get("profile")
        if isinstance(prof, dict):
            cache = prof.get("info_cache")
            if isinstance(cache, dict):
                src_entry = cache.get(source_profile) or cache.get("Default")
                if src_entry:
                    prof["info_cache"] = {"Default": src_entry}
            prof["last_used"] = "Default"
            prof["last_active_profiles"] = ["Default"]
        with open(ls_dst, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
    except (OSError, ValueError) as e:
        logger.debug("real-profile snapshot: could not normalize Local State: %s", e)


def _locked_profile_error(browser: str) -> str:
    """Fail-closed message for a locked profile; offers auto-close only when consent arms it.
    NEVER kill from here: closing the browser is destructive and must be an explicit per-attempt,
    user-approved step. A still-locked retry blocks again — no auto-retry, no loop."""
    if _real_profile_autoclose():
        msg = (
            f"{browser} is running and has its profile locked, so its login data can't be copied "
            "yet. Hermes can close it for you (this quits the browser — you'll lose unsaved "
            "tabs). Ask the user to confirm, then close it and retry; if it's still locked after "
            "that, they must fully quit it (including any background/tray instance).")
    else:
        msg = (
            f"{browser} is running and has its profile locked, so its login data can't be copied. "
            "Fully quit the browser (including any background/tray instance) and retry, or turn "
            "browser.use_real_profile off. (Enable browser.real_profile_autoclose to let Hermes "
            "offer to close it for you.)")
    return _PROFILE_LOCKED_PREFIX + msg


def _copy_profile_tree(src: str, dst: str, source_profile: str) -> None:
    """Fresh (or torn-and-rebuilding) copy of the ACTIVE profile dir into the copy's Default,
    minus caches AND the SQLite auth DBs (raw copytree of a Chrome-held file raises on Windows);
    ``_mirror_profile_auth`` copies the DBs lock-aware instead."""
    dst_default = os.path.join(dst, "Default")
    shutil.rmtree(dst_default, ignore_errors=True)
    if os.path.lexists(dst_default):  # the copy would be marked complete with an earlier copy's file in it
        raise OSError(f"files in {dst_default} are in use by another program. Retry once it is done with them")
    try:
        shutil.copytree(
            os.path.join(src, source_profile),
            dst_default,
            dirs_exist_ok=True,
            symlinks=False,
            ignore=shutil.ignore_patterns(*_SNAPSHOT_IGNORES, *_SQLITE_AUTH_DBS),
            ignore_dangling_symlinks=True)
    except shutil.Error as multi:
        # Per-file failures (browser mid-write) are non-fatal.
        logger.info(
            "real-profile snapshot: %d file(s) skipped copying %s/%s",
            len(multi.args[0]) if multi.args else 0, src, source_profile)


def _drop_singleton_leftovers(dst: str) -> None:
    """Never carry live-instance leftovers into the copy (they make Chrome think it's open)."""
    for leftover in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(dst, leftover))


def _snapshot_source(copy_dir: str) -> str | None:
    """Source profile of the COMPLETED copy in ``copy_dir`` (its done marker), None when it has none. Raises OSError
    when the marker is there but can't be read: that copy may be complete, so nothing may rebuild or delete it."""
    try:
        with open(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER), encoding="utf-8-sig", errors="replace") as fh:
            source = fh.read().strip() or None
    except (FileNotFoundError, NotADirectoryError):
        return None
    return None if source and (_cut_short(copy_dir) or _emptied(copy_dir)) else source


def _done_marker_version(copy_dir: str) -> str:
    try:
        return str(os.stat(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER)).st_mtime_ns)
    except FileNotFoundError:
        return "none"


def _cut_short(copy_dir: str) -> bool:
    """Whether the done marker is one a deletion could not remove. The partial marker names it: one written since, by an
    older Hermes that rebuilt the copy and knows no partial marker, does speak for a whole copy."""
    try:
        with open(os.path.join(copy_dir, _SNAPSHOT_PARTIAL_MARKER), encoding="utf-8-sig") as fh:
            return fh.read().strip() == _done_marker_version(copy_dir)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _emptied(copy_dir: str) -> bool:
    """Whether the copy has no profile file left: its marker outlives them when only that could not be deleted. A
    copy that can't be listed may be intact, so it is not."""
    def unlisted(error: OSError) -> None:
        raise error

    try:
        return not any(files for _dir, _dirs, files in os.walk(os.path.join(copy_dir, "Default"), onerror=unlisted))
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False


def _unknown_copy_error(exc: OSError) -> str:
    return (f"Hermes can't tell whose profile a saved copy holds ({exc}). It was left untouched. Retry, or fix the "
            "permissions of that file.")


def _mark_snapshot_complete(copy_dir: str, source_profile: str) -> None:
    """Swap the done marker in whole: one cut short would read as another profile's copy, to be rebuilt."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(os.path.join(copy_dir, _SNAPSHOT_PARTIAL_MARKER))
    marker = os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER)
    with open(marker + ".tmp", "w", encoding="utf-8") as fh:
        fh.write(source_profile)
    os.replace(marker + ".tmp", marker)


def _unmark_snapshot(copy_dir: str) -> None:
    """Remove the done marker, before anything in the copy is deleted. Raises OSError when it can't be."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER))


def _holds_sign_ins(src: str, dst: str, source_profile: str) -> bool:
    """Whether the copy still has the files a signed-in launch needs. A marker that could not be removed outlives
    the data when consent is turned off, so the marker alone does not say so."""
    needed = [("Local State", "Local State")]
    needed += [(os.path.join(source_profile, rel), os.path.join("Default", rel))
               for rel in _AUTH_REFRESH_PROFILE_FILES if os.path.basename(rel) in _SESSION_AUTH_DBS]
    return all(os.path.isfile(os.path.join(dst, copied))
               for live, copied in needed if os.path.isfile(os.path.join(src, live)))


def _reuse_snapshot(browser: str, dst: str) -> tuple[str | None, str | None]:
    """Serve the last completed snapshot as-is when the live profile is locked. Its logins are as
    fresh as that copy; the next launch with the browser closed re-syncs them. Refusing instead
    would drop the session to a signed-out browser although a usable copy is on disk."""
    if err := _apply_exclusions(browser, dst):  # the copy may predate an exclusion
        return None, err
    _drop_singleton_leftovers(dst)
    logger.info("real-profile: %s holds its profile lock; reusing the last snapshot in %s "
                "(logins as of that copy)", browser, dst)
    return dst, None


def snapshot_real_profile(browser: str, src: str | None = None, choice: RealProfileChoice | None = None,
                          dst: str | None = None) -> tuple[str | None, str | None]:
    """Snapshot ``browser``'s real ACTIVE profile into its copy dir (``dst`` when the caller already holds that
    one's lock); returns ``(dst, err)``. Copies ``Local State`` plus the active profile's auth files into the
    copy's ``Default``. The completion marker is written only after full success, so a torn first copy (disk
    full, Ctrl+C) never looks "already populated" — it is redone from scratch. A locked live profile (Windows,
    browser running) reuses a completed snapshot without re-syncing; only without one does it fail with the
    locked error."""
    src = src or real_profile_data_dir(browser)
    if not src or not os.path.isdir(src):
        return None, (
            f"profile directory for '{browser}' was not found ({src!r}). "
            "Launch that browser at least once, or turn browser.use_real_profile off.")
    source_profile, resolve_err = _resolve_source_profile(src, choice)
    if resolve_err or not source_profile:
        return None, resolve_err
    try:
        dst = dst or real_profile_copy_dir(browser, source_profile)
        # Only a copy that previously COMPLETED counts as populated; a half-written tree is
        # rebuilt — otherwise a torn first copy poisons freshness forever.
        holds = _snapshot_source(dst)
    except OSError as e:
        return None, _unknown_copy_error(e)
    if holds != source_profile:
        if os.path.basename(dst) == browser:  # an older Hermes rebuilt the one dir it keeps while this waited for it
            return None, f"the copy in {dst} was replaced by another Hermes process. Retry."
        holds = None
    # Fast lock probe BEFORE any copy: a blocking file op on a Windows-locked cookie DB can
    # hang the launch for minutes. Never trips on POSIX, where a running browser only locks the
    # password/autofill DBs, which ``_mirror_profile_auth`` skips.
    if _profile_is_locked(src, source_profile):
        usable = holds and _holds_sign_ins(src, dst, source_profile)
        return _reuse_snapshot(browser, dst) if usable else (None, _locked_profile_error(browser))
    try:
        os.makedirs(dst, exist_ok=True)
        # Secure the snapshot dir AND its browser-profile parent on EVERY launch so a failed
        # first attempt or an older-build dir still converges to owner-only perms.
        for path in filter(None, (os.path.dirname(dst), dst)):
            _secure_snapshot(path)
        if not holds:
            _unmark_snapshot(dst)
        _sync_local_state(src, dst, source_profile)
        if not holds:
            _copy_profile_tree(src, dst, source_profile)
        # Both paths: lock-aware auth DB copy into Default — also the per-launch re-sync.
        failed_dbs = _mirror_profile_auth(src, dst, source_profile)
        if failed_dbs:  # no session cookies: a "real profile" launch would be signed out
            return None, _unavailable_auth_dbs_error(browser, failed_dbs)
        if err := _apply_exclusions(browser, dst):  # every pass: the re-sync brings excluded logins back
            return None, err
        _drop_singleton_leftovers(dst)
        _mark_snapshot_complete(dst, source_profile)  # only after everything above succeeded
        # AFTER the marker write so the marker itself is covered; every pass, so old snapshots heal.
        _secure_snapshot(dst, contents=True)
    except OSError as e:
        return None, f"could not snapshot the '{browser}' profile into {dst}: {e}"
    return dst, None


def delete_real_profile_snapshot(path: str, unwanted: Callable[[], bool]) -> bool:
    """Delete a copy if ``unwanted()`` still says so, asked last thing before it goes; False when it no longer does.
    The copy is first moved aside whole, so it is never found half deleted. One that can't be moved (Windows: a file
    in it is open) is marked partial, then loses all that can go: a held file must not keep the logins beside it."""
    if not unwanted():
        return False
    target = os.path.realpath(path)
    if _remove_link(Path(path)):  # moved elsewhere and linked back: what lies outside the store is not ours to delete
        logger.warning("real-profile: removed the link %s; the copy it points to (%s) is still there", path, target)
        return True
    aside = os.path.join(os.path.dirname(path), f".deleting-{uuid.uuid4().hex}")
    try:
        os.rename(path, aside)
    except OSError:
        _delete_in_place(path)
    else:
        shutil.rmtree(aside, ignore_errors=True)
    return True


def _remove_link(path: Path) -> bool:
    """Remove ``path`` if it is a symlink or a Windows junction, never what it points to; False when it is neither."""
    from pm.filesystem import is_junction
    if path.is_symlink():
        path.unlink()
    elif is_junction(path):
        path.rmdir()
    else:
        return False
    return True


def _delete_in_place(copy_dir: str) -> None:
    """Delete what can be deleted of a copy with files held open, the done marker maybe among them. The partial marker
    comes first and goes last; when it can't be written this raises OSError with nothing deleted."""
    partial = Path(copy_dir, _SNAPSHOT_PARTIAL_MARKER)
    partial.write_text(_done_marker_version(copy_dir), encoding="utf-8")
    for entry in Path(copy_dir).iterdir():
        with contextlib.suppress(OSError):
            if entry == partial or _remove_link(entry):
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
    if os.listdir(copy_dir) == [partial.name]:
        shutil.rmtree(copy_dir, ignore_errors=True)


def cleanup_real_profile_snapshots() -> bool:
    """Delete the whole real-profile snapshot store when consent is OFF (idempotent). False when config.yaml stopped
    saying "off" on the way: the copies not reached yet are kept."""
    def off() -> bool:
        saved = confirmed_real_profile_settings()
        return saved is not None and not saved.get("use_real_profile")

    root = get_hermes_home() / "browser-profile"
    if not root.is_dir():
        return True
    for _attempt in range(2):  # a file held only for a moment is gone the second time
        for entry in sorted(root.iterdir()):
            try:
                if entry.is_dir():
                    if not delete_real_profile_snapshot(str(entry), off):
                        return False
                elif not off():
                    return False
                else:
                    entry.unlink()
            except OSError as exc:  # the others still go; this one on the next call
                logger.debug("real-profile: could not remove %s: %s", entry, exc)
    with contextlib.suppress(OSError):  # not a tree delete: a copy made since then is wanted
        root.rmdir()
    logger.info("real-profile: removed snapshots in %s (consent off)", root)
    return True


def stale_real_profile_snapshots(browser: str = "", source_profile: str = "") -> list[str]:
    """Copies of any profile but ``browser``'s ``source_profile``: logins the current choice never uses."""
    root = get_hermes_home() / "browser-profile"
    if not root.is_dir():
        return []

    def current(copy: Path) -> bool:
        if not browser or copy.name != browser:
            return bool(browser) and copy == _own_copy_dir(browser, source_profile)
        try:  # the one dir an older Hermes keeps: only its marker says whose it is
            return _snapshot_source(str(copy)) == source_profile
        except OSError:
            return True  # may be the current profile's, with data only it has

    return [str(d) for d in sorted(root.iterdir()) if d.is_dir() and not current(d)]


def _debug_candidate_paths(system: str):
    """Yield possible debug-browser binaries in launch order (may include None/missing)."""
    install_bases = (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                     os.environ.get("LOCALAPPDATA"))
    for b in _BROWSERS:
        if system == "Darwin":
            yield b.mac_app
        elif system == "Windows":
            yield from map(shutil.which, b.win_bins)
            for base in filter(None, install_bases):
                for parts in b.win_install:
                    yield os.path.join(base, *parts)
        else:
            yield from map(shutil.which, b.linux_bins)
            yield from b.linux_paths
    if system not in ("Darwin", "Windows"):
        # WSL: Windows installs under ``/mnt/c/...`` are POSIX paths regardless of the host
        # OS, so join with posixpath (os.path.join would emit backslashes on nt).
        for b in _BROWSERS:
            for base in ("/mnt/c/Program Files", "/mnt/c/Program Files (x86)"):
                for parts in b.win_install:
                    yield posixpath.join(base, *parts)


def get_chrome_debug_candidates(system: str) -> list[str]:
    candidates: dict[str, str] = {}  # normalized -> first path seen (dedupe, keep order)
    for path in filter(None, _debug_candidate_paths(system)):
        normalized = os.path.normcase(os.path.normpath(path))
        if normalized not in candidates and os.path.isfile(path):
            candidates[normalized] = path
    return list(candidates.values())


def chrome_debug_data_dir() -> str:
    return str(get_hermes_home() / "chrome-debug")


def _managed_install() -> bool:
    """True when a package manager (NixOS) owns this install's modes.

    Read once per creation so the *creation* mode honours the same carve-out
    ``hermes_cli.config._secure_dir`` applies to reconciliation. Import is
    local and failure means "not managed": an unimportable config module is
    the single-user source-install case, where 0700 is the right default.
    """
    try:
        from hermes_cli.config import is_managed

        return bool(is_managed())
    except Exception:  # pragma: no cover - defensive
        return False


def _ensure_chrome_debug_data_dir(data_dir: str) -> None:
    """Create the Chromium user-data-dir owner-only (0700), except managed.

    ``chrome-debug`` is a real Chromium profile: Cookies, Login Data, and
    Local Storage live here. Created with a bare ``os.makedirs`` it inherits
    the umask and lands 0755, so every other local account could list and
    read those stores. ``HERMES_HOME`` is 0700 by default, which contains the
    damage — but the documented ``HERMES_HOME_MODE=0701`` hatch (so nginx can
    traverse to a served subdirectory) makes a 0755 child genuinely
    world-readable.

    The mode is passed to ``os.makedirs`` so it is set *at creation* — no
    window where the profile sits world-readable before a follow-up chmod.
    Policy is then reconciled by ``hermes_cli.config._secure_dir``, the house
    helper, rather than a hand-rolled chmod: it skips managed/NixOS installs,
    honours ``HERMES_HOME_MODE``, and applies ``HERMES_UID``/``HERMES_GID``
    ownership so a root-created dir does not lock out uid-mapped Docker
    workers (#34107).

    **Managed installs are skipped at creation too, not just at
    reconciliation.** ``_secure_dir`` returns early under ``is_managed()``
    because the NixOS module deliberately shares state group-wise, and
    ``chrome-debug`` is *not* one of the directories its ``systemd.tmpfiles``
    rules pre-create — it is made lazily at runtime, so a hardcoded 0700 here
    would be the only thing setting its mode and would silently override that
    design. On such a host the gateway and a hostUsers CLI share one
    ``$HERMES_HOME`` through the hermes group, so a 0700 profile created by
    whichever ran first locks the other out of the browser entirely.
    Omitting the explicit mode there lets the inherited setgid + umask decide,
    matching ``ensure_hermes_home``'s managed branch.

    Reconciling unconditionally also heals a profile an older Hermes left at
    0755, which is the whole point — the exposure is on disk already. It is
    safe against a *running* browser: only group/other bits are dropped, the
    owner keeps ``rwx``, and POSIX checks the mode at ``open()`` rather than
    on already-open descriptors, so an attached Chromium keeps reading and
    writing its profile. On Windows POSIX mode bits are advisory (``chmod``
    only toggles the read-only flag), so this is best-effort there.
    """
    if _managed_install():
        # Managed mode: the NixOS-configured umask/setgid owns the mode, and
        # _secure_dir would no-op here anyway.
        os.makedirs(data_dir, exist_ok=True)
        return
    os.makedirs(data_dir, mode=0o700, exist_ok=True)
    try:
        from hermes_cli.config import _secure_dir

        _secure_dir(data_dir)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("browser debug launch: profile dir chmod skipped: %s", exc)


def _open_launch_stderr_log(path: str):
    """Open the launch stderr log owner-only (0600), truncating as before.

    Opened with a plain ``open(path, "wb")`` this lands 0644 under a default
    umask — a fixed, guessable name inside the profile dir hardened just
    above. Under ``HERMES_HOME_MODE=0701`` the directory is traversable but
    unlistable, so a predictable filename is exactly the case that stays
    reachable; the uuid-named files elsewhere in the profile do not.

    Two halves, covering different installs:

    * **At creation** the mode is passed to ``os.open``, so the file is never
      briefly group/other-readable. ``O_TRUNC`` keeps the existing
      per-candidate overwrite semantics.
    * **On an already-existing log** ``O_CREAT`` applies ``mode`` only to a
      file it actually creates, so the inode keeps whatever it had. An older
      Hermes left this file at 0644 on disk, so creation-time hardening alone
      would leave every *upgrading* install exposed at the one path in this
      change with a guessable name. ``hermes_cli.config._secure_file``
      reconciles it, for the same reason ``_ensure_chrome_debug_data_dir``
      delegates to ``_secure_dir``: that helper is the single owner of the
      owner-only file policy — it skips managed/NixOS installs and containers
      and is where Windows ACL enforcement lands (#77527). Ordering: the
      reconcile runs *after* the truncating open and *before* any bytes are
      written, so the tighten lands while the file is empty.

    The managed/NixOS carve-out applies at creation here too — the same defect
    the profile directory had. This log is created lazily at runtime and is
    not covered by the module's ``systemd.tmpfiles`` rules; the gateway and an
    interactive ``hostUsers`` CLI share one ``$HERMES_HOME`` at two uids
    through the hermes group, and a 0600 log created by whichever ran first
    makes the other's truncating open fail with ``EACCES`` — and because every
    candidate binary reuses this one path, that fails *the whole launch*.
    There the inherited ``UMask = "0007"`` decides, like the merge base's
    plain ``open()``.
    """
    managed = _managed_install()
    # 0o666 rather than 0o600 on managed installs so the configured umask
    # decides, matching the merge base's plain open() and the carve-out
    # _ensure_chrome_debug_data_dir applies to the directory.
    create_mode = 0o666 if managed else 0o600
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    try:
        fd = os.open(path, flags, create_mode)
    except OSError:
        # Same fallback the pre-fix code had: let a genuinely unopenable path
        # surface to launch_chrome_debug's per-candidate handler.
        handle = open(path, "wb")
    else:
        handle = os.fdopen(fd, "wb")
    if not managed:
        try:
            from hermes_cli.config import _secure_file

            _secure_file(path)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("browser debug launch: stderr log chmod skipped: %s", exc)
    return handle


def _chrome_debug_args(port: int) -> list[str]:
    return [f"--remote-debugging-port={port}", f"--user-data-dir={chrome_debug_data_dir()}",
            "--no-first-run", "--no-default-browser-check"]


def _tcp_open(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_browser_debug_ready(url: str, timeout: float = 1.0) -> bool:
    """Return True when ``url`` exposes a reachable Chrome DevTools endpoint."""
    parsed = urllib.parse.urlparse(url if "://" in url else f"http://{url}")
    try:
        port = parsed.port or (443 if parsed.scheme in {"https", "wss"} else 80)
    except ValueError:
        return False
    if parsed.scheme in {"ws", "wss"} and parsed.path.startswith("/devtools/browser/"):
        return bool(parsed.hostname) and _tcp_open(parsed.hostname, port, timeout)
    scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
    if scheme not in {"http", "https"} or not parsed.netloc:
        return False
    root = f"{scheme}://{parsed.netloc}".rstrip("/")
    # Loopback readiness must not route through getproxies() (env or macOS system proxy, #110565).
    handlers = [urllib.request.ProxyHandler({})] if is_loopback_host(parsed.hostname) else []
    opener = urllib.request.build_opener(*handlers)
    for probe in (f"{root}/json/version", f"{root}/json"):
        try:
            with opener.open(probe, timeout=timeout) as resp:
                if 200 <= getattr(resp, "status", 200) < 300:
                    return True
        except Exception:
            continue
    return False


# Both loopback literals, IPv4 FIRST: Windows (and some Linux setups) can hand each loopback
# to a different process — Chrome asked to bind :9222 while VS Code's js-debug holds
# 127.0.0.1:9222 comes up on [::1]:9222 only, invisible to an IPv4-only probe.
_LOOPBACK_PROBE_HOSTS = ("127.0.0.1", "[::1]")
_LOOPBACK_SOCKET_HOSTS = ("127.0.0.1", "::1")


def discover_local_cdp_url(port: int, timeout: float = 1.0) -> str | None:
    """Return the first loopback URL (IPv4 first, then IPv6) speaking CDP, else None."""
    urls = (f"http://{host}:{port}" for host in _LOOPBACK_PROBE_HOSTS)
    return next((url for url in urls if is_browser_debug_ready(url, timeout=timeout)), None)


def local_port_in_use(port: int, timeout: float = 0.5) -> bool:
    """True when either loopback accepts TCP on ``port``. Used AFTER a failed CDP probe to tell
    "port is free, launch here" from "another application is squatting it; a launch would fight"."""
    return any(_tcp_open(host, port, timeout) for host in _LOOPBACK_SOCKET_HOSTS)


def find_free_debug_port(preferred: int = DEFAULT_BROWSER_CDP_PORT, attempts: int = 10) -> int:
    """First port after ``preferred`` bindable on both loopbacks; ``preferred + 1`` if none binds
    (the launch then fails with a clear browser-side error instead of silently doing nothing)."""
    def bindable(family, host, port) -> bool:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((host, port))
            return True
        except OSError:
            return False
    loopbacks = ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"))
    ports = range(preferred + 1, preferred + 1 + attempts)
    return next((p for p in ports if all(bindable(f, h, p) for f, h in loopbacks)), preferred + 1)


def manual_chrome_debug_command(port: int = DEFAULT_BROWSER_CDP_PORT, system: str | None = None) -> str | None:
    system = system or platform.system()
    candidates = get_chrome_debug_candidates(system)
    if candidates:
        argv = [candidates[0], *_chrome_debug_args(port)]
        return subprocess.list2cmdline(argv) if system == "Windows" else shlex.join(argv)
    if system == "Darwin":
        return (f'open -a "Google Chrome" --args --remote-debugging-port={port} '
                f'--user-data-dir="{chrome_debug_data_dir()}" --no-first-run '
                "--no-default-browser-check")
    return None


def _detach_kwargs(system: str) -> dict:
    if system != "Windows":
        # /browser connect launches the USER's debug browser: it must outlive this Hermes (the connection persists in
        # BROWSER_CDP_URL and a later session re-attaches to it), and it is never ours to stop.
        return {"start_new_session": True}  # detached-spawn: ok — the user's browser, meant to outlive Hermes
    flags = (getattr(subprocess, "DETACHED_PROCESS", 0)
             | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    return {"creationflags": flags} if flags else {}


def _wait_for_browser_debug_ready_or_exit(
    proc: subprocess.Popen, port: int, timeout: float = 2.0, interval: float = 0.1) -> str:
    """Classify a launched browser as "ready", "exited" or "starting". The grace window only needs
    to catch a candidate that exits immediately; slower browsers may still finish starting later."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # Dual-stack: a squatter on the IPv4 loopback can push the browser to bind [::1] only.
        if discover_local_cdp_url(port, timeout=min(interval, 0.2)):
            return "ready"
        if proc.poll() is not None:
            return "exited"
        time.sleep(interval)
    return "starting"


_LAUNCH_STDERR_LOG = "launch-stderr.log"
_STDERR_TAIL_LIMIT = 2000


@dataclass
class LaunchAttempt:
    """Outcome of one candidate-binary launch attempt."""
    binary: str
    state: str  # "ready" | "starting" | "exited" | "spawn-failed"
    returncode: int | None = None
    stderr_tail: str = ""


@dataclass
class ChromeDebugLaunch:
    """Result of ``launch_chrome_debug``: ``launched`` = a browser was spawned and is ready or
    still starting (NOT a guarantee the CDP port ever opens); ``attempts`` explains *why* not."""
    launched: bool = False
    attempts: list[LaunchAttempt] = field(default_factory=list)

    @property
    def hint(self) -> str | None:
        """Best user-facing explanation for a failed/soft launch, if any."""
        for attempt in self.attempts:
            if attempt.state == "exited" and attempt.returncode == 0:
                name = os.path.basename(attempt.binary)
                return (
                    f"{name} exited immediately without opening the debug port — an already-running "
                    f"{name} instance likely absorbed the launch (Chromium's single-instance "
                    "behavior). Close ALL of its processes (including background/tray instances) "
                    "and retry /browser connect.")
        for attempt in self.attempts:
            if attempt.state == "exited" and attempt.stderr_tail:
                return (
                    f"{os.path.basename(attempt.binary)} exited before the debug port opened: "
                    f"{attempt.stderr_tail.splitlines()[-1].strip()}")
        return None


def _read_stderr_tail(path: str) -> str:
    try:
        with open(path, "rb") as fh:
            return fh.read()[-_STDERR_TAIL_LIMIT:].decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def launch_chrome_debug(
    port: int = DEFAULT_BROWSER_CDP_PORT, system: str | None = None) -> ChromeDebugLaunch:
    """Launch a Chromium-family browser with remote debugging, trying each candidate in turn. One
    that exits before the CDP port opens (crash, singleton forward, bad profile dir) is logged with
    exit code + stderr tail and the next is tried."""
    system = system or platform.system()
    result = ChromeDebugLaunch()
    candidates = get_chrome_debug_candidates(system)
    if not candidates:
        logger.info("browser debug launch: no Chromium-family binary found (system=%s)", system)
        return result

    data_dir = chrome_debug_data_dir()
    _ensure_chrome_debug_data_dir(data_dir)
    stderr_path = os.path.join(data_dir, _LAUNCH_STDERR_LOG)
    for candidate in candidates:
        try:
            with _open_launch_stderr_log(stderr_path) as stderr_file:
                proc = subprocess.Popen(
                    [candidate, *_chrome_debug_args(port)],
                    stdout=subprocess.DEVNULL, stderr=stderr_file, **_detach_kwargs(system))
        except Exception as exc:
            result.attempts.append(LaunchAttempt(binary=candidate, state="spawn-failed"))
            logger.info("browser debug launch: failed to spawn %s: %s", candidate, exc)
            continue
        logger.info(
            "browser debug launch: spawned %s (pid=%s) with --remote-debugging-port=%d",
            candidate, getattr(proc, "pid", None), port)
        state = _wait_for_browser_debug_ready_or_exit(proc, port)
        attempt = LaunchAttempt(binary=candidate, state=state)
        result.attempts.append(attempt)
        if state != "exited":
            result.launched = True
            return result
        attempt.returncode = getattr(proc, "returncode", None)
        attempt.stderr_tail = _read_stderr_tail(stderr_path)
        logger.warning(
            "browser debug launch: %s exited (code=%s) before port %d opened%s",
            candidate, attempt.returncode, port,
            f"; stderr tail: {attempt.stderr_tail}" if attempt.stderr_tail else "")
    return result
