"""Real-profile local browsing: snapshot the user's default Chromium profile into a Hermes-owned copy and
launch the user's REAL browser binary on it through the launcher.

The real binary (not the packaged Chromium, and never ``--password-store=basic``/``--use-mock-keychain``)
keeps the OS keychain path intact, so macOS cookies decrypt and the copy stays signed in. One shared
browser per profile home serves every session of that profile (concurrent tasks must not launch rival
Chromiums on one copy dir); it is terminated at exit or when THAT profile turns consent off.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional

if TYPE_CHECKING:
    from hermes_cli.browser_connect import RealProfileChoice

logger = logging.getLogger(__name__)

_RP = "browser.use_real_profile is on, but "
# Keep lock contention well inside the agent's 420-second outer tool deadline (an abandoned holder
# may be a daemon worker Python cannot terminate).
_LOCK_TIMEOUT_S = 30.0
# One launch lock per profile home (the real-profile browser and its copy dir are per home): a slow or
# abandoned launch in one profile must never make another wait, then fall back to a signed-out browser.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class ServedProfile(NamedTuple):
    """Whose browser ``cdp_url`` is. The ONE record of that: sessions, Settings and saved logins read it, and it
    speaks for no other browser, so one whose launch was cut short is nobody's and gets replaced."""

    cdp_url: str
    choice: RealProfileChoice  # the settings it was started for
    identity: tuple[str, str]  # (browser, source profile)


# Launcher key -> its running browser's record (written under the home's launch lock). The settings decide reuse, not
# what they resolve to now: an unpinned browser keeps running when the user merely switches profile in their own
# browser, but a changed choice is never served the old identity.
_running: dict[str, ServedProfile] = {}
# Extra flags on top of the launcher's base set: no hang monitor / popup blocking / repost prompts on an
# unattended browser driving the user's own sessions.
#
# --disable-features: Chrome >= 158 on macOS encrypts cookies with a different Keychain-derived key ("v11")
# in any user-data-dir other than its own default folder (feature KeychainKeyProviderUserDataDirProtection),
# so it cannot decrypt the snapshot's "v10" cookies and deletes them at startup: every site is signed out.
# Disabling it restores the key the user's own Chrome used. Only the LAST --disable-features switch counts;
# ``build_chromium_argv`` folds every one (base, this, ``browser.chromium_args``) into that last switch.
_REAL_PROFILE_EXTRA_FLAGS = ("--disable-hang-monitor", "--disable-popup-blocking", "--disable-prompt-on-repost",
                             "--disable-features=KeychainKeyProviderUserDataDirProtection")
# Chromium DELETES at startup every cookie it cannot decrypt. A copy whose OS key differs from the source
# profile's (Windows app-bound encryption, a keychain key bound to the default folder, a Linux keyring the
# copy resolves differently) therefore comes up signed out although the snapshot copied every login. Below
# this share of the snapshot's unexpired cookies left in the launched browser, the copy counts as purged.
_MIN_SURVIVING_COOKIE_SHARE = 0.1
_CHROME_EPOCH_OFFSET_S = 11644473600  # Chromium stores cookie times in microseconds since 1601-01-01
_JAR_QUERY_TIMEOUT_S = 10.0
# Desktop-session markers a launch must carry to resolve the user's OWN Linux keyring backend. Chromium
# picks its password store from them — for KDE, ``KDE_SESSION_VERSION`` is what separates kwallet5 from
# kwallet6 — and a launch without them (Hermes under a systemd user unit, a gateway started from a
# headless shell, a cron job) resolves a DIFFERENT key, cannot decrypt the mirrored cookies and DELETES
# them at startup (#141241). Measured on KDE Plasma 6 / Brave 158: ``XDG_CURRENT_DESKTOP=KDE`` alone
# still purged the whole jar, ``XDG_CURRENT_DESKTOP=KDE`` + ``KDE_SESSION_VERSION=6`` kept every row.
_DESKTOP_SESSION_MARKERS = ("XDG_CURRENT_DESKTOP", "KDE_SESSION_VERSION", "XDG_SESSION_DESKTOP",
                            "XDG_SESSION_TYPE", "DESKTOP_SESSION")
_SESSION_ENV_TIMEOUT_S = 5.0


def _systemd_user_session_env() -> dict[str, str]:
    """The login session's desktop markers, from ``systemctl --user show-environment`` (best effort).

    The systemd user manager keeps the values the session was started with, so they are the identity the
    user's own browser runs under even when this process's env carries none."""
    try:
        done = subprocess.run(["systemctl", "--user", "show-environment"], check=False,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=_SESSION_ENV_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("real-profile: no systemd user session environment: %s", exc)
        return {}
    if done.returncode != 0:
        return {}
    found = {}
    for line in done.stdout.splitlines():
        name, sep, value = line.partition("=")
        if sep and name in _DESKTOP_SESSION_MARKERS and value:
            found[name] = value
    # A TTY/SSH session reports no desktop: those markers would not match the profile's key either.
    return found if found.get("XDG_CURRENT_DESKTOP") else {}


def desktop_session_env() -> dict[str, str]:
    """Markers to ADD to the copy-browser's env so it resolves the user's own Linux keyring backend.

    Empty when the launch already inherits them (a desktop-started Hermes passes them on to every child)
    or on another OS: this never overrides a value the process has, it only fills in a session-shaped hole
    that would otherwise purge the snapshot's cookies."""
    if not sys.platform.startswith("linux") or os.environ.get("XDG_CURRENT_DESKTOP"):
        return {}
    return _systemd_user_session_env()


def real_profile_fallback_note(err: str) -> str:
    """Tool-result note when the real profile can't load and a fresh browser serves instead: the browser keeps
    working (a consented user is never left with no browser), and the model is told it is signed out."""
    return (f"{err} Using a fresh browser without the user's logins for this session instead; "
            "tell the user if the task needs their accounts.")


def sandbox_fallback_note(err: str) -> str:
    """The same where the browser runs in the terminal sandbox: that one keeps its own profile between sessions."""
    return (f"{err} Using the sandbox's own browser without the user's logins for this session instead; it may still "
            "be signed in to sites used there before. Tell the user if the task needs their accounts.")


def real_profile_consented() -> bool:
    """``browser.use_real_profile``, for callers that act on "off": it is off only when the config says so, and
    ``RealProfileSettingsUnreadable`` when that can't be read (``use_real_profile`` reads as off then)."""
    from browser.session_cloud import use_real_profile
    from hermes_cli.browser_connect import RealProfileSettingsChanged, real_profile_settings
    if use_real_profile():
        return True
    if real_profile_settings().get("use_real_profile"):
        raise RealProfileSettingsChanged
    return False


def _unsupported_reason(browser) -> Optional[str]:
    """Why the default browser's profile can't be used, else None. A pre-release channel lives in a profile
    dir we don't resolve; normalizing it to the stable family would drive a DIFFERENT account."""
    from hermes_cli.browser_connect import UNSUPPORTED_CHANNEL
    if browser is None:
        return (_RP + "your default browser is not a supported Chromium browser (Chrome, Edge, Brave, "
                "Brave Origin, Chromium). Pick an installed one with browser.real_profile_browser, set a "
                "Chromium default, or turn the toggle off.")
    if browser == UNSUPPORTED_CHANNEL:
        return (_RP + "your default browser is a pre-release Chromium channel (Beta / Dev / Canary), which "
                "real-profile browsing does not support. Set your default to a "
                "stable Chrome / Edge / Brave / Brave Origin / Chromium, pick one with "
                "browser.real_profile_browser, or turn the toggle off.")
    return None


def _snapshot_error(err: str) -> str:
    """A locked profile adds the approved-close command, which the agent must ASK the user about first."""
    from hermes_cli.browser_connect import _PROFILE_LOCKED_PREFIX
    if err and err.startswith(_PROFILE_LOCKED_PREFIX):
        return (err[len(_PROFILE_LOCKED_PREFIX):] + " To close it (only after the user approves — it "
                "quits their browser and loses unsaved tabs), run: `hermes browser close-profile`; the next "
                "browser session then uses the profile.")
    return f"{_RP}{err}"


def _home_lock() -> threading.Lock:
    from hermes_constants import hermes_home_key
    with _locks_guard:
        return _locks.setdefault(hermes_home_key(), threading.Lock())


def real_profile_key() -> str:
    """Launcher key of the CURRENT profile's real-profile browser. Per home: one process serves many profiles,
    so a consent-off profile must never stop another's browser, nor a consenting one reuse its cookie jar."""
    from hermes_constants import hermes_home_key
    return f"hermes-real-profile@{hermes_home_key()}"


def terminate_real_profile_browser() -> None:
    """Stop this profile's real-profile browser if this process launched it (idempotent)."""
    from browser.launcher import stop_browser
    stop_browser(real_profile_key())


def _consent_revoked() -> tuple[None, Optional[str]]:
    """Consent off: stop the copy-browser and delete the snapshot store (copies of cookies/logins), so
    revoking consent actually removes the credential copies. A config that can't be read revokes nothing; it is
    reported only where copies show the feature was in use. Raises ``RealProfileSettingsChanged`` when it is on."""
    from hermes_cli.browser_connect import (
        RealProfileSettingsChanged, cleanup_real_profile_snapshots, confirmed_real_profile_settings)
    from hermes_constants import get_hermes_home
    saved = confirmed_real_profile_settings()
    if saved is not None and saved.get("use_real_profile"):
        raise RealProfileSettingsChanged
    if saved is None:
        if not (get_hermes_home() / "browser-profile").is_dir():
            return None, None
        return None, ("The user's browser profile can't be used: config.yaml could not be read, so whether it is "
                      "turned on is unknown. The saved copies were kept. Fix the file and retry.")
    terminate_real_profile_browser()
    try:
        if cleanup_real_profile_snapshots() is False:
            raise RealProfileSettingsChanged
    except OSError as exc:
        logger.debug("real-profile cleanup-on-consent-off failed: %s", exc)
    return None, None


def _snapshot_cookie_rows(copy_dir: str) -> int:
    """Unexpired persistent cookies in the snapshot the copy-browser will open (0 when none/unreadable).
    Session cookies (expiry 0) are left out: a fresh start does not load them, whatever the key."""
    default = Path(copy_dir) / "Default"
    db = next((p for p in (default / "Network" / "Cookies", default / "Cookies") if p.is_file()), None)
    if db is None:
        return 0
    now = int((time.time() + _CHROME_EPOCH_OFFSET_S) * 1_000_000)
    try:
        with contextlib.closing(sqlite3.connect(f"{db.absolute().as_uri()}?mode=ro", uri=True)) as con:
            return int(con.execute("SELECT count(*) FROM cookies WHERE expires_utc > ?", (now,)).fetchone()[0])
    except sqlite3.Error as exc:
        logger.debug("real-profile: could not count the snapshot's cookies in %s: %s", db, exc)
        return 0


def _live_cookie_count(cdp_url: str) -> Optional[int]:
    """Cookies the launched browser actually holds (``Storage.getCookies`` waits for the cookie store's load,
    so undecryptable rows are already gone); None when the browser can't be asked."""
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect
    from agent.proxy_bypass import loopback_connect_kwargs
    try:
        with connect(cdp_url, open_timeout=_JAR_QUERY_TIMEOUT_S, close_timeout=2, max_size=None,
                     **loopback_connect_kwargs(cdp_url)) as ws:
            ws.send(json.dumps({"id": 1, "method": "Storage.getCookies"}))
            deadline = time.monotonic() + _JAR_QUERY_TIMEOUT_S
            while time.monotonic() < deadline:
                msg = json.loads(ws.recv(timeout=_JAR_QUERY_TIMEOUT_S))
                if msg.get("id") == 1:
                    return len((msg.get("result") or {}).get("cookies") or []) if "error" not in msg else None
    except (OSError, TimeoutError, ValueError, WebSocketException) as exc:
        logger.debug("real-profile: could not read the copy-browser's cookies: %s", exc)
    return None


def _purged_copy_error(browser_name: str, copy_dir: str, copied: int, live: int) -> str:
    """Drop the snapshot's done marker of a copy whose cookies Chromium deleted, so a later locked-profile
    launch can't reuse that signed-out copy as if it held the user's logins; the launcher stops the browser."""
    from hermes_cli.browser_connect import _SNAPSHOT_DONE_MARKER
    with contextlib.suppress(OSError):
        os.unlink(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER))
    return (f"{_RP}{browser_name} deleted the copied cookies when it started on the copy ({live} of {copied} "
            "left): it could not decrypt them, because the copy's encryption key differs from your own "
            "profile's (Chrome's app-bound cookie encryption on Windows does this). The copy would be signed "
            "out of every site. To browse signed in, start your browser with a debugging port and attach it "
            "with /browser connect, or turn the toggle off.")


def _drop_stale_snapshots(browser_name: str, source: str, choice: RealProfileChoice) -> None:
    """Delete the copied logins of browsers/profiles no longer chosen. Never under a live browser: another
    Hermes process may still drive one, and its copy goes on a later launch instead. Never raises: the browser
    just launched is good, whatever is left behind. Nor when ``choice`` is no longer what config.yaml says: the
    copies left over may be the ones now chosen."""
    from browser.launcher import unused_profile
    from hermes_cli.browser_connect import (
        confirmed_real_profile_settings, delete_real_profile_snapshot, real_profile_choice_in,
        stale_real_profile_snapshots)

    def unwanted() -> bool:
        saved = confirmed_real_profile_settings()
        return bool(saved and saved.get("use_real_profile")) and real_profile_choice_in(saved) == choice

    try:
        stale_dirs = stale_real_profile_snapshots(browser_name, source)
    except OSError as exc:
        logger.debug("real-profile: could not look for unused snapshots: %s", exc)
        return
    for stale in stale_dirs:
        try:
            with unused_profile(stale) as unused:
                if unused:
                    if not delete_real_profile_snapshot(stale, unwanted):
                        return
                    logger.info("real-profile: removed unused snapshot %s", stale)
        except OSError as exc:
            logger.debug("real-profile: could not remove unused snapshot %s: %s", stale, exc)


def served_choice(cdp_url: str) -> Optional[RealProfileChoice]:
    """The settings the real-profile browser at ``cdp_url`` was started for; None when it is not the current one."""
    served = _running.get(real_profile_key())
    return served.choice if served is not None and served.cdp_url == cdp_url else None


def running_real_profile(choice: RealProfileChoice) -> Optional[tuple[str, str]]:
    """``(browser, source profile)`` of this process's real-profile browser while it serves ``choice``, else None."""
    from browser.launcher import get_browser
    key = real_profile_key()
    served, browser = _running.get(key), get_browser(key)
    if served is None or browser is None or browser.cdp_url != served.cdp_url or served.choice != choice:
        return None
    return served.identity


def superseded_copy_endpoints() -> set[str]:
    """``host:port`` of browsers still running on copies of profiles this process does not use now (another Hermes
    process keeps one alive): a harness daemon left on one refuses every call for the browser now chosen."""
    from browser.launcher import _read_devtools_file
    from hermes_cli.browser_connect import (
        RealProfileSettingsUnreadable, real_profile_choice, stale_real_profile_snapshots)
    try:
        identity = running_real_profile(real_profile_choice()) or ("", "")
        found = [_read_devtools_file(path) for path in stale_real_profile_snapshots(*identity)]
    except (RealProfileSettingsUnreadable, OSError) as exc:
        logger.debug("real-profile: could not look for superseded browsers: %s", exc)
        return set()
    return {f"127.0.0.1:{endpoint[0]}" for endpoint in found if endpoint}


def _launch(browser_name: str, source: str) -> tuple[Optional[str], Optional[str]]:
    from hermes_cli.browser_connect import (
        _snapshot_source, _unknown_copy_error, chromium_executable, real_profile_copy_dir, snapshot_real_profile)
    from browser.launcher import launch_chromium
    from browser.session import ensure_screen_for_headed_chromium
    real_binary = chromium_executable(browser_name)
    if real_binary is None:
        return None, f"{_RP}the real browser binary for '{browser_name}' could not be found. Reinstall it or turn the toggle off."
    snapshot_failure: list[str] = []
    copied_cookies: list[int] = []
    try:
        copy_dir = real_profile_copy_dir(browser_name, source)
    except OSError as exc:
        return None, f"{_RP}{_unknown_copy_error(exc)}"

    def overlay() -> Optional[str]:
        # The snapshot overlay rewrites Cookies / Login Data, so it runs inside the launcher's cross-process
        # step on the copy dir: never beside another process's copy, never under a live copy-browser (maybe
        # from an earlier Hermes process; the launcher ATTACHES to that one instead).
        copied, err = snapshot_real_profile(browser_name, choice=(browser_name, source), dst=copy_dir)
        if err or not copied:
            snapshot_failure.append(_snapshot_error(err))
            return snapshot_failure[0]
        copied_cookies.append(_snapshot_cookie_rows(copied))
        return None

    def jar_survived(launched) -> Optional[str]:
        # Inside the launcher's step too: another process must not attach to a copy that lost its cookies.
        if not copied_cookies or not copied_cookies[0]:
            return None
        live = _live_cookie_count(launched.cdp_url)
        if live is None or live >= copied_cookies[0] * _MIN_SURVIVING_COOKIE_SHARE:
            return None
        logger.warning("real-profile: %s deleted the snapshot's cookies at startup (%d of %d left)",
                       browser_name, live, copied_cookies[0])
        snapshot_failure.append(_purged_copy_error(browser_name, copy_dir, copied_cookies[0], live))
        return snapshot_failure[0]

    ensure_screen_for_headed_chromium()
    # The copy must resolve the SAME OS keyring backend as the live profile, else it cannot decrypt the
    # mirrored cookies and Chromium deletes them at startup (#141241): a Hermes started outside the
    # user's desktop session carries none of its markers, so fill them in from the login session.
    from browser.session import build_browser_env
    env = build_browser_env()
    for name, value in desktop_session_env().items():
        if not env.get(name):
            env[name] = value
            logger.info("real-profile: launch carries %s=%s from the login session", name, value)
    launched, err = launch_chromium(real_profile_key(), executable=real_binary,
                                    user_data_dir=copy_dir, ephemeral=False, env=env,
                                    extra_args=_REAL_PROFILE_EXTRA_FLAGS, timeout=30.0, sandbox_bypass=False,
                                    prepare=overlay, verify=jar_survived)
    if launched is None:
        return None, snapshot_failure[0] if snapshot_failure else f"{_RP}the real-profile browser failed to start: {err}"
    try:
        holds = _snapshot_source(copy_dir)
    except OSError as exc:
        terminate_real_profile_browser()
        return None, f"{_RP}{_unknown_copy_error(exc)}"
    if holds != source:  # attached to the one dir an older Hermes keeps, now another profile's
        terminate_real_profile_browser()
        return None, f"{_RP}another Hermes process is using the copy in {copy_dir} for a different profile. Retry."
    logger.info("real-profile browser ready for %s at %s (%s)", browser_name, launched.http_url, launched.user_data_dir)
    return launched.cdp_url, None


def real_profile_cdp() -> tuple[Optional[str], Optional[str]]:
    """``(cdp_url, error)`` for consented real-profile browsing.

    Snapshot → launch the real binary on the copy (or attach to the one already running) → its CDP URL.
    ``(None, message)`` when it can't (callers fall back to a fresh browser and report the message);
    ``(None, None)`` when consent is off. Raises ``RealProfileSettingsChanged`` when they were saved meanwhile."""
    from hermes_cli.browser_connect import (
        ENGINE_CONFLICT, RealProfileSettingsChanged, RealProfileSettingsUnreadable, _resolve_source_profile, real_profile_choice_in,
        real_profile_data_dir, real_profile_settings, resolve_real_profile_browser)
    try:
        if not real_profile_consented():
            return _consent_revoked()
    except RealProfileSettingsChanged:
        raise
    except RealProfileSettingsUnreadable as exc:
        return None, f"The user's browser profile can't be used: {exc}"
    # Lightpanda cannot load a Chromium profile; checked before default-browser detection so a host with no
    # Chromium default still reports the actionable engine conflict.
    from browser.lightpanda import using_lightpanda_engine
    if using_lightpanda_engine():
        return None, f"{_RP}{ENGINE_CONFLICT}, or turn the toggle off."
    lock = _home_lock()
    if not lock.acquire(timeout=_LOCK_TIMEOUT_S):
        return None, (_RP + "the real-profile browser is already being prepared by another call that has not "
                      "finished. Retry after that call completes, or restart Hermes if it was abandoned.")
    try:
        from browser.launcher import get_browser
        # Switch and choice from one read: a file emptied since the check above would name the default profile.
        saved = real_profile_settings()
        if not saved.get("use_real_profile"):
            raise RealProfileSettingsChanged
        key, choice = real_profile_key(), real_profile_choice_in(saved)
        running = get_browser(key)
        if running is not None:
            if running_real_profile(choice):
                return running.cdp_url, None
            logger.info("real-profile: the chosen browser or profile changed; restarting the real-profile browser")
            terminate_real_profile_browser()
        browser_name, refused = resolve_real_profile_browser(choice=choice)
        if refused:
            return None, f"{_RP}{refused}"
        unsupported = _unsupported_reason(browser_name)
        if unsupported:
            return None, unsupported
        assert browser_name is not None  # _unsupported_reason names it
        # Resolved once, here: the user's own browser may move "last used" while this launches.
        source, refused = _resolve_source_profile(real_profile_data_dir(browser_name) or "", choice)
        if refused or not source:
            return None, f"{_RP}{refused}"
        cdp_url, err = _launch(browser_name, source)
        if cdp_url:
            _running[key] = ServedProfile(cdp_url, choice, (browser_name, source))
            _drop_stale_snapshots(browser_name, source, choice)
        return cdp_url, err
    except RealProfileSettingsChanged:
        raise
    except RealProfileSettingsUnreadable as exc:
        return None, f"{_RP}{exc}"
    finally:
        lock.release()
