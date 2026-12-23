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
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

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
# Launcher key -> the ``(browser, profile)`` settings its running browser was started for (guarded by the
# home's launch lock). Settings, not what they resolved to: an unpinned browser keeps running when the user
# merely switches profile in their own browser, but a changed choice must never be served the old identity.
_running_choice: dict[str, RealProfileChoice] = {}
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


def real_profile_fallback_note(err: str) -> str:
    """Tool-result note when the real profile can't load and a fresh browser serves instead: the browser keeps
    working (a consented user is never left with no browser), and the model is told it is signed out."""
    return (f"{err} Using a fresh browser without the user's logins for this session instead; "
            "tell the user if the task needs their accounts.")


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


def _consent_revoked() -> tuple[None, None]:
    """Consent off: stop the copy-browser and delete the snapshot store (copies of cookies/logins), so
    revoking consent actually removes the credential copies."""
    terminate_real_profile_browser()
    try:
        from hermes_cli.browser_connect import cleanup_real_profile_snapshots
        cleanup_real_profile_snapshots()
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


def _drop_stale_snapshots(keep: str) -> None:
    """Delete the copied logins of browsers/profiles no longer chosen. Never under a live browser: another
    Hermes process may still drive one, and its copy goes on a later launch instead."""
    from browser.launcher import unused_profile
    from hermes_cli.browser_connect import delete_real_profile_snapshot, stale_real_profile_snapshots
    for stale in stale_real_profile_snapshots(keep):
        try:
            with unused_profile(stale) as unused:
                if unused:
                    delete_real_profile_snapshot(stale)
                    logger.info("real-profile: removed unused snapshot %s", stale)
        except OSError as exc:
            logger.debug("real-profile: could not remove unused snapshot %s: %s", stale, exc)


def _adopt_matching_snapshot(browser_name: str, copy_dir: str, choice: RealProfileChoice) -> None:
    """Move an idle copy of the same source profile to ``copy_dir`` when that has none yet, so setting or clearing
    a pin (or updating Hermes) keeps the copy, its site data, and a login source while the user's browser is open.
    Runs inside the launcher's step on ``copy_dir``, whose lock is already held: only the other copy's is taken."""
    from browser.launcher import unused_profile
    from hermes_cli.browser_connect import (
        _SNAPSHOT_DONE_MARKER, _resolve_source_profile, matching_real_profile_snapshot, real_profile_data_dir)
    if os.path.isfile(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER)):
        return
    source, _ = _resolve_source_profile(real_profile_data_dir(browser_name) or "", choice)
    match = matching_real_profile_snapshot(browser_name, source, copy_dir) if source else None
    if match is None:
        return
    try:
        with unused_profile(match) as unused:
            if unused:
                shutil.rmtree(copy_dir, ignore_errors=True)  # an unfinished copy
                os.rename(match, copy_dir)
                logger.info("real-profile: reusing the copy %s as %s", match, copy_dir)
    except OSError as exc:
        logger.debug("real-profile: could not reuse the copy %s: %s", match, exc)


def superseded_copy_endpoints() -> set[str]:
    """``host:port`` of browsers still running on copies the current choice does not use (another Hermes process
    keeps one alive): a harness daemon left on one refuses every call for the browser now chosen."""
    from browser.launcher import _read_devtools_file
    from hermes_cli.browser_connect import (
        real_profile_choice, real_profile_copy_dir, resolve_real_profile_browser, stale_real_profile_snapshots)
    choice = real_profile_choice()
    browser_name, _ = resolve_real_profile_browser(choice=choice)
    current = real_profile_copy_dir(browser_name, choice[1]) if browser_name else ""
    found = (_read_devtools_file(path) for path in stale_real_profile_snapshots(current))
    return {f"127.0.0.1:{endpoint[0]}" for endpoint in found if endpoint}


def _launch(browser_name: str, choice: RealProfileChoice) -> tuple[Optional[str], Optional[str]]:
    from hermes_cli.browser_connect import chromium_executable, real_profile_copy_dir, snapshot_real_profile
    from browser.launcher import launch_chromium
    from browser.session import ensure_screen_for_headed_chromium
    real_binary = chromium_executable(browser_name)
    if real_binary is None:
        return None, f"{_RP}the real browser binary for '{browser_name}' could not be found. Reinstall it or turn the toggle off."
    snapshot_failure: list[str] = []
    copied_cookies: list[int] = []
    copy_dir = real_profile_copy_dir(browser_name, choice[1])

    def overlay() -> Optional[str]:
        # The snapshot overlay rewrites Cookies / Login Data, so it runs inside the launcher's cross-process
        # step on the copy dir: never beside another process's copy, never under a live copy-browser (maybe
        # from an earlier Hermes process; the launcher ATTACHES to that one instead).
        _adopt_matching_snapshot(browser_name, copy_dir, choice)
        copied, err = snapshot_real_profile(browser_name, choice=choice)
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
    launched, err = launch_chromium(real_profile_key(), executable=real_binary,
                                    user_data_dir=copy_dir, ephemeral=False,
                                    extra_args=_REAL_PROFILE_EXTRA_FLAGS, timeout=30.0, sandbox_bypass=False,
                                    prepare=overlay, verify=jar_survived)
    if launched is None:
        return None, snapshot_failure[0] if snapshot_failure else f"{_RP}the real-profile browser failed to start: {err}"
    logger.info("real-profile browser ready for %s at %s (%s)", browser_name, launched.http_url, launched.user_data_dir)
    _drop_stale_snapshots(copy_dir)
    return launched.cdp_url, None


def real_profile_cdp() -> tuple[Optional[str], Optional[str]]:
    """``(cdp_url, error)`` for consented real-profile browsing.

    Snapshot → launch the real binary on the copy (or attach to the one already running) → its CDP URL.
    ``(None, message)`` when it can't (callers fall back to a fresh browser and report the message);
    ``(None, None)`` when consent is off."""
    from browser.session_cloud import use_real_profile
    if not use_real_profile():
        return _consent_revoked()
    # Lightpanda cannot load a Chromium profile; checked before default-browser detection so a host with no
    # Chromium default still reports the actionable engine conflict.
    from browser.lightpanda import using_lightpanda_engine
    if using_lightpanda_engine():
        return None, (_RP + "browser.engine is set to 'lightpanda', which cannot load a real Chromium profile. "
                      "Set browser.engine to 'auto' to use real-profile browsing, or turn the toggle off.")
    lock = _home_lock()
    if not lock.acquire(timeout=_LOCK_TIMEOUT_S):
        return None, (_RP + "the real-profile browser is already being prepared by another call that has not "
                      "finished. Retry after that call completes, or restart Hermes if it was abandoned.")
    try:
        from browser.launcher import get_browser
        from hermes_cli.browser_connect import real_profile_choice, resolve_real_profile_browser
        key, choice = real_profile_key(), real_profile_choice()
        running = get_browser(key)
        if running is not None:
            if _running_choice.get(key) == choice:
                return running.cdp_url, None
            logger.info("real-profile: the chosen browser or profile changed; restarting the real-profile browser")
            terminate_real_profile_browser()
        browser_name, refused = resolve_real_profile_browser(choice=choice)
        if refused:
            return None, f"{_RP}{refused}"
        unsupported = _unsupported_reason(browser_name)
        if unsupported:
            return None, unsupported
        if browser_name and choice[1]:  # before the launcher touches a copy dir named after it
            from hermes_cli.browser_connect import _resolve_source_profile, real_profile_data_dir
            _, refused = _resolve_source_profile(real_profile_data_dir(browser_name) or "", choice)
            if refused:
                return None, f"{_RP}{refused}"
        cdp_url, err = _launch(browser_name, choice)
        if cdp_url:
            _running_choice[key] = choice
        return cdp_url, err
    finally:
        lock.release()
