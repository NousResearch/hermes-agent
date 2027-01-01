"""The real browser profile's saved passwords as a READ-ONLY vault login source (``browser:``).

Enabled exactly when ``browser.use_real_profile`` is on — the same consent that already copies the
user's real Chrome/Brave profile (cookies AND ``Login Data``) for the agent's browser and that
PR #150283 used to carry the real-profile cookies into the Desktop in-app browser. This backend
carries the saved PASSWORDS in the same way: the entries appear in the in-app Browser bar's
key-button picker alongside the Hermes vault / Bitwarden / 1Password sources and fill password-blind
on click.

There is no decryption code here, and no new consent key. The reads go over CDP against the
already-running real-profile browser (``browser.real_profile_logins``):

- ``list_items`` → origin + username only, read from the plaintext columns of the profile's snapshot
  ``Login Data`` (never the encrypted password).
- ``resolve_password`` → the browser autofills the saved password on the credential's own origin and
  Hermes reads it back over CDP at fill time (the browser decrypts its OWN store). The value is
  resolved server-side only, never listed, never logged; the fill tool registers it with the
  redaction boundary like every other vault fill.

Read-only: no ``add``/``remove``. Per Teknium's ruling this adds NO restriction on the agent's own
browser — it only makes the saved logins visible and fillable.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from agent.vault_backends.base import LoginBackend
from agent.vault_store import VaultItemMeta, normalize_origin

logger = logging.getLogger(__name__)


class BrowserProfileLoginBackend(LoginBackend):
    name = "browser"
    display_name = "Browser profile"
    prefix = "browser:"
    needs_unlock = False  # the real browser already decrypts its own store; no master password.

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        # Name the detected browser so the picker shows e.g. "Browser profile — Chrome".
        self.display_name = f"Browser profile — {self._browser_label()}"

    # ── detection / snapshot location ─────────────────────────────────────────────────────────────

    @staticmethod
    def _identity() -> tuple[Optional[str], Optional[str]]:
        """``(browser, source profile)`` the next browser call uses: the running browser's, else what is chosen;
        None for what is unknown or what every launch refuses."""
        from browser.lightpanda import using_lightpanda_engine
        from browser.session_real_profile import _unsupported_reason, running_real_profile
        from hermes_cli.browser_connect import (
            RealProfileSettingsUnreadable, _resolve_source_profile, chromium_executable, real_profile_choice,
            real_profile_data_dir, resolve_real_profile_browser)
        if using_lightpanda_engine():
            return None, None
        try:
            choice = real_profile_choice()
        except RealProfileSettingsUnreadable as exc:
            logger.debug("real-profile logins: %s", exc)
            return None, None
        if (running := running_real_profile(choice)) is not None:
            return running
        browser = resolve_real_profile_browser(choice=choice)[0]
        if not browser or _unsupported_reason(browser) or chromium_executable(browser) is None:
            return None, None
        src = real_profile_data_dir(browser)
        return browser, _resolve_source_profile(src, choice)[0] if src else None

    def _browser_label(self) -> str:
        from hermes_cli.browser_connect import browser_label
        return browser_label(self._identity()[0] or "Chromium")

    def _ready_copy(self) -> Optional[str]:
        """The completed copy of the chosen profile, when it holds a ``Login Data``. A copy that is being built or
        deleted has no done marker, so it is never read as anybody's."""
        from hermes_cli.browser_connect import _snapshot_source, real_profile_copy_dir
        browser, source = self._identity()
        if not browser or not source:
            return None
        try:
            copy_dir = real_profile_copy_dir(browser, source)
            holds = _snapshot_source(copy_dir)
        except OSError as exc:
            logger.debug("real-profile logins: whose copy it is can't be read: %s", exc)
            return None
        return copy_dir if holds == source and self._login_data_present(copy_dir) else None

    def _ensure_snapshot(self) -> Optional[str]:
        """``_ready_copy()``, prepared first when there is none: a source just turned on, or a profile just picked,
        would otherwise list empty and the user could never select a login to initialise it. That goes through the
        lifecycle a fill uses (``real_profile_cdp()``), which is idempotent and shared per profile. ``None`` when
        consent is off or no copy can be made."""
        copy_dir = self._ready_copy()
        if copy_dir:
            return copy_dir
        try:
            from browser.session_real_profile import real_profile_cdp
            real_profile_cdp()
        except Exception as exc:  # health: allow BLE001 -- listing must never raise; a later fill surfaces the real error
            logger.debug("real-profile logins: snapshot preparation failed: %s", exc)
        return self._ready_copy()

    @staticmethod
    def _copy_version(copy_dir: str) -> Optional[tuple[int, Optional[str]]]:
        """Changes when the copy is refreshed or replaced; None while it is not complete (its deletion removes the
        marker first)."""
        from hermes_cli.browser_connect import _SNAPSHOT_DONE_MARKER, _snapshot_source
        try:
            return os.stat(os.path.join(copy_dir, _SNAPSHOT_DONE_MARKER)).st_mtime_ns, _snapshot_source(copy_dir)
        except OSError:
            return None

    def _read_logins(self) -> list[dict[str, str]]:
        """The snapshot's login metadata, read again when the copy was replaced or deleted meanwhile. Not under
        the copy's lock, so a completed copy lists while a launch refreshes it; only a first copy is waited for."""
        from browser.real_profile_logins import read_login_metadata
        for _attempt in range(3):
            copy_dir = self._ensure_snapshot()
            if not copy_dir:
                return []
            version = self._copy_version(copy_dir)
            # Checked after the version is taken: an older Hermes may put another profile in the dir they share, and
            # a version taken from that one would vouch for it.
            if self._ready_copy() != copy_dir:
                continue
            rows = read_login_metadata(copy_dir)
            if version is not None and self._copy_version(copy_dir) == version:
                return rows
        return []

    @staticmethod
    def _login_data_present(copy_dir: str) -> bool:
        from browser.real_profile_logins import login_data_present
        return login_data_present(copy_dir)

    def _handle(self, nav_url: str, username: str) -> str:
        # Opaque handle: prefix + saved-login URL + "\x1f" + username. The URL (path preserved) and
        # username are metadata (the agent already sees them in list output), so no secret is encoded
        # here. The full URL is carried, not just the origin, so a login saved at
        # ``https://example.com/account/login`` is resolved on that page, not the bare root.
        return f"{self.prefix}{nav_url}\x1f{username}"

    def _split(self, handle: str) -> tuple[str, str]:
        body = handle[len(self.prefix):]
        nav_url, _, username = body.partition("\x1f")
        return nav_url, username

    # ── LoginBackend contract ──────────────────────────────────────────────────────────────────────

    def list_items(self) -> list[VaultItemMeta]:
        from agent.vault_store import VaultError
        out: list[VaultItemMeta] = []
        for row in self._read_logins():
            nav_url = row["origin_url"].strip()
            try:
                origin = normalize_origin(nav_url)
            except VaultError:
                continue
            if not origin or not origin.startswith(("http://", "https://")):
                continue  # fill targets are web pages; app/extension origins never widen the set
            # The RAW saved username (whitespace preserved) is what the browser autofills and what
            # resolve must match against, so the handle carries it verbatim. Stripping it here (then
            # matching exactly on resolve) would turn a saved ' bob ' into 'bob' and never match the
            # autofilled ' bob '. A stripped copy is used only for the human-facing label/identifier.
            raw_username = row["username"]
            display_username = raw_username.strip() or None
            out.append(VaultItemMeta(
                # The handle carries the full saved URL (path preserved) so resolution opens the exact
                # sign-in page AND the raw saved username for the resolve-time account match, while
                # ``origin``/``allowed_origins`` stay the normalized origin the fill tool's
                # exact-origin guard checks against.
                id=self._handle(nav_url, raw_username), kind="login",
                label=f"{origin.split('://', 1)[-1]}" + (f" ({display_username})" if display_username else ""),
                origin=origin, created_at="",
                # ``identifier`` is NOT display-only: the Desktop key button writes ``meta.identifier``
                # into the page's username field, so it must carry the RAW saved username actually
                # filled — a saved ' bob ' fills as ' bob ', not the stripped 'bob' (a different
                # account). Only the human-facing ``label`` uses the stripped copy.
                identifier_type="username" if raw_username else None, identifier=raw_username or None,
                allowed_origins=(origin,)))
        return out

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        return next((m for m in self.list_items() if m.id == handle), None)

    def resolve_password(self, handle: str) -> str:
        nav_url, username = self._split(handle)
        from agent.vault_store import VaultError
        try:
            origin = normalize_origin(nav_url)
        except VaultError:
            origin = nav_url
        from browser.session_real_profile import real_profile_cdp
        cdp_url, err = real_profile_cdp()
        if cdp_url is None:
            raise RuntimeError(err or "real-profile browsing is off; cannot resolve the saved password")
        from browser.real_profile_logins import resolve_login_password
        # nav_url opens the exact saved sign-in page (path preserved); origin is the origin the final
        # page must still be on after any redirect before the autofilled value is accepted.
        password = resolve_login_password(cdp_url, nav_url, origin, username)
        if not password:
            raise RuntimeError(
                "The browser did not autofill a saved password for this login. It may have been "
                "removed, need a chooser (several accounts on this site), redirect off its origin, or "
                "be unavailable in this session. Save it to the Hermes vault, or sign in in the browser.")
        return password
