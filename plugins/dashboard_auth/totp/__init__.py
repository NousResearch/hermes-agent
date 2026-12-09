"""TotpAuthProvider — 6-digit authenticator-code dashboard auth (RFC 6238, no OAuth IDP).

Login reuses the password endpoint: the form POSTs the 6-digit code in the ``password``
field (``complete_password_login``); username is ignored. Codes are HMAC-SHA1 over
30-second steps (stdlib only), accepted within a ±1 step window for clock skew, and
replay-protected: a counter that was already accepted is never accepted again.

Sessions are stateless HMAC-signed tokens exactly like the ``basic`` provider's, but
bound to the TOTP seed, and they carry a sliding inactivity timeout: the provider keeps
``sid -> {last, until}`` (persisted under ``dashboard_auth/totp-activity.json`` so it
survives restarts) and ``verify_session`` / ``refresh_session`` fail once the deadline
passes. The deadline only advances when the auth middleware reports a request that
carried real user interaction (``X-Hermes-User-Active`` — the SPA attaches it only when
the user typed/clicked/scrolled within the last minute), so background SPA polling and
long-lived SSE/WS connections do NOT keep an idle browser signed in. Logout revokes the
login's sid exactly like ``basic``.

Remembered devices (``trust_tiers``): the browser a sign-in comes from is named by a random
device cookie (``hermes_device``, minted by the login route and handed to
``complete_password_login`` as ``device_id``). Every sign-in is counted per device, and a
device that signs in often enough is remembered longer — a session minted on it cannot go
idle before its trust deadline even if the browser sits untouched, and its refresh token
lasts as long. The default ladder: 2 sign-ins within a day -> 3 days, 3 within 5 days -> a
week, 5 within a month -> 3 months, each counted from the last sign-in (windows are
rolling, not calendar-bound; the longest tier earned wins). Devices are counted
independently — two browsers on one machine, or a phone and a laptop, each earn their own
trust — and a sign-in never ends another device's session; logout ends only the session
presented. Trust never authenticates: a code is still needed to sign in; it only decides
how long that sign-in is remembered.

Config (``dashboard.totp`` in config.yaml; see ``_settings``): ``secret`` is the base32 TOTP
seed (or ``HERMES_DASHBOARD_TOTP_SECRET``); ``signing_secret`` signs session tokens
(base64/hex/raw; or ``HERMES_DASHBOARD_TOTP_SIGNING_SECRET``; random per-process when unset);
``idle_timeout_seconds`` (default 1800). ``trust_tiers`` is a list of
``[min_logins, window_seconds, trust_seconds]`` — an empty list or ``trust_enabled: false``
turns remembering off. Provision/rotate with
``hermes webapp totp``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

from hermes_cli.dashboard_auth import DashboardAuthProvider, InvalidCredentialsError, RefreshExpiredError, Session
from hermes_constants import get_hermes_home
from plugins.dashboard_auth._shared import (
    NonInteractiveMixin, SkipRegistration, load_config_section, register_provider, resolve_env_or_cfg)
from utils import atomic_json_write, read_json_or_empty

logger = logging.getLogger(__name__)
_TAG = "dashboard-auth-totp"

_TOTP_STEP_SECONDS = 30
_TOTP_DIGITS = 6
_TOTP_WINDOW = 1  # accept one step either side for phone/server clock skew
_DEFAULT_IDLE_TIMEOUT_SECONDS = 30 * 60
_DEFAULT_TTL_SECONDS = 12 * 60 * 60
_REFRESH_TTL_SECONDS = 30 * 24 * 60 * 60
_SIG_LEN = hashlib.sha256().digest_size

_DAY = 24 * 60 * 60
#: ``(min_logins, window_seconds, trust_seconds)``: a device with ``min_logins`` sign-ins within
#: ``window_seconds`` is remembered for ``trust_seconds`` from its latest sign-in.
_DEFAULT_TRUST_TIERS: tuple[tuple[int, int, int], ...] = (
    (2, 1 * _DAY, 3 * _DAY),      # twice in a day -> 3 days
    (3, 5 * _DAY, 7 * _DAY),      # three times in 5 days -> a week
    (5, 30 * _DAY, 90 * _DAY),    # five times in a month -> 3 months
)
#: A remembered session's refresh token outlives its trust window by this much, so a refresh
#: started just before the deadline still yields a usable session (the idle check caps it anyway).
_TRUST_REFRESH_MARGIN_SECONDS = 1 * _DAY
_MAX_LOGINS_PER_DEVICE = 50

# sid -> {"last": activity epoch, "until": trust deadline}, and did -> {"logins": [...],
# "trust_until": ...}, persisted so both survive restarts; the last accepted TOTP counter is
# stored beside them so a code cannot be replayed across restarts.
_STATE_PATH = Path("dashboard_auth") / "totp-activity.json"
_STATE_FLUSH_MIN_INTERVAL = 60  # seconds between disk writes while activity streams in

LAST_SKIP_REASON: str = ""


# ---- TOTP (RFC 6238) ----

def generate_totp_secret() -> str:
    """A new 160-bit base32 seed (RFC 4648, no padding) — the manual-entry key for
    authenticator apps. 160 bits is what Google Authenticator & co. use."""
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def totp_code(secret_b32: str, *, at: Optional[int] = None, step: int = _TOTP_STEP_SECONDS,
              digits: int = _TOTP_DIGITS) -> str:
    """The RFC 6238 code for ``secret_b32`` at time ``at`` (default: now)."""
    key = base64.b32decode(secret_b32.upper() + "=" * (-len(secret_b32) % 8))
    counter = int((time.time() if at is None else at) // step)
    digest = hmac.new(key, counter.to_bytes(8, "big"), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    value = (int.from_bytes(digest[offset:offset + 4], "big") & 0x7FFFFFFF) % (10 ** digits)
    return f"{value:0{digits}d}"


def _verify_code(secret_b32: str, code: str, last_used_counter: int, *, now: Optional[int] = None) -> Optional[int]:
    """The matched counter, or None. Constant-time compare per candidate; the caller
    rejects counters ``<= last_used_counter`` so an accepted code can never be replayed."""
    code = code.strip().replace(" ", "")
    if not code.isdigit() or len(code) != _TOTP_DIGITS:
        return None
    now = int(time.time()) if now is None else now
    current = now // _TOTP_STEP_SECONDS
    key = base64.b32decode(secret_b32.upper() + "=" * (-len(secret_b32) % 8))
    matched: Optional[int] = None
    for counter in range(current - _TOTP_WINDOW, current + _TOTP_WINDOW + 1):
        digest = hmac.new(key, counter.to_bytes(8, "big"), hashlib.sha1).digest()
        offset = digest[-1] & 0x0F
        candidate = (int.from_bytes(digest[offset:offset + 4], "big") & 0x7FFFFFFF) % (10 ** _TOTP_DIGITS)
        if hmac.compare_digest(f"{candidate:0{_TOTP_DIGITS}d}", code):
            matched = counter
    return None if matched is None or matched <= last_used_counter else matched


# ---- Token signing (stateless HMAC-signed blobs; mirrors plugins.dashboard_auth.basic) ----

def _sign(payload: dict, secret: bytes) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode()
    sig = hmac.new(secret, raw, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(raw + sig).decode()


def _unsign(token: str, secret: bytes, kind: str) -> Optional[dict]:
    try:
        blob = base64.urlsafe_b64decode(token.encode())
        if len(blob) <= _SIG_LEN:
            return None
        raw, sig = blob[:-_SIG_LEN], blob[-_SIG_LEN:]
        expected = hmac.new(secret, raw, hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(raw)
    except (ValueError, TypeError, KeyError):  # not base64, bad JSON, or a non-mapping payload
        return None
    if payload.get("kind") != kind or payload.get("exp", 0) <= int(time.time()):
        return None
    return payload


# ---- Trust tiers ----

def _norm_rec(value) -> Optional[dict]:
    """A session's activity record as ``{"last": int, "until": int}``. Accepts the older
    ``sid: epoch`` shape (no trust deadline); anything else is dropped."""
    if isinstance(value, dict):
        return {"last": int(value.get("last", 0) or 0), "until": int(value.get("until", 0) or 0)}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"last": int(value), "until": 0}
    return None


def _norm_device(value) -> Optional[dict]:
    if not isinstance(value, dict):
        return None
    logins = [int(ts) for ts in (value.get("logins") or []) if isinstance(ts, (int, float)) and not isinstance(ts, bool)]
    return {"logins": sorted(logins), "trust_until": int(value.get("trust_until", 0) or 0)}


def _norm_tiers(raw) -> tuple[tuple[int, int, int], ...]:
    """``[[min_logins, window_seconds, trust_seconds], ...]`` from config (a list) or env (JSON
    text). Unparseable entries are dropped; ``None``/``True`` means the default ladder, ``False``
    or ``[]`` turns remembering off."""
    if raw is None or raw == "" or raw is True:
        return _DEFAULT_TRUST_TIERS
    if raw is False:
        return ()
    items = raw
    if isinstance(raw, str):
        try:
            items = json.loads(raw)
        except ValueError:
            return ()
    tiers: list[tuple[int, int, int]] = []
    for item in items if isinstance(items, (list, tuple)) else ():
        try:
            parts = item if isinstance(item, (list, tuple)) else str(item).replace(":", ",").split(",")
            min_logins, window, trust = (int(str(part).strip()) for part in parts)
        except (ValueError, TypeError):
            continue
        if min_logins > 0:
            tiers.append((min_logins, max(60, window), max(60, trust)))
    return tuple(tiers)


def _norm_bool(raw, default: bool) -> bool:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


# ---- Provider ----

class TotpAuthProvider(NonInteractiveMixin, DashboardAuthProvider):
    """TOTP-code provider with stateless HMAC-signed sessions, a sliding idle timeout and
    remembered devices."""

    name = "totp"
    display_name = "Authenticator code"
    supports_password = True
    # The login page renders a single 6-digit field for providers with this marker.
    credential_form = "totp"
    # The login route attributes each sign-in to the browser's device cookie and passes it as
    # ``complete_password_login(device_id=...)``; see the module docstring.
    supports_device_trust = True
    # Used refresh tokens stay valid (stateless), so logout must reach the sid check —
    # same reasoning as the basic provider.
    refresh_reuse_detection = False
    _NOT_INTERACTIVE = "TotpAuthProvider is code-only; use complete_password_login."
    _NO_START_LOGIN = (
        "TotpAuthProvider has no OAuth redirect flow. The login page POSTs the "
        "6-digit code to /auth/password-login instead.")

    def __init__(self, *, secret: str, signing_secret: bytes,
                 idle_timeout_seconds: int = _DEFAULT_IDLE_TIMEOUT_SECONDS,
                 ttl_seconds: int = _DEFAULT_TTL_SECONDS,
                 trust_tiers: Sequence[tuple[int, int, int]] = _DEFAULT_TRUST_TIERS) -> None:
        if not secret:
            raise ValueError("secret must be non-empty")
        # Fail fast on a malformed seed so the operator sees it at startup, not at login.
        try:
            base64.b32decode(secret.upper() + "=" * (-len(secret) % 8))
        except Exception as exc:
            raise ValueError(f"secret is not valid base32: {exc}") from exc
        if len(signing_secret) < 16:
            raise ValueError("signing_secret must be at least 16 bytes")
        self._seed = secret.upper()
        # Tokens are bound to the seed: rotating it (hermes webapp totp) ends every session.
        self._signing = hmac.new(
            signing_secret, b"hermes-dashboard-totp-session\0" + self._seed.encode(),
            hashlib.sha256).digest()
        self._idle_timeout = max(60, int(idle_timeout_seconds))
        self._ttl = max(60, int(ttl_seconds))
        self._trust_tiers = _norm_tiers(trust_tiers)
        # Logins older than the widest window can no longer earn a tier, so they are not kept.
        self._trust_horizon = max((window for _, window, _ in self._trust_tiers), default=0)
        self._state_path = get_hermes_home() / _STATE_PATH
        self._lock = threading.RLock()
        self._state: dict = {"activity": {}, "devices": {}, "counter": 0}
        self._state_loaded = False
        self._last_flush = 0.0

    # ---- password login (the "password" is the 6-digit code) -----------------

    def complete_password_login(self, *, username: str, password: str, device_id: str = "") -> Session:
        """Verify the code and mint a session attributed to browser device *device_id* (empty for a
        native sign-in, which is never remembered). The sign-in is counted toward that device's
        trust ladder before the tier is read, so the sign-in that completes a tier is remembered."""
        with self._lock:
            self._load_state()
            matched = _verify_code(self._seed, password, int(self._state.get("counter", 0)))
            if matched is None:
                raise InvalidCredentialsError("invalid or expired code")
            self._state["counter"] = matched
            trust_until = self._record_login(device_id)
            session = self._mint_session("totp", did=device_id, trust_until=trust_until)
            self._touch(self._sid_of(session.access_token), until=trust_until, flush=True)
            return session

    # ---- session lifecycle ----------------------------------------------------

    def verify_session(self, *, access_token: str) -> Optional[Session]:
        payload = _unsign(access_token, self._signing, "access")
        if payload is None or self._is_revoked(payload) or self._is_idle(payload):
            return None
        return self._session(str(payload.get("sub", "totp")), int(payload["exp"]), access_token, "")

    def refresh_session(self, *, refresh_token: str) -> Session:
        if not refresh_token:
            raise RefreshExpiredError("no refresh token present in session")
        payload = _unsign(refresh_token, self._signing, "refresh")
        if payload is None or self._is_revoked(payload) or self._is_idle(payload):
            raise RefreshExpiredError("refresh token expired, idle or invalid")
        sid = str(payload["sid"])
        did = str(payload.get("did") or "")
        with self._lock:
            # The new session inherits the login's device and the trust now on record for it (a
            # later sign-in on the same device may have extended it). The rotation itself is not
            # activity — a background poll's refresh must not keep an idle login alive; the
            # middleware notes the user separately when the request carried the activity header.
            trust_until = self._session_trust(sid, self._activity().get(sid), did)
            self._touch(sid, until=trust_until, activity=False)
            return self._mint_session(str(payload.get("sub", "totp")), sid, did=did, trust_until=trust_until)

    def revoke_session(self, *, refresh_token: str) -> None:
        self._revoke(_unsign(refresh_token, self._signing, "refresh") if refresh_token else None)

    def revoke_access_session(self, *, access_token: str) -> None:
        self._revoke(_unsign(access_token, self._signing, "access") if access_token else None)

    # ---- user-activity hook (called by the auth middleware) -------------------

    def note_user_activity(self, *, access_token: str) -> None:
        """The middleware calls this on verified requests that carried the SPA's
        ``X-Hermes-User-Active`` header; only those advance the idle deadline."""
        payload = _unsign(access_token, self._signing, "access")
        if payload is not None and payload.get("sid"):
            with self._lock:
                self._touch(str(payload["sid"]))

    # ---- idle-timeout internals ------------------------------------------------

    def _is_idle(self, payload: dict) -> bool:
        sid = payload.get("sid")
        if not sid:
            return True
        with self._lock:
            self._load_state()
            rec = self._activity().get(str(sid))
            # Fail closed: a login whose activity record was lost (state file removed) must
            # re-authenticate rather than inherit an unbounded idle window.
            if rec is None:
                return True
            deadline = max(rec["last"] + self._idle_timeout,
                           self._session_trust(str(sid), rec, str(payload.get("did") or "")))
            return int(time.time()) > deadline

    def _session_trust(self, sid: str, rec: Optional[dict], did: str) -> int:
        """The trust deadline in force for session *sid*: the one minted into it, or the device's
        if a later sign-in raised it. ``0`` when the session is not remembered."""
        until = rec["until"] if rec else 0
        if did:
            until = max(until, self._device_trust_until(did))
        return until

    def _device_trust_until(self, did: str) -> int:
        device = self._devices().get(did)
        return int(device["trust_until"]) if device else 0

    def _record_login(self, did: str) -> int:
        """Count a sign-in for device *did* and return the trust deadline it earned (``0`` for none,
        an unknown device, or remembering turned off)."""
        if not did or not self._trust_tiers:
            return 0
        now = int(time.time())
        device = self._devices().setdefault(str(did), {"logins": [], "trust_until": 0})
        logins = [ts for ts in device["logins"] if ts > now - self._trust_horizon]
        logins.append(now)
        trust_until = 0
        for min_logins, window, trust in self._trust_tiers:
            if sum(1 for ts in logins if ts > now - window) >= min_logins:
                trust_until = max(trust_until, now + trust)
        device["logins"] = logins[-_MAX_LOGINS_PER_DEVICE:]
        device["trust_until"] = trust_until
        if trust_until:
            logger.info("dashboard-auth-totp: device %s earned a remembered session until %s",
                        did[:8], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(trust_until)))
        return trust_until

    def _touch(self, sid: Optional[str], *, until: int = 0, flush: bool = False, activity: bool = True) -> None:
        """Record session *sid*: ``activity`` (a login or a request with the user-activity header)
        moves the idle deadline to now; ``until`` raises the trust deadline, never lowers it."""
        if not sid:
            return
        self._load_state()
        rec = self._activity().get(sid)
        self._activity()[sid] = {"last": int(time.time()) if activity or rec is None else rec["last"],
                                 "until": max(int(until), rec["until"] if rec else 0)}
        self._flush_state(force=flush)

    # ---- state persistence ------------------------------------------------------

    def _activity(self) -> dict:
        return self._state.setdefault("activity", {})

    def _devices(self) -> dict:
        return self._state.setdefault("devices", {})

    def _load_state(self) -> None:
        if self._state_loaded:
            try:
                mtime = self._state_path.stat().st_mtime
            except OSError:
                return  # no file yet — keep the in-memory state (a first login wrote it)
            if mtime <= self._state.get("_mtime", 0):
                return
        stored = read_json_or_empty(self._state_path)
        if isinstance(stored, dict):
            activity = {str(k): rec for k, v in (stored.get("activity") or {}).items()
                        if (rec := _norm_rec(v)) is not None}
            devices = {str(k): dev for k, v in (stored.get("devices") or {}).items()
                       if (dev := _norm_device(v)) is not None}
            # The replay counter only ever moves forward: never let a disk read regress it.
            counter = max(int(stored.get("counter", 0) or 0), int(self._state.get("counter", 0)))
            self._state = {"activity": self._prune(activity), "devices": self._prune_devices(devices),
                           "counter": counter}
        self._state["_mtime"] = self._mtime()
        self._state_loaded = True

    def _prune(self, activity: dict) -> dict:
        """Drop sessions past their deadline: idle beyond the timeout, and not remembered."""
        now = int(time.time())
        return {sid: rec for sid, rec in activity.items()
                if rec["last"] + self._idle_timeout + 60 > now or rec["until"] > now}

    def _prune_devices(self, devices: dict) -> dict:
        """Keep a device while a sign-in of its can still count toward a tier or its trust runs."""
        now = int(time.time())
        kept: dict = {}
        for did, dev in devices.items():
            logins = [ts for ts in dev["logins"] if ts > now - self._trust_horizon]
            if logins or dev["trust_until"] > now:
                kept[did] = {"logins": logins[-_MAX_LOGINS_PER_DEVICE:], "trust_until": dev["trust_until"]}
        return kept

    def _mtime(self) -> float:
        try:
            return self._state_path.stat().st_mtime
        except OSError:
            return 0.0

    def _flush_state(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_flush < _STATE_FLUSH_MIN_INTERVAL:
            return
        self._last_flush = now
        self._state["activity"] = self._prune(self._activity())
        self._state["devices"] = self._prune_devices(self._devices())
        payload = {"activity": self._state["activity"], "devices": self._state["devices"],
                   "counter": self._state.get("counter", 0)}
        try:
            atomic_json_write(self._state_path, payload, mode=0o600)
            self._state["_mtime"] = self._mtime()
        except OSError as exc:
            logger.warning("dashboard-auth-totp: could not persist activity state (%s); "
                           "the idle timeout stays in effect in this process", exc)

    # ---- revocation --------------------------------------------------------------

    def _revoke(self, payload: Optional[dict]) -> None:
        """End this login only: its sid's record goes, every other session — another device's, or
        the same device's — and the device's earned trust stay."""
        if payload is None or not payload.get("sid"):
            return
        with self._lock:
            # Load first: a process that has not touched the state yet (a logout right after a
            # restart) must not write its empty in-memory copy over everyone else's records.
            self._load_state()
            self._activity().pop(str(payload["sid"]), None)
            self._flush_state(force=True)
        # With the activity record gone, verify/refresh fail closed — the sid needs no
        # separate revocation list (basic keeps one because it has no idle state).

    def _is_revoked(self, payload: dict) -> bool:
        # Revocation is expressed through the activity record (see _revoke): a missing
        # record is indistinguishable from it and _is_idle fails closed.
        return False

    # ---- session minting -----------------------------------------------------------

    def _sid_of(self, access_token: str) -> Optional[str]:
        payload = _unsign(access_token, self._signing, "access")
        return str(payload["sid"]) if payload and payload.get("sid") else None

    def _mint_session(self, user_id: str, sid: str = "", *, did: str = "", trust_until: int = 0) -> Session:
        now = int(time.time())
        exp = now + self._ttl
        jti = secrets.token_urlsafe(16)
        sid = sid or secrets.token_urlsafe(16)
        claims = {"sub": user_id, "jti": jti, "sid": sid}
        if did:
            claims["did"] = did
        # A remembered session's refresh token must last as long as its trust window, or the
        # browser would be asked to sign in again while still remembered.
        refresh_ttl = _REFRESH_TTL_SECONDS
        if trust_until > now:
            refresh_ttl = max(refresh_ttl, trust_until - now + _TRUST_REFRESH_MARGIN_SECONDS)
        refresh_exp = now + refresh_ttl
        return self._session(
            user_id, exp,
            _sign({**claims, "kind": "access", "exp": exp}, self._signing),
            _sign({**claims, "kind": "refresh", "exp": refresh_exp}, self._signing),
            refresh_exp)

    def _session(self, user_id: str, exp: int, access_token: str, refresh_token: str,
                 refresh_expires_at: int = 0) -> Session:
        return Session(
            user_id=user_id, email="", display_name=user_id, org_id="", provider=self.name,
            expires_at=exp, access_token=access_token, refresh_token=refresh_token,
            refresh_expires_at=refresh_expires_at)


# ---- Plugin entry point ----

def _load_config_totp_section() -> dict:
    return load_config_section(logger, _TAG, "dashboard", "totp")


def _resolve_signing_secret(cfg_section: dict) -> bytes:
    raw = resolve_env_or_cfg("HERMES_DASHBOARD_TOTP_SIGNING_SECRET", cfg_section.get("signing_secret"))
    if not raw:
        logger.info(
            "dashboard-auth-totp: no 'signing_secret' configured; generating a random "
            "per-process key. Sessions will not survive a restart. Run "
            "'hermes webapp totp' or set dashboard.totp.signing_secret for stable sessions.")
        return secrets.token_bytes(32)
    for decoder in (base64.b64decode, bytes.fromhex):
        try:
            decoded = decoder(raw)
            if len(decoded) >= 16:
                return decoded
        except (ValueError, TypeError):
            pass
    return raw.encode("utf-8")


def _positive_seconds(section: dict, key: str, default: int) -> int:
    """A positive whole number from config (a quoted number is fine); ``default`` otherwise."""
    try:
        value = int(section.get(key) or default)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _settings() -> dict:
    """Resolve TotpAuthProvider kwargs from ``dashboard.totp``; raises ``SkipRegistration``.

    Only the two secrets may come from the environment (``HERMES_DASHBOARD_TOTP_SECRET``,
    ``HERMES_DASHBOARD_TOTP_SIGNING_SECRET``); behaviour — the idle timeout and the trust
    ladder — is config-only."""
    section = _load_config_totp_section()
    secret = resolve_env_or_cfg("HERMES_DASHBOARD_TOTP_SECRET", section.get("secret", ""))
    if not secret:
        raise SkipRegistration(
            "dashboard.totp.secret is not set (and HERMES_DASHBOARD_TOTP_SECRET is empty). "
            "Run 'hermes webapp totp' to generate a seed and enrol it in an authenticator "
            "app, or configure dashboard.basic_auth / OAuth instead.")
    trust_on = _norm_bool(section.get("trust_enabled"), True)
    return {
        "secret": secret,
        "signing_secret": _resolve_signing_secret(section),
        "idle_timeout_seconds": _positive_seconds(
            section, "idle_timeout_seconds", _DEFAULT_IDLE_TIMEOUT_SECONDS),
        "trust_tiers": _norm_tiers(section.get("trust_tiers")) if trust_on else (),
    }


def _describe_tiers(tiers: Sequence[tuple[int, int, int]]) -> str:
    def span(seconds: int) -> str:
        if seconds % _DAY == 0:
            return f"{seconds // _DAY}d"
        if seconds % 3600 == 0:
            return f"{seconds // 3600}h"
        return f"{seconds}s"
    return "; ".join(f"{n} sign-ins within {span(w)} -> remembered {span(t)}" for n, w, t in tiers) or "off"


def register(ctx) -> None:
    """Register ``TotpAuthProvider`` when a TOTP seed is configured; a no-op otherwise."""
    global LAST_SKIP_REASON
    LAST_SKIP_REASON = ""
    kwargs, LAST_SKIP_REASON = register_provider(ctx, logger, _TAG, TotpAuthProvider, _settings)
    if kwargs is not None:
        logger.info("dashboard-auth-totp: registered TOTP provider (idle timeout %ss; remembered devices: %s)",
                    kwargs["idle_timeout_seconds"], _describe_tiers(kwargs["trust_tiers"]))
