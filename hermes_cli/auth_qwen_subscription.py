"""Qwen Plus/Pro subscription (current Qwen CLI login) runtime credentials and status.

The paid Qwen Code CLI login writes ``~/.qwen/subscription_credentials.json`` and
refreshes through ``auth.qwen.ai/api/oauth/token`` (#156945) — a different protocol
and inference endpoint from the discontinued free-tier ``qwen-oauth`` login. Hermes
reads that file, refreshes it in place with the CLI's own protocol, and can run the
device-code login itself from ``hermes model``, writing a CLI-compatible file so
both apps share one login. ``hermes auth add qwen-subscription`` runs the same
device-code flow without touching the shared file, registering an independent
credential-pool account.

Split out of ``hermes_cli/auth.py``; origin helpers are imported lazily per function so
``hermes_cli.auth.<helper>`` patches still intercept and no cycle forms.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import stat
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from hermes_cli.auth_constants import (
    AuthError, QWEN_SUBSCRIPTION_AUTH_BASE_URL, QWEN_SUBSCRIPTION_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID, QWEN_SUBSCRIPTION_DEVICE_CODE_URL,
    QWEN_SUBSCRIPTION_REFRESH_SKEW_SECONDS, QWEN_SUBSCRIPTION_SCOPE,
    QWEN_SUBSCRIPTION_TOKEN_URL, QWEN_SUBSCRIPTION_WEB_ORIGIN,
    _FORM_JSON_HEADERS, _qwen_sub_err, httpx,
)

logger = logging.getLogger("hermes_cli.auth")

# Aliyun WAF fronts auth.qwen.ai and answers default Python client UAs (python-httpx,
# python-urllib) with an HTTP 200 HTML challenge instead of JSON. The CLI's undici fetch
# passes with its default 'node' UA; Hermes names itself explicitly on every request.
_QWEN_SUBSCRIPTION_HEADERS = {**_FORM_JSON_HEADERS, "User-Agent": "HermesAgent/1.0"}

_SIGN_IN_HINT = (
    "Sign in to the Qwen Code CLI with a Qwen Plus/Pro subscription (run `qwen`, then /auth), "
    "or run `hermes auth add qwen-subscription` to sign in from Hermes."
)

# Codes meaning "no usable subscription login on disk". ``hermes auth add`` falls back to
# its own device-code login only for these — never for a transient refresh failure, which
# must surface as-is instead of silently starting a new login.
NO_LOGIN_CODES = frozenset({
    "qwen_subscription_auth_missing", "qwen_subscription_auth_read_failed",
    "qwen_subscription_auth_invalid", "qwen_subscription_auth_mismatch",
    "qwen_subscription_signed_out", "qwen_subscription_access_token_missing",
})


def _qwen_subscription_auth_path() -> Path:
    return Path.home() / ".qwen" / "subscription_credentials.json"


# JS String.prototype.trim() removes exactly this set (WhiteSpace + LineTerminator + BOM),
# which differs from Python str.strip() (JS keeps U+0085, removes U+FEFF). Match the CLI's trim.
_JS_TRIM_CHARS = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff")

# A finite-but-huge Retry-After/expires_in passes the schema gates; cap the poll nap so it cannot
# overflow time.sleep. The loop re-checks the deadline on wake, so a long wait stays correct.
_MAX_POLL_NAP_SECONDS = 86400.0


def _qwen_subscription_model_id_valid(value: Any) -> bool:
    """CLI subscriptionModelIdSchema: string().trim().min(1).max(256) with the regex
    /^[^,\\p{C}\\p{Zl}\\p{Zp}]+$/u — no comma, no Unicode C/Zl/Zp characters. The trim uses
    the JS trim character set, not Python's (they differ on U+0085 / U+FEFF)."""
    if not isinstance(value, str):
        return False
    trimmed = value.strip(_JS_TRIM_CHARS)
    if not 1 <= len(trimmed) <= 256 or "," in trimmed:
        return False
    return all(unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp") for ch in trimmed)


def _is_finite_number(value: Any) -> bool:
    """A real finite number (not bool). math.isfinite raises OverflowError on integers
    too large to convert to float (JSON carries arbitrary-precision ints), so a huge
    expires_in/expiresAt/retryAfter must be rejected as invalid, not crash the read."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _read_subscription_text(path: Path) -> str:
    """Read a Qwen credential file with O_NOFOLLOW and an inode check against the path.

    The open itself refuses a symlink (ELOOP); the fstat/lstat comparison also catches a link
    swapped in on platforms without O_NOFOLLOW. Only regular files are read.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        lst = os.lstat(path)
        if stat.S_ISLNK(lst.st_mode) or (st.st_dev, st.st_ino) != (lst.st_dev, lst.st_ino):
            raise OSError(errno.ELOOP, "symlink", str(path))
        handle = os.fdopen(fd, "r", encoding="utf-8-sig", newline="")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        return handle.read()


def _read_shared_subscription_file() -> dict[str, Any] | None:
    """Raw best-effort read of the shared CLI login file.

    Refuses symlinked paths: the file is opened O_NOFOLLOW, and a planted link must not
    redirect token reads (the 0700 parent dir is the first line of defense).
    """
    from hermes_cli.auth import _qwen_subscription_auth_path
    auth_path = _qwen_subscription_auth_path()
    try:
        data = json.loads(_read_subscription_text(auth_path))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _invalid_credentials_error(auth_path: Path, cause: str) -> AuthError:
    """AuthError naming the credential field that failed the Qwen CLI schema."""
    return _qwen_sub_err(
        f"Qwen Plus/Pro subscription credentials in {auth_path} are invalid: {cause}. {_SIGN_IN_HINT}",
        "qwen_subscription_auth_invalid")


def _read_qwen_subscription_credentials() -> dict[str, Any]:
    from hermes_cli.auth import _qwen_subscription_auth_path
    auth_path = _qwen_subscription_auth_path()
    try:
        raw = _read_subscription_text(auth_path)
    except FileNotFoundError as exc:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro subscription credentials not found. {_SIGN_IN_HINT}", "qwen_subscription_auth_missing") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _qwen_sub_err(
                f"Refusing symlinked Qwen Plus/Pro subscription credentials at {auth_path}. {_SIGN_IN_HINT}",
                "qwen_subscription_auth_invalid") from exc
        raise _qwen_sub_err(
            f"Failed to read Qwen Plus/Pro subscription credentials from {auth_path}: {exc}. "
            f"Check that the file is readable and retry. {_SIGN_IN_HINT}",
            "qwen_subscription_auth_read_failed",
        ) from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise _qwen_sub_err(
            f"Failed to read Qwen Plus/Pro subscription credentials from {auth_path}: {exc}. "
            f"Check that the file is readable and retry. {_SIGN_IN_HINT}",
            "qwen_subscription_auth_read_failed",
        ) from exc
    if not isinstance(data, dict):
        raise _invalid_credentials_error(auth_path, "the file is not a JSON object")
    # The CLI's ``matches`` gate: a file minted for another auth deployment is not this login.
    if data.get("baseUrl") != QWEN_SUBSCRIPTION_AUTH_BASE_URL or data.get("clientId") != QWEN_SUBSCRIPTION_CLIENT_ID:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro subscription credentials in {auth_path} were written for a different Qwen auth "
            f"deployment (baseUrl/clientId mismatch). {_SIGN_IN_HINT}", "qwen_subscription_auth_mismatch")
    revision = data.get("revision")
    if not isinstance(revision, str) or not revision:
        raise _invalid_credentials_error(auth_path, "revision is missing or not a string")
    tokens = data.get("tokens")
    if not isinstance(tokens, dict):
        raise _qwen_sub_err(
            f"Qwen Plus/Pro subscription login in {auth_path} is not completed (no tokens). {_SIGN_IN_HINT}",
            "qwen_subscription_signed_out")
    # CLI tokenSchema is string().min(1); reject non-string values (int/bool) rather than
    # coercing them via str(). Whitespace-only is rejected too — a deliberate stricter
    # deviation (the CLI accepts it): an unusable token is not a login.
    access = tokens.get("access_token")
    refresh = tokens.get("refresh_token")
    if not isinstance(access, str) or not access.strip():
        raise _invalid_credentials_error(auth_path, "access_token is missing, not a string, or blank")
    if not isinstance(refresh, str) or not refresh.strip():
        raise _invalid_credentials_error(auth_path, "refresh_token is missing, not a string, or blank")
    # The CLI credentialSchema's tokens sub-schema: token_type literal "Bearer", scope string,
    # expires_in positive().finite(), expiresAt finite().
    expires_in = tokens.get("expires_in")
    expires_at = tokens.get("expiresAt")
    if (
        tokens.get("token_type") != "Bearer"
        or not isinstance(tokens.get("scope"), str)
        or not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool)
        or not _is_finite_number(expires_in) or expires_in <= 0
        or not isinstance(expires_at, (int, float)) or isinstance(expires_at, bool)
        or not _is_finite_number(expires_at)
    ):
        raise _invalid_credentials_error(
            auth_path,
            "tokens fail the Qwen CLI schema (token_type must be Bearer, scope a string, expires_in positive, expiresAt finite)")
    retry_after = data.get("retryAfter")
    if retry_after is not None:
        if not isinstance(retry_after, dict):
            raise _invalid_credentials_error(auth_path, "retryAfter is not an object")
        # zod's default object strips unknown keys; only the three stage cooldowns are
        # schema-checked, and z.number() rejects non-finite values.
        for key in ("device", "refresh", "userinfo"):
            v = retry_after.get(key)
            if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not _is_finite_number(v)):
                raise _invalid_credentials_error(auth_path, f"retryAfter.{key} is not a finite number")
    # CLI signInAttempt is string().min(1).optional(); whitespace-only rejection is the same
    # deliberate stricter deviation as the tokens (the CLI accepts it).
    sign_in_attempt = data.get("signInAttempt")
    if sign_in_attempt is not None and (not isinstance(sign_in_attempt, str) or not sign_in_attempt.strip()):
        raise _invalid_credentials_error(auth_path, "signInAttempt is not a non-empty string")
    models = data.get("models")
    if models is not None and (
        not isinstance(models, list) or not models
        or not all(_qwen_subscription_model_id_valid(m) for m in models)
    ):
        raise _invalid_credentials_error(auth_path, "models is not a non-empty list of valid Qwen model ids")
    return data


def _save_qwen_subscription_credentials(creds: dict[str, Any]) -> Path:
    from hermes_cli.auth import _qwen_subscription_auth_path, _save_private_json
    auth_path = _qwen_subscription_auth_path()
    _save_private_json(auth_path, creds, sort_keys=True)
    return auth_path


def _qwen_subscription_token_is_expiring(
    expires_at_ms: Any, skew_seconds: int = QWEN_SUBSCRIPTION_REFRESH_SKEW_SECONDS,
) -> bool:
    try:
        expiry_ms = int(expires_at_ms)
    except (TypeError, ValueError, OverflowError):
        return True
    return (time.time() + max(0, int(skew_seconds))) * 1000 >= expiry_ms


def _retry_after_seconds(header_value: Any) -> float:
    """Server ``Retry-After`` as non-negative seconds: delta-seconds or HTTP-date.

    The HTTP-date fallback parses the RFC 7231 IMF-fixdate family only — a deliberate
    narrowing vs the CLI's ``Date.parse`` (which also accepts ISO 8601); compliant
    ``Retry-After`` servers send IMF-fixdate, so they are covered.

    Only a delta-seconds value whose millisecond conversion is finite is accepted — the CLI
    guards ``Number.isFinite`` on ``retryAfterMs = delay * 1000``, not on the raw seconds.
    Non-finite forms ('inf', '1e999') and finite-but-huge values ('1e308', whose ``* 1000``
    overflows to infinity) fall through to the HTTP-date parse and then to 0.0, so a malformed
    header can never overflow the cooldown write-back or the device poll delay.
    """
    text = str(header_value or "").strip()
    if not text:
        return 0.0
    try:
        # Python float() accepts underscore literals ('1_000'); JS Number() does not. Decimal only.
        delta = float(text) if "_" not in text else None
    except ValueError:
        delta = None
    if delta is not None and math.isfinite(delta) and math.isfinite(delta * 1000):
        return max(0.0, delta)
    try:
        from email.utils import parsedate_to_datetime
        return max(0.0, parsedate_to_datetime(text).timestamp() - time.time())
    except (TypeError, ValueError, IndexError, OverflowError):
        return 0.0


def _is_http_url(value: Any) -> bool:
    """The CLI deviceSchema requires .url() on the verification URIs.

    Hermes narrows to http/https (a deliberate stricter deviation): the verification URIs are
    browser approval pages, so any other scheme is unusable here.
    """
    try:
        from urllib.parse import urlparse
        parsed = urlparse(str(value))
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def _oauth_error_code(response: httpx.Response) -> str:
    """The OAuth error code a failed token response carries, or "" when unreadable."""
    try:
        return str(response.json().get("error", "") or "")
    except (ValueError, AttributeError, TypeError):
        return ""


def _refresh_token_response(refresh_token: str, timeout_seconds: float) -> httpx.Response:
    """POST a refresh_token grant, wrapping transport failures as an AuthError."""
    try:
        return httpx.post(
            QWEN_SUBSCRIPTION_TOKEN_URL, headers=_QWEN_SUBSCRIPTION_HEADERS,
            data={"grant_type": "refresh_token", "client_id": QWEN_SUBSCRIPTION_CLIENT_ID,
                  "refresh_token": refresh_token},
            timeout=timeout_seconds,
        )
    except httpx.HTTPError as exc:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh failed: {exc}. Check network connectivity and retry. {_SIGN_IN_HINT}",
            "qwen_subscription_refresh_failed") from exc


def _recorded_cooldown_seconds(creds: dict[str, Any] | None, stage: str) -> float:
    """Seconds remaining of the CLI cooldown recorded for ``stage``; 0 when absent or malformed."""
    retry_after = creds.get("retryAfter") if isinstance(creds, dict) else None
    raw = retry_after.get(stage, 0) if isinstance(retry_after, dict) else 0
    try:
        cooldown_ms = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(cooldown_ms):
        return 0.0
    return max(0.0, (cooldown_ms - time.time() * 1000) / 1000)


def _subscription_token_fields(payload: Any, *, invalid_code: str) -> dict[str, Any]:
    """Validate a token response against the CLI's ``tokenSchema``.

    The CLI tokenSchema is string().min(1) for access_token/refresh_token; reject non-string
    values (int/bool/list/dict) rather than coercing them via str(), matching the file-read
    gate. Accepted tokens are stored verbatim as the CLI stores them (strip is used only for
    the emptiness check). Deliberately stricter than .min(1): whitespace-only tokens are
    rejected too (fail loud at the boundary) — they are unusable credentials, not a login.
    """
    if not isinstance(payload, dict):
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response is not a JSON object. Retry. {_SIGN_IN_HINT}", invalid_code)
    access_raw = payload.get("access_token")
    refresh_raw = payload.get("refresh_token")
    missing = [key for key in ("access_token", "refresh_token") if not isinstance(payload.get(key), str)]
    if missing:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response missing string field(s): {', '.join(missing)}. "
            f"Retry. {_SIGN_IN_HINT}", invalid_code)
    expires_in = payload.get("expires_in")
    if not access_raw.strip():
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response access_token is blank. Retry. {_SIGN_IN_HINT}", invalid_code)
    if not refresh_raw.strip():
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response refresh_token is blank. Retry. {_SIGN_IN_HINT}", invalid_code)
    if payload.get("token_type") != "Bearer":
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response token_type is not 'Bearer'. Retry. {_SIGN_IN_HINT}", invalid_code)
    if (
        not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool)
        or not _is_finite_number(expires_in) or expires_in <= 0
    ):
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response expires_in is not a positive finite number. "
            f"Retry. {_SIGN_IN_HINT}", invalid_code)
    if not isinstance(payload.get("scope"), str):
        raise _qwen_sub_err(
            f"Qwen Plus/Pro token response scope is missing or not a string. Retry. {_SIGN_IN_HINT}",
            invalid_code)
    # int() truncates a fractional expires_in (sub-second lifetime, absorbed by the 30s refresh
    # skew); the CLI keeps the fraction. A deliberate micro-deviation, integer ms downstream.
    return {
        "access_token": access_raw,
        "refresh_token": refresh_raw,
        "token_type": "Bearer",
        "scope": payload["scope"],
        "expires_in": int(expires_in),
    }


def _qwen_subscription_shared_unchanged(
    current: dict[str, Any] | None, start_revision: Any, start_tokens: Any,
) -> bool:
    """True when the shared file still holds the state this refresh started from.

    The CLI serializes shared-file access with proper-lockfile; Hermes complements the plugin's
    inter-process flock with a shared-state comparison, covering refresh callers that take no flock
    and the CLI's separate proper-lockfile (a different lock path). A concurrent signIn changes
    revision; a concurrent refresh keeps revision but advances expiresAt — so compare both, or
    a same-revision rotation would be clobbered on success or destroyed by invalid_grant cleanup.
    expiresAt is compared as an integer equality: a refresh always recomputes it from the
    current clock, so any concurrent rotation changes it. The guard is total: a non-dict tokens
    block or an unparseable expiresAt is treated as changed (fail closed — skip the write-back
    and preserve the file), never raised as a raw TypeError/ValueError outside the AuthError
    contract.
    """
    if current is None:
        return True
    if current.get("revision") != start_revision:
        return False
    cur_tokens = current.get("tokens")
    if cur_tokens is None:
        cur_tokens = {}
    if not isinstance(cur_tokens, dict) or not isinstance(start_tokens, dict):
        return False
    cur_expires = cur_tokens.get("expiresAt", 0)
    start_expires = start_tokens.get("expiresAt", 0)
    # The CLI schema requires a finite number; a numeric-string/bool that int() would coerce
    # is still a malformed shape, so fail closed rather than letting it compare equal.
    if (
        not isinstance(cur_expires, (int, float)) or isinstance(cur_expires, bool)
        or not isinstance(start_expires, (int, float)) or isinstance(start_expires, bool)
    ):
        return False
    try:
        return int(cur_expires) == int(start_expires)
    except (ValueError, OverflowError):
        return False


def qwen_subscription_refresh_cooldown_seconds() -> float | None:
    """Remaining seconds of the recorded CLI-parity refresh cooldown, or None when none is
    active. A pure read of the shared file: no HTTP and no refresh write, so the recovery path
    can wait out a 429 cooldown without redeeming the rotating grant."""
    wait_seconds = _recorded_cooldown_seconds(_read_shared_subscription_file(), "refresh")
    return wait_seconds if wait_seconds > 0 else None


def _adopt_concurrent_qwen_login(message: str, code: str) -> dict[str, Any]:
    """Adopt a newer concurrent shared login, or fail closed when none is usable yet.

    Under a rotating grant the local mint can be the revoked one; when another client wrote a
    newer state mid-refresh, prefer that login. If it is not a usable login yet (e.g. an
    in-progress signIn), raise rather than hand back a possibly-revoked token.
    """
    try:
        fresh = _read_qwen_subscription_credentials()
    except AuthError:
        fresh = None
    if fresh is not None:
        return fresh
    raise _qwen_sub_err(message, code, relogin=True)


def _refresh_qwen_subscription_tokens(creds: dict[str, Any], timeout_seconds: float = 30.0) -> dict[str, Any]:
    """Refresh in place with the CLI's protocol, preserving revision/models/metadata."""
    from hermes_cli.auth import _save_qwen_subscription_credentials
    start_revision = creds.get("revision")
    tokens = creds.get("tokens") or {}
    start_tokens = dict(tokens)
    refresh_token = str(tokens.get("refresh_token", "") or "")
    if not refresh_token.strip():
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh token missing. {_SIGN_IN_HINT}", "qwen_subscription_refresh_token_missing", relogin=True)

    # The CLI's requestWithCooldown: a recorded 429 cooldown bars the request until it passes.
    wait_seconds = _recorded_cooldown_seconds(creds, "refresh")
    if wait_seconds > 0:
        raise AuthError(
            f"Qwen Plus/Pro refresh is rate-limited for another {int(wait_seconds) + 1}s.",
            provider="qwen-subscription", code="qwen_subscription_rate_limited",
            retry_after=wait_seconds, retryable=True)

    response = _refresh_token_response(refresh_token, timeout_seconds)

    if response.status_code >= 400:
        body = response.text.strip()
        error_code = _oauth_error_code(response)
        if error_code == "invalid_grant":
            # The CLI serializes shared-file access with proper-lockfile; Hermes complements the
            # plugin's inter-process flock with a shared-state comparison (covering non-flock callers
            # and the CLI's separate proper-lockfile). If another
            # client rotated the login while this refresh was in flight — a new signIn (revision
            # changed) or a concurrent refresh (same revision, rotated tokens) — the file now
            # holds a valid newer login; adopt it instead of destroying it with the cleanup.
            current = _read_shared_subscription_file()
            if not _qwen_subscription_shared_unchanged(current, start_revision, start_tokens):
                # The newer concurrent state (e.g. an in-progress signIn) may not be a usable
                # login yet; adopt it or fail closed, preserving it rather than cleaning up.
                return _adopt_concurrent_qwen_login(
                    f"Qwen Plus/Pro refresh token was rejected (invalid_grant). {_SIGN_IN_HINT}",
                    "qwen_subscription_refresh_invalid_grant")
            # The grant is dead for every client sharing this file. Mirror the CLI's refresh
            # cleanup exactly: a completed login's file is removed so later reads fail locally
            # with the sign-in hint; a file still marked with a signInAttempt keeps its marker
            # (the CLI strips tokens/models/modelMetadata and writes) so sign-in can resume.
            from hermes_cli.auth import _qwen_subscription_auth_path
            if creds.get("signInAttempt"):
                for key in ("tokens", "models", "modelMetadata"):
                    creds.pop(key, None)
                _save_qwen_subscription_credentials(creds)
            else:
                try:
                    _qwen_subscription_auth_path().unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove stale Qwen Plus/Pro credentials: %s", exc)
            raise _qwen_sub_err(
                f"Qwen Plus/Pro refresh token was rejected (invalid_grant). {_SIGN_IN_HINT}",
                "qwen_subscription_refresh_invalid_grant", relogin=True)
        if response.status_code == 429:
            retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
            if retry_after > 0:
                # State guard, as on the success write-back: a concurrent rotation of the
                # shared file owns the newer state; do not clobber it with this cooldown.
                current = _read_shared_subscription_file()
                if _qwen_subscription_shared_unchanged(current, start_revision, start_tokens):
                    prior_map = creds.get("retryAfter")
                    retry_after_map = dict(prior_map) if isinstance(prior_map, dict) else {}
                    retry_after_map["refresh"] = int(time.time() * 1000 + retry_after * 1000)
                    creds["retryAfter"] = retry_after_map
                    _save_qwen_subscription_credentials(creds)
            raise AuthError(
                "Qwen Plus/Pro refresh was rate-limited (HTTP 429)."
                + (f" Wait {int(retry_after) + 1}s and retry." if retry_after > 0 else " Retry shortly.")
                + (f" Response: {body}" if body else ""),
                provider="qwen-subscription", code="qwen_subscription_rate_limited",
                retry_after=retry_after or None, retryable=True)
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh failed (HTTP {response.status_code})." + (f" Response: {body}" if body else "")
            + f" Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_refresh_failed")

    try:
        payload = response.json()
    except ValueError as exc:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh returned invalid JSON: {exc}. Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_refresh_invalid_json") from exc
    refreshed_tokens = _subscription_token_fields(payload, invalid_code="qwen_subscription_refresh_invalid_response")
    creds["tokens"] = {**refreshed_tokens, "expiresAt": int(time.time() * 1000) + refreshed_tokens["expires_in"] * 1000}
    current = _read_shared_subscription_file()
    if not _qwen_subscription_shared_unchanged(current, start_revision, start_tokens):
        # Another client wrote a newer state mid-refresh. Under a rotating grant the
        # local mint can be the revoked one, so adopt the newer concurrent login
        # (mirroring the invalid_grant branch) and leave the shared file intact rather
        # than returning the local mint. If the newer state is not a usable login yet,
        # fail closed instead of handing back a possibly-revoked token.
        logger.debug("Qwen Plus/Pro refresh write skipped: shared-file state changed mid-refresh")
        return _adopt_concurrent_qwen_login(
            "Qwen Plus/Pro refresh succeeded but the shared login changed mid-refresh. "
            f"{_SIGN_IN_HINT}",
            "qwen_subscription_refresh_state_changed")
    _save_qwen_subscription_credentials(creds)
    return creds


def refresh_qwen_subscription_oauth_pure(
    access_token: str, refresh_token: str, *, timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Refresh an independent Qwen Plus/Pro token pair via the CLI's token endpoint, without reading
    or writing the shared ``~/.qwen/subscription_credentials.json`` file.

    The credential pool dispatches this for ``manual:*`` entries (Codex/xAI parity): each account
    rotates its OWN single-use grant, and the rotated pair is committed to the pool store, never to
    the CLI singleton. ``invalid_grant`` is terminal (the grant is dead); a 429 or transport failure
    is transient and leaves the grant usable.
    """
    from hermes_cli.auth import _nonempty_str, _utc_now_z
    del access_token  # only used by callers to decide whether to refresh
    if not _nonempty_str(refresh_token):
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh token missing. {_SIGN_IN_HINT}",
            "qwen_subscription_refresh_token_missing", relogin=True)
    response = _refresh_token_response(refresh_token, timeout_seconds)
    if response.status_code == 429:
        retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
        raise AuthError(
            "Qwen Plus/Pro refresh was rate-limited (HTTP 429)."
            + (f" Wait {int(retry_after) + 1}s and retry." if retry_after > 0 else " Retry shortly."),
            provider="qwen-subscription", code="qwen_subscription_rate_limited",
            retry_after=retry_after or None, retryable=True)
    if response.status_code >= 400:
        body = response.text.strip()
        error_code = _oauth_error_code(response)
        if error_code == "invalid_grant":
            raise _qwen_sub_err(
                f"Qwen Plus/Pro refresh token was rejected (invalid_grant). {_SIGN_IN_HINT}",
                "qwen_subscription_refresh_invalid_grant", relogin=True)
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh failed (HTTP {response.status_code})." + (f" Response: {body}" if body else "")
            + f" Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_refresh_failed")
    try:
        payload = response.json()
    except ValueError as exc:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro refresh returned invalid JSON: {exc}. Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_refresh_invalid_json") from exc
    refreshed = _subscription_token_fields(payload, invalid_code="qwen_subscription_refresh_invalid_response")
    return {
        "access_token": refreshed["access_token"],
        "refresh_token": refreshed["refresh_token"],
        "expires_at_ms": int(time.time() * 1000) + refreshed["expires_in"] * 1000,
        "last_refresh": _utc_now_z(),
    }


def _qwen_subscription_base_url() -> str:
    return os.getenv("QWEN_SUBSCRIPTION_BASE_URL", "").strip().rstrip("/") or QWEN_SUBSCRIPTION_BASE_URL


def _mark_qwen_subscription_active(creds: dict[str, Any]) -> None:
    """Set active_provider to qwen-subscription (tokens live in the shared CLI file or the pool)."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store, _save_provider_state
    with _auth_store_lock():
        auth_store = _load_auth_store()
        state: dict[str, Any] = {"base_url": str(creds["base_url"])} if creds.get("base_url") else {}
        _save_provider_state(auth_store, "qwen-subscription", state)
        _save_auth_store(auth_store)


def resolve_qwen_subscription_runtime_credentials(
    *, force_refresh: bool = False, refresh_if_expiring: bool = True,
    refresh_skew_seconds: int = QWEN_SUBSCRIPTION_REFRESH_SKEW_SECONDS,
) -> dict[str, Any]:
    from hermes_cli.auth import _qwen_subscription_auth_path, _refresh_qwen_subscription_tokens
    creds = _read_qwen_subscription_credentials()
    should_refresh = bool(force_refresh)
    if not should_refresh and refresh_if_expiring:
        should_refresh = _qwen_subscription_token_is_expiring(creds["tokens"].get("expiresAt"), refresh_skew_seconds)
    if should_refresh:
        creds = _refresh_qwen_subscription_tokens(creds)
    access_token = str(creds["tokens"].get("access_token", "") or "")
    if not access_token.strip():
        raise _qwen_sub_err(
            f"Qwen Plus/Pro access token missing. {_SIGN_IN_HINT}", "qwen_subscription_access_token_missing")
    return {
        "provider": "qwen-subscription",
        "base_url": _qwen_subscription_base_url(),
        "api_key": access_token, "source": "qwen-cli-subscription",
        "expires_at_ms": creds["tokens"].get("expiresAt"),
        "auth_file": str(_qwen_subscription_auth_path()),
    }


def qwen_subscription_pool_seed() -> tuple[str, dict[str, Any]] | None:
    """Credential-pool entry for the CLI subscription login, or None when unusable.

    refresh_if_expiring=False keeps pool discovery offline. A normal no-login state logs at
    debug; a corrupt CLI file is a boundary failure: log the traceback and leave the pool
    without this source.
    """
    try:
        from hermes_cli.auth import resolve_qwen_subscription_runtime_credentials
        creds = resolve_qwen_subscription_runtime_credentials(refresh_if_expiring=False)
    except AuthError as exc:
        if exc.code in NO_LOGIN_CODES:
            logger.debug("Qwen Plus/Pro subscription token seed skipped (no login): %s", exc)
        else:
            logger.warning("Qwen Plus/Pro subscription token seed failed: %s", exc, exc_info=True)
        return None
    token = str(creds.get("api_key", "") or "")
    if not token:
        return None
    source = str(creds.get("source", "qwen-cli-subscription"))
    return source, {
        "access_token": token,
        "expires_at_ms": creds.get("expires_at_ms"),
        "base_url": creds.get("base_url", ""),
        "label": creds.get("auth_file", source),
    }


def _qwen_subscription_pool_status() -> dict[str, Any] | None:
    """Status snapshot from independent credential-pool accounts, or None when none is usable.

    ``hermes auth add qwen-subscription`` stores tokens only as pool rows in auth.json (the shared
    CLI file is left untouched), so the CLI-file read alone reports those accounts signed out.
    ``peek`` observes the selected row without refreshing or mutating a single-use token (#68004).
    """
    try:
        from agent.credential_pool import STATUS_DEAD, load_pool
        from hermes_cli.auth import _auth_file_path
        pool = load_pool("qwen-subscription")
        if not (pool and pool.has_credentials()):
            return None
        entry = pool.peek()
        if entry is None:
            return None
        api_key = str(getattr(entry, "runtime_api_key", None) or getattr(entry, "access_token", "") or "")
        if not api_key.strip() or _qwen_subscription_token_is_expiring(getattr(entry, "expires_at_ms", None), 0):
            has_refresh = bool(str(getattr(entry, "refresh_token", "") or "").strip())
            if not (has_refresh and getattr(entry, "last_status", None) != STATUS_DEAD):
                return None
        return {
            "logged_in": True, "auth_file": str(_auth_file_path()),
            "source": f"pool:{getattr(entry, 'label', 'unknown')}", "api_key": api_key,
            "base_url": str(getattr(entry, "runtime_base_url", None) or getattr(entry, "base_url", None) or "").rstrip("/"),
            "expires_at_ms": getattr(entry, "expires_at_ms", None),
            "has_refresh_token": bool(str(getattr(entry, "refresh_token", "") or "").strip()),
        }
    except Exception:  # health: allow BLE001 -- an unreadable pool leaves the caller's shared-file error intact
        return None


def get_qwen_subscription_auth_status(*, refresh: bool = True) -> dict[str, Any]:
    from hermes_cli.auth import _qwen_subscription_auth_path, resolve_qwen_subscription_runtime_credentials
    auth_path = _qwen_subscription_auth_path()
    try:
        # refresh=True (picker gate): refresh-validate so stale CLI tokens do not read as
        # "logged in" and break `hermes model`. refresh=False (read-only `hermes status`,
        # #68004): report the stored login without burning a refresh token.
        creds = resolve_qwen_subscription_runtime_credentials(refresh_if_expiring=refresh)
        return {
            "logged_in": True, "auth_file": str(auth_path), "source": creds.get("source"),
            "api_key": creds.get("api_key"), "expires_at_ms": creds.get("expires_at_ms"),
            "has_refresh_token": True,
        }
    except AuthError as exc:
        pool_status = _qwen_subscription_pool_status()
        if pool_status is not None:
            return pool_status
        return {"logged_in": False, "auth_file": str(auth_path), "error": str(exc)}


def qwen_subscription_cached_models() -> list[str]:
    """Model ids the CLI cached in the credentials file (picker fallback; [] when unreadable)."""
    try:
        creds = _read_qwen_subscription_credentials()
    except AuthError:
        return []
    models = creds.get("models")
    if not isinstance(models, list):
        return []
    return [m.strip(_JS_TRIM_CHARS) for m in models if isinstance(m, str) and m.strip(_JS_TRIM_CHARS)]


def _qwen_subscription_authorization_url(user_code: str) -> str:
    """The CLI's getQwenSubscriptionAuthorizationUrl(user_code, 'cli').

    The interactive signIn displays/opens this scene-tagged authorize URL instead of the
    server's raw verification_uri_complete; mirroring it keeps the approval UX identical
    to the CLI's own path (the server URI is still schema-validated).
    """
    from urllib.parse import urlencode
    query = urlencode({"user_code": user_code, "client": "cli", "entry": "qwen_code", "paywallScene": "cli"})
    return f"{QWEN_SUBSCRIPTION_WEB_ORIGIN}/authorize?{query}"


def _read_previous_subscription_for_signin() -> dict[str, Any] | None:
    """Best-effort previous-file read for the signIn attempt merge.

    Deliberately more lenient than the CLI's read() (which safeParses the full schema and
    aborts on invalid): only the deployment match (baseUrl/clientId) is checked here, so an
    interrupted attempt file (tokens optional) is a valid previous, and an unreadable or
    foreign file falls back to a fresh config-shaped attempt. The device flow is the recovery
    path for broken files; any carried stale tokens are overwritten when sign-in completes.
    """
    data = _read_shared_subscription_file()
    if data is None:
        return None
    if data.get("baseUrl") != QWEN_SUBSCRIPTION_AUTH_BASE_URL or data.get("clientId") != QWEN_SUBSCRIPTION_CLIENT_ID:
        return None
    return data


def _start_device_attempt(attempt: str) -> dict[str, Any]:
    """The CLI signIn's attempt merge + device-stage cooldown gate + attempt-file write."""
    from hermes_cli.auth import _save_qwen_subscription_credentials
    previous = _read_previous_subscription_for_signin()
    # Re-check the shared state immediately before the attempt write: a concurrent CLI
    # rotation landing between the previous-read and this write owns the newer state, so
    # merge from it rather than clobber it (the CLI performs this merge under proper-lockfile;
    # Hermes narrows the window with the same state guard used on the refresh write-backs).
    current = _read_shared_subscription_file()
    prev_revision = previous.get("revision") if isinstance(previous, dict) else None
    prev_tokens_raw = previous.get("tokens") if isinstance(previous, dict) else None
    prev_tokens = dict(prev_tokens_raw) if isinstance(prev_tokens_raw, dict) else {}
    if (
        current is not None
        and current.get("baseUrl") == QWEN_SUBSCRIPTION_AUTH_BASE_URL
        and current.get("clientId") == QWEN_SUBSCRIPTION_CLIENT_ID
        and not _qwen_subscription_shared_unchanged(current, prev_revision, prev_tokens)
    ):
        previous = current
    attempt_creds = {
        **(previous if previous is not None else {
            "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
            "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
            "webOrigin": QWEN_SUBSCRIPTION_WEB_ORIGIN,
            "revision": attempt,
        }),
        "signInAttempt": attempt,
    }
    # CLI ordering: signIn stamps the attempt file BEFORE requestWithCooldown's gate, so
    # during a cooldown the file already carries the new signInAttempt marker.
    _save_qwen_subscription_credentials(attempt_creds)
    cooldown_wait = _recorded_cooldown_seconds(attempt_creds, "device")
    if cooldown_wait > 0:
        raise AuthError(
            f"Qwen Plus/Pro sign-in is rate-limited for another {int(cooldown_wait) + 1}s.",
            provider="qwen-subscription", code="qwen_subscription_rate_limited",
            retry_after=cooldown_wait, retryable=True)
    return attempt_creds


def _request_device_authorization(
    attempt_creds: dict[str, Any], timeout_seconds: float, *, write_shared_file: bool = True,
) -> httpx.Response:
    """POST device/code with the CLI's requestWithCooldown("device") semantics.

    ``write_shared_file=False`` (an independent pool account) skips the shared-file cooldown
    write-back: the account does not share the CLI login file, so its 429 cooldown is not recorded
    there. The rate-limit error still surfaces identically.
    """
    from hermes_cli.auth import _save_qwen_subscription_credentials
    start_revision = attempt_creds.get("revision")
    start_tokens_raw = attempt_creds.get("tokens")
    start_tokens = dict(start_tokens_raw) if isinstance(start_tokens_raw, dict) else {}
    try:
        response = httpx.post(
            QWEN_SUBSCRIPTION_DEVICE_CODE_URL, headers=_QWEN_SUBSCRIPTION_HEADERS,
            data={"client_id": QWEN_SUBSCRIPTION_CLIENT_ID, "scope": QWEN_SUBSCRIPTION_SCOPE},
            timeout=timeout_seconds,
        )
    except httpx.HTTPError as exc:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro device authorization failed: {exc}. Check network connectivity and retry. {_SIGN_IN_HINT}",
            "qwen_subscription_device_failed") from exc
    if response.status_code == 429:
        retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
        if retry_after > 0 and write_shared_file:
            # State guard, as on the refresh write-back: a concurrent rotation of the
            # shared file owns the newer state; do not clobber it with this cooldown.
            current = _read_shared_subscription_file()
            if _qwen_subscription_shared_unchanged(current, start_revision, start_tokens):
                prior_map = attempt_creds.get("retryAfter")
                attempt_creds["retryAfter"] = {
                    **(prior_map if isinstance(prior_map, dict) else {}),
                    "device": int(time.time() * 1000 + retry_after * 1000),
                }
                _save_qwen_subscription_credentials(attempt_creds)
        raise AuthError(
            "Qwen Plus/Pro device authorization was rate-limited (HTTP 429)."
            + (f" Wait {int(retry_after) + 1}s and retry." if retry_after > 0 else " Retry shortly."),
            provider="qwen-subscription", code="qwen_subscription_rate_limited",
            retry_after=retry_after or None, retryable=True)
    if response.status_code >= 400:
        body = response.text.strip()
        raise _qwen_sub_err(
            f"Qwen Plus/Pro device authorization failed (HTTP {response.status_code})."
            + (f" Response: {body}" if body else "")
            + f" Retry. {_SIGN_IN_HINT}", "qwen_subscription_device_failed")
    return response


def _parse_device_authorization(payload: Any) -> dict[str, Any]:
    """Validate a device authorization response against the CLI deviceSchema."""
    if not isinstance(payload, dict):
        raise _qwen_sub_err(
            f"Qwen Plus/Pro device authorization response is not a JSON object. Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_device_invalid_response")
    missing = [
        key for key in ("device_code", "user_code", "verification_uri", "verification_uri_complete")
        if not isinstance(payload.get(key), str) or not payload.get(key)
    ]
    if missing:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro device authorization response missing field(s): {', '.join(missing)}. "
            f"Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_device_invalid_response")
    for key in ("expires_in", "interval"):
        value = payload.get(key)
        if (
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not _is_finite_number(value) or value <= 0
        ):
            raise _qwen_sub_err(
                f"Qwen Plus/Pro device authorization response has an invalid {key}: expected a positive "
                f"finite number. Retry. {_SIGN_IN_HINT}",
                "qwen_subscription_device_invalid_response")
    for key in ("verification_uri", "verification_uri_complete"):
        if not _is_http_url(payload.get(key)):
            raise _qwen_sub_err(
                f"Qwen Plus/Pro device authorization response has an invalid {key}: expected an http(s) "
                f"URL. Retry. {_SIGN_IN_HINT}",
                "qwen_subscription_device_invalid_response")
    return payload


def _qwen_subscription_device_code_login(
    *, timeout_seconds: float = 30.0, open_browser: bool = True, write_shared_file: bool = True,
) -> dict[str, Any]:
    """Run the CLI's device-code flow against auth.qwen.ai and write a CLI-compatible file.

    Protocol mirrors QwenSubscriptionOAuthClient: POST device/code (client_id + scope),
    then poll POST token with the device-code grant, honoring authorization_pending,
    slow_down (interval += 5s) and 429/5xx backoff with Retry-After.

    ``write_shared_file=False`` mints an INDEPENDENT account for the credential pool: the whole
    shared-file lifecycle (signInAttempt marker, device cooldown, session-changed guard and the
    final write) is skipped, so registering a second account never touches the CLI singleton or a
    prior login. The token pair is returned for the pool entry only.
    """
    from hermes_cli.auth import (
        _can_open_graphical_browser, _is_remote_session, _print_device_code_instructions,
        _qwen_subscription_auth_path, _save_qwen_subscription_credentials,
    )
    # The CLI's signIn lifecycle: mark the file with a signInAttempt before device/code
    # (preserving a matching previous login), honor a recorded device-stage cooldown, and
    # verify at completion that this attempt still owns the file. An independent account takes
    # none of these shared-file steps.
    attempt = str(uuid.uuid4())
    attempt_creds = _start_device_attempt(attempt) if write_shared_file else {"revision": attempt}
    response = _request_device_authorization(attempt_creds, timeout_seconds, write_shared_file=write_shared_file)
    try:
        device = response.json()
    except ValueError as exc:
        raise _qwen_sub_err(
            f"Qwen Plus/Pro device authorization returned invalid JSON: {exc}. Retry. {_SIGN_IN_HINT}",
            "qwen_subscription_device_invalid_response") from exc
    device = _parse_device_authorization(device)

    verification_url = _qwen_subscription_authorization_url(device["user_code"])
    _print_device_code_instructions(
        verification_url, device["user_code"],
        open_browser=open_browser and not _is_remote_session() and _can_open_graphical_browser(),
        swallow_open_errors=True)

    interval = float(device["interval"])
    delay = interval
    deadline = time.monotonic() + float(device["expires_in"])
    payload: dict[str, Any] | None = None
    while payload is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _qwen_sub_err(
                "Qwen Plus/Pro sign-in expired before it was approved. Run `hermes auth add qwen-subscription` to retry.",
                "qwen_subscription_login_expired", relogin=True)
        time.sleep(min(delay, remaining, _MAX_POLL_NAP_SECONDS))
        try:
            poll = httpx.post(
                QWEN_SUBSCRIPTION_TOKEN_URL, headers=_QWEN_SUBSCRIPTION_HEADERS,
                data={"grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                      "client_id": QWEN_SUBSCRIPTION_CLIENT_ID, "device_code": device["device_code"]},
                timeout=timeout_seconds,
            )
        except Exception:  # health: allow BLE001 -- deliberate catch-all retry boundary: any transport failure backs off and re-polls until the deadline, as the CLI does
            delay = max(interval, delay * 2)  # network error: back off and retry, as the CLI does
            continue
        if poll.status_code >= 400:
            error_code = _oauth_error_code(poll)
            if poll.status_code == 400 and error_code == "authorization_pending":
                delay = interval
                continue
            if poll.status_code == 400 and error_code == "slow_down":
                interval += 5
                delay = interval
                continue
            if poll.status_code == 429 or poll.status_code >= 500:
                delay = max(interval, delay * 2, _retry_after_seconds(poll.headers.get("Retry-After")))
                continue
            if error_code == "access_denied":
                raise _qwen_sub_err("Qwen Plus/Pro sign-in was denied in the browser. Run `hermes auth add qwen-subscription` to retry.", "qwen_subscription_login_denied")
            if error_code == "expired_token":
                raise _qwen_sub_err(
                    "Qwen Plus/Pro sign-in expired before it was approved. Run `hermes auth add qwen-subscription` to retry.",
                    "qwen_subscription_login_expired", relogin=True)
            body = poll.text.strip()
            raise _qwen_sub_err(
                f"Qwen Plus/Pro sign-in failed (HTTP {poll.status_code})." + (f" Response: {body}" if body else "")
                + f" Retry. {_SIGN_IN_HINT}",
                "qwen_subscription_login_failed")
        try:
            candidate = poll.json()
        except ValueError as exc:
            # The CLI's pollForToken throws invalid_response here instead of retrying: with
            # the explicit WAF-safe UA, a 200 non-JSON body is a protocol failure, not a
            # transient network condition to retry.
            raise _qwen_sub_err(
                f"Qwen Plus/Pro sign-in poll returned invalid JSON: {exc}. Retry. {_SIGN_IN_HINT}",
                "qwen_subscription_login_invalid_response") from exc
        payload = _subscription_token_fields(candidate, invalid_code="qwen_subscription_login_invalid_response")

    # The CLI's session_changed guard: another sign-in completing meanwhile owns the file.
    # An independent account shares no file, so there is nothing to supersede.
    if write_shared_file:
        current = _read_previous_subscription_for_signin()
        if current is None or current.get("signInAttempt") != attempt:
            raise _qwen_sub_err(
                "Qwen Plus/Pro sign-in was superseded by another sign-in before it completed. "
                "Run `hermes auth add qwen-subscription` to retry.",
                "qwen_subscription_session_changed", relogin=True)
    expires_at_ms = int(time.time() * 1000) + payload["expires_in"] * 1000
    # Same shape the CLI's signIn writes: config + revision (the attempt id) + tokens; the
    # signInAttempt marker is dropped (models arrive with the CLI's next catalog fetch;
    # Hermes discovers them live from /models).
    creds = {
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "webOrigin": QWEN_SUBSCRIPTION_WEB_ORIGIN,
        "revision": attempt,
        "tokens": {**payload, "expiresAt": expires_at_ms},
    }
    if write_shared_file:
        _save_qwen_subscription_credentials(creds)
    return {
        "provider": "qwen-subscription",
        "base_url": _qwen_subscription_base_url(),
        "api_key": payload["access_token"], "refresh_token": payload["refresh_token"],
        "source": "device_code",
        "expires_at_ms": expires_at_ms,
        "auth_file": str(_qwen_subscription_auth_path()),
    }


def _login_qwen_subscription(args, pconfig, *, force_new_login: bool = False) -> None:
    """`hermes model` login helper: reuse the Qwen CLI file, else run the device flow."""
    from hermes_cli.auth import (
        _is_remote_session, _print_login_success, _update_config_for_provider,
        resolve_qwen_subscription_runtime_credentials, unsuppress_credential_source,
    )
    from hermes_cli.auth_device_flow import _prompt_yes_no
    del pconfig

    if not force_new_login:
        existing = None
        try:
            existing = resolve_qwen_subscription_runtime_credentials()
        except AuthError:
            pass
        if existing and not _qwen_subscription_token_is_expiring(existing.get("expires_at_ms"), 60):
            print(f"Existing Qwen Plus/Pro subscription credentials found in {existing.get('auth_file')}.")
            if _prompt_yes_no("Use existing credentials? [Y/n]: ", default="y"):
                config_path = _update_config_for_provider(
                    "qwen-subscription", existing.get("base_url", QWEN_SUBSCRIPTION_BASE_URL))
                _print_login_success("qwen-subscription", config_path)
                return

    print()
    print("Signing in to Qwen Plus/Pro (Qwen CLI subscription login)...")
    print()
    timeout_seconds = float(getattr(args, "timeout", None) or 30.0)
    open_browser = not getattr(args, "no_browser", False)
    if _is_remote_session():
        open_browser = False
    creds = _qwen_subscription_device_code_login(timeout_seconds=timeout_seconds, open_browser=open_browser)
    # Explicit re-login re-enables the credential: clear the suppression marker left by
    # `hermes auth remove qwen-subscription`.
    unsuppress_credential_source("qwen-subscription", "qwen-cli-subscription")
    config_path = _update_config_for_provider("qwen-subscription", creds.get("base_url", QWEN_SUBSCRIPTION_BASE_URL))
    _print_login_success("qwen-subscription", config_path, show_auth_state=True)
