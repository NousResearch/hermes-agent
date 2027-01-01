"""Shared plumbing for the extracted dashboard routers — thin wrappers over the
late-binding seam in :mod:`hermes_cli.web_deps` (web_server owns helpers/state;
every access resolves at call time so ``monkeypatch.setattr(<owning module>, ...)`` wins)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sqlite3
import time
from typing import Any, Callable, Dict, Optional

from fastapi import HTTPException

from hermes_cli.config_backend import CONFIG_MUTATION_LOCK, ConfigLockedError, ConfigValueError, ConfigWriteError
from hermes_cli.web_deps import late
from hermes_cli.web_server_profiles import _profile_cli_args

# Same logger the handlers used before extraction (identical logger object).
log = logging.getLogger("hermes_cli.web_server")

_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_spawn_hermes_action = late("_spawn_hermes_action", "hermes_cli.web_server_gateway")


def client_error(text: Any) -> str:
    """Error text bound for a dashboard client, with credentials force-redacted."""
    from agent.redact import redact_sensitive_text
    return redact_sensitive_text(str(text), force=True)


# Fields of an OAuth exchange a server or library may echo. General redaction does not know the one-time
# codes, and leaves a lower-case ``access_token=x`` alone in a text that also holds a URL. A plain word is what
# is wrong with the field, not its value (``device_code: expired``, ``help?code=access_denied``), and ``...`` is a
# placeholder in Hermes' own instructions. The request may be quoted as JSON, JSON inside JSON (``\"``), parsed
# form data (``['x']``) or bytes. A backslash ends the value only before a quote: JSON may write ``/`` as ``\/``.
_SIGN_IN_ASSIGN = r"""(?:\\*["'])?\s*[:=]\s*(?:\[\s*)?"""
_SIGN_IN_VALUE = (
    r"""(?!\.{3}(?![\w.+/=%~-])|(?-i:[A-Za-z][a-z]*(?:_[a-z]+)*)(?![\w+/=%~-]|\.\w|\\+/))"""
    r"""(?:[^\s"'\\&,;)}\]]|\\+(?!["'\\]))+""")
_SIGN_IN_VALUE_RE = re.compile(
    r"""\b((?:access|refresh|id)_token|client_secret|device_code|device_auth_id|authorization_code|code_verifier"""
    rf"""|(?<=[?&])code)((?>{_SIGN_IN_ASSIGN}(?:b?\\*["'])?)){_SIGN_IN_VALUE}""",
    re.IGNORECASE)
# Elsewhere ``code`` may as well be an error identifier or a status (``"code": "E1001"``, ``exit code: 1``): it is
# the authorization code only when the text also quotes another field of the token request with its value, not when
# it just names one (``redirect_uri does not match``).
_TOKEN_REQUEST_RE = re.compile(
    r"""\b(?:grant_type|redirect_uri|code_verifier)(?:\s*=|\\*["']\s*:|:\s*\\*["'])""", re.IGNORECASE)
_REQUEST_CODE_RE = re.compile(
    rf"""\b(code)((?>{_SIGN_IN_ASSIGN}b?\\*["']|=(?=[^\s&]{{1,2048}}&))){_SIGN_IN_VALUE}""", re.IGNORECASE)


def sign_in_error(text: Any) -> str:
    """:func:`client_error` for a provider sign-in: also hides the one-time codes and tokens of the exchange."""
    shown = _SIGN_IN_VALUE_RE.sub(r"\1\2***", client_error(text))
    return _REQUEST_CODE_RE.sub(r"\1\2***", shown) if _TOKEN_REQUEST_RE.search(shown) else shown


@contextlib.contextmanager
def config_write_scope(profile: Optional[str]):
    """Profile scope, then the config mutation lock — the write-path nesting
    every config-mutating handler uses."""
    with _profile_scope(profile):
        with CONFIG_MUTATION_LOCK:
            yield


async def scoped_to_thread(profile: Optional[str], fn: Callable[[], Any]) -> Any:
    """Run ``fn()`` inside ``_profile_scope(profile)`` on a worker thread."""

    def _run():
        with _profile_scope(profile):
            return fn()

    return await asyncio.to_thread(_run)


async def config_scoped_to_thread(profile: Optional[str], fn: Callable[[], Any]) -> Any:
    """Run ``fn()`` inside ``_config_profile_scope(profile)`` on a worker thread —
    home + secret scope without the process-wide lock ``_profile_scope`` takes."""

    def _run():
        with _config_profile_scope(profile):
            return fn()

    return await asyncio.to_thread(_run)


def destructive_profile(profile: Optional[str], route: str) -> Optional[str]:
    """The profile a DESTRUCTIVE or PRIVILEGED route acts on, or 400 when it is ambiguous.

    One backend serves every profile, so an omitted ``profile`` on a route that deletes,
    overwrites or privileges profile-owned data is not a default — it silently meant
    "whichever home this process launched with". Named profile: honoured. Omitted:
    rejected as soon as the process hosts more than one profile
    (``is_multiplex_active()``, decided once at boot by
    ``activate_multi_profile_hosting_eagerly``). A genuinely single-profile host has
    nothing to confuse, so there an omitted profile keeps meaning the launch profile
    and `curl` against a plain ``hermes serve`` is unchanged.

    "Privileged" is the same class as "destructive": arming an auto-approved shell hook
    in the wrong profile is at least as bad as removing one from it.
    """
    if (profile or "").strip():
        return profile
    from agent.secret_scope import is_multiplex_active
    if is_multiplex_active():
        raise HTTPException(
            status_code=400,
            detail=f"{route} requires an explicit profile: this backend serves several profiles, "
                   "so an unnamed target would act on the wrong profile's data.")
    return profile


def config_refusal_http(exc: ConfigWriteError) -> Optional[HTTPException]:
    """The HTTP error for an EXPECTED config-backend refusal, or None for an unexpected failure.

    A lock (403), a value the backend cannot store (400, or 413 when too large; ours or the
    plane's ``config_value_invalid``/``config_path_*``/``config_secret_literal``) and a lost CAS
    race (409) are the
    caller's to fix, and their messages are ours or the config plane's own refusal text (a path
    and the level that locks it; never a value or a credential), so they pass through (design
    §4.3: v1 shows the server's 403 message). Anything else stays opaque."""
    if isinstance(exc, ConfigLockedError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, ConfigValueError):
        status = 413 if exc.code in ("config_level_too_large", "config_body_too_large") else 400
        return HTTPException(status_code=status, detail=str(exc))
    if exc.code == "config_version_conflict":
        return HTTPException(status_code=409, detail=str(exc))
    return None


def config_write_allowed_or_409(action: str) -> None:
    """Raise 409 when ``save_config`` would silently skip a managed (package-manager) config.

    ``save_config`` logs its refusal to stderr and returns, so a route that does not check first
    answers ``{"ok": true}`` for a write that never happened. 409, not 403: the Desktop transport
    reads 403 as an auth rejection and answers with a re-login. Call before the read→mutate→save
    span so a refusal never leaves a partial write behind."""
    from hermes_cli.config import format_managed_message, is_managed

    if is_managed():
        raise HTTPException(status_code=409, detail=" ".join(format_managed_message(action).split()))


def env_write_allowed_or_409(key: str, action: str) -> None:
    """Raise 409 when the ``.env`` write lock forbids *key* (managed install or admin-pinned key).

    ``save_env_value`` / ``remove_env_value`` print their refusal and return, which a caller cannot
    tell from a successful write; routes ask first through ``config.require_env_writable`` (the same
    lock ``PUT /api/env`` uses) and answer the refusal instead of ``{"ok": true}``."""
    from hermes_cli.config import require_env_writable

    try:
        require_env_writable(key, action)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@contextlib.contextmanager
def http_failure(log_msg: str, status: int, prefix: Optional[str] = None, *, detail: Optional[str] = None):
    """Map unexpected exceptions to an ``HTTPException``.

    ``HTTPException`` passes through; an expected config-backend refusal becomes its own status
    and message (:func:`config_refusal_http`); anything else is logged with ``log_msg`` (traceback),
    then re-raised as ``HTTPException(status, f"{prefix}: {exc}")`` — or ``detail`` when given
    (fixed message, exception text only in the log). The exception text is force-redacted: provider
    and library errors echo the submitted key/bearer, and this detail goes to the HTTP client.
    """
    try:
        yield
    except HTTPException:
        raise
    except ConfigWriteError as exc:
        refusal = config_refusal_http(exc)
        if refusal is None:
            log.exception(log_msg)
            raise HTTPException(status_code=status, detail=detail if detail is not None else client_error(f"{prefix}: {exc}"))
        raise refusal from exc
    except Exception as exc:
        log.exception(log_msg)
        raise HTTPException(status_code=status, detail=detail if detail is not None else client_error(f"{prefix}: {exc}"))


def spawn_profile_action(
    profile: Optional[str], argv: list, name: str, *, log_msg: str, prefix: str
) -> dict:
    """Spawn a background ``hermes -p <profile> <argv>`` action; a spawn
    failure is logged and becomes ``500 "<prefix>: <exc>"``."""
    with http_failure(log_msg, 500, prefix):
        proc = _spawn_hermes_action(_profile_cli_args(profile) + argv, name)
    return {"ok": True, "pid": proc.pid, "name": name}


def require(value: Optional[str], detail: str) -> str:
    """Strip ``value``; 400 with ``detail`` when empty."""
    stripped = (value or "").strip()
    if not stripped:
        raise HTTPException(status_code=400, detail=detail)
    return stripped


REDACTED_CREDENTIAL_WRITE_DETAIL = (
    "Refusing to save a redacted credential preview; re-enter the full secret to replace it."
)


def redacted_credential_preview(value: Any) -> Optional[str]:
    """Return a display-only credential sentinel that can never gain write authority."""
    if not value:
        return None
    from hermes_cli.config import redact_key
    return f"«redacted:{redact_key(str(value))}»"


# Legacy bare masks (pre-sentinel pages, older Desktop builds) are recognised by the
# producer shape of ``agent.redact.mask_secret`` — never by equality to the current
# secret, which would authorise a stale preview after a rotation (#121002).
_LEGACY_MASK_RE = re.compile(r".{4}\.\.\..{4}")


def is_redacted_credential_preview(submitted: Any) -> bool:
    """Recognize current, stale and legacy dashboard previews by shape alone."""
    value = str(submitted or "")
    # Any ``«redacted…`` value is already-masked output (the same test agent.redact uses
    # to skip re-masking): our ``«redacted:…»`` sentinel, ``«redacted-secret»`` and the
    # vault marker ``«redacted-vault-secret»``. Then the legacy bare mask shapes.
    if value.startswith("«redacted"):
        return True
    return value == "***" or _LEGACY_MASK_RE.fullmatch(value) is not None


# Corrupt-store reporting for polled read endpoints. The dashboard polls analytics every few
# seconds; a persistently malformed state.db once produced ~520K identical tracebacks in 24 h
# (#96591). One WARNING per store per interval, then debug; the caller gets an explicit status
# instead of a 500. The file is never quarantined or renamed from here — that is `hermes doctor`'s job.
_CORRUPT_STORE_WARN_INTERVAL_S = 300.0
_corrupt_store_warned_at: dict[str, float] = {}  # {db path: monotonic}

CORRUPT_STORE_DETAIL = {
    "error": "state_db_corrupt",
    "message": "state.db corrupt — run `hermes doctor` (then `hermes doctor --fix` or `hermes sessions repair`).",
}
# One payload per persistence-cause bucket (``classify_persistence_error``); ``error`` codes
# all follow the ``state_db_*`` scheme of the pre-existing ``state_db_corrupt``.
# Same guidance as the deleted_wal / replaced turn explainers: `doctor --fix` while a holder
# lives would repair the wrong generation in place, so it is deliberately NOT suggested here.
DELETED_WAL_DETAIL = {
    "error": "state_db_deleted_wal",
    "message": "another Hermes process still holds an old copy of the session database's write-ahead log — "
               "quit every Hermes process on this profile, run `hermes doctor` (it names the holders), "
               "then start Hermes again. Do not run `hermes doctor --fix` while they run.",
}
STATE_DB_REPLACED_DETAIL = {
    "error": "state_db_replaced",
    "message": "state.db was replaced while Hermes was running — stop Hermes, run `hermes doctor`, "
               "then start it again. Do not run `hermes doctor --fix`, which would repair the wrong file in place.",
}
# Every other bucket a malformed image can classify as ("corrupt", "fts_index") is the corrupt payload.
_STORE_STATUS_DETAIL_BY_CAUSE = {"deleted_wal": DELETED_WAL_DETAIL, "replaced": STATE_DB_REPLACED_DETAIL}


def corrupt_store_status(db_path, exc) -> HTTPException:
    """The structured ``state_db_corrupt`` 503 for a malformed store, warning once per store per
    :data:`_CORRUPT_STORE_WARN_INTERVAL_S` (debug afterwards). Callers ``raise ... from exc``."""
    from storage_errors import classify_persistence_error
    key, now = str(db_path), time.monotonic()
    last = _corrupt_store_warned_at.get(key)
    detail = _STORE_STATUS_DETAIL_BY_CAUSE.get(classify_persistence_error(exc), CORRUPT_STORE_DETAIL)
    if last is None or now - last >= _CORRUPT_STORE_WARN_INTERVAL_S:
        _corrupt_store_warned_at[key] = now
        log.warning("state.db at %s is unreadable (%s); dashboard reads return a status payload until it is "
                    "repaired — run `hermes doctor`", db_path, exc)
    else:
        log.debug("state.db at %s still has error: %s", db_path, exc)
    return HTTPException(status_code=503, detail={**detail, "path": key})


@contextlib.contextmanager
def corrupt_store_as_status(db_path):
    """Map a corrupt-image ``CorruptStoreError`` or ``StoreReplaced`` from a state.db read to a 503 status
    payload, warning once per store per :data:`_CORRUPT_STORE_WARN_INTERVAL_S`.
    Busy/locked and every other error propagate unchanged."""
    from persistence.core.errors import CorruptStoreError, StoreReplaced
    from storage_errors import is_malformed_db_error

    try:
        yield
    except (CorruptStoreError, StoreReplaced) as exc:
        cause = exc.__cause__
        if isinstance(cause, sqlite3.DatabaseError) and not is_malformed_db_error(cause):
            raise
        raise corrupt_store_status(db_path, exc) from exc


def is_transient_store_error(exc: BaseException) -> bool:
    """Busy right now (lock, busy or disk I/O), not damaged: the 503-versus-500 split of a dashboard read. A SQLite
    cause counts only as an ``OperationalError`` and never as "no more rows available", as the raw error did."""
    from persistence.core.errors import DiskFull, TransientStoreError

    cause = exc.__cause__
    if isinstance(cause, sqlite3.Error) and (
            not isinstance(cause, sqlite3.OperationalError) or "no more rows available" in str(cause).lower()):
        return False
    return isinstance(exc, TransientStoreError) and not isinstance(exc, DiskFull)
