"""Matrix sync-loop helpers split out of adapter.py: auth vs rejected-cursor classification."""

from typing import Optional

# Auth errcodes that genuinely require re-authentication (never retried).
_MATRIX_PERMANENT_ERRCODES = frozenset({
    "m_unknown_token",
    "m_missing_token",
    "m_forbidden",
})

_MATRIX_TOKEN_FAILURE_ERRCODES = frozenset({
    "m_unknown_token",
    "m_missing_token",
})


def _sync_errcode(exc: BaseException) -> str:
    errcode = getattr(exc, "errcode", None)
    return errcode.strip().lower() if isinstance(errcode, str) else ""


def _sync_http_status(exc: BaseException) -> Optional[int]:
    status = getattr(exc, "http_status", None)
    return status if isinstance(status, int) else None


def _is_permanent_matrix_auth_error(exc: BaseException) -> bool:
    """Return True only for genuine auth failures that must stop the sync loop.

    A transient homeserver outage surfaces as a 5xx whose body may be an HTML
    error page (Umbrel's app-proxy returns one). Naive substring checks like
    ``"403" in str(exc)`` false-positive on digits embedded in that HTML (an SVG
    path coordinate such as ``1403.2`` contains ``403``) or in the ``since`` token
    echoed by a timeout message, which stopped the sync loop permanently on a
    passing blip. mautrix raises ``MatrixRequestError`` with ``errcode`` and
    ``http_status`` for every non-2xx, so classify on those alone; anything
    without a structured auth signal (timeouts, dropped connections, 5xx) is
    retried. Deliberately not ``.status``/``.status_code``/``.code``: those
    belong to unrelated exception shapes (aiohttp responses, OS errno) and can
    misclassify on a coincidental integer.
    """
    if _sync_errcode(exc) in _MATRIX_PERMANENT_ERRCODES:
        return True
    return _sync_http_status(exc) in (401, 403)


def _is_rejected_sync_cursor(exc: BaseException, *, has_cursor: bool) -> bool:
    """Return True when a live ``since`` token was rejected and should be cleared.

    Structured attrs only — never substring-scan HTML/message text. Token
    failures (401 / ``M_UNKNOWN_TOKEN`` / ``M_MISSING_TOKEN``) are never
    treated as cursor resets. ``403`` / ``M_FORBIDDEN`` *with a live cursor*
    is a poisoned pagination token on some homeservers and reverse proxies;
    the same signal *without* a cursor remains permanent auth.
    """
    if not has_cursor:
        return False
    errcode = _sync_errcode(exc)
    status = _sync_http_status(exc)
    if errcode in _MATRIX_TOKEN_FAILURE_ERRCODES or status == 401:
        return False
    return errcode in {"m_unknown_pos", "m_forbidden"} or status == 403
