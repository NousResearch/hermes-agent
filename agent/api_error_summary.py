"""Provider API error summarising for ``AIAgent``.

Entitlement-failure detection, xAI subscription decoration, structured-detail coercion, and log-safe
redaction of provider error payloads.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import functools
import json
import re
from typing import Any, Dict, Optional

from agent.redact import redact_sensitive_text
from agent.redaction.cut import hidden_head
from agent.retry_utils import _status_of, unwrap_error_list

# Substrings of the plain ``ValueError`` jiter (the openai/anthropic SDKs' SSE JSON parser)
# raises for a truncated/corrupted event-stream frame — wire trouble, not local validation
# (#65147). Serde-style vocabulary anchored on the "at line" suffix; classify through
# ``is_provider_stream_parse_error`` rather than scanning this tuple directly.
PROVIDER_STREAM_PARSE_MARKERS = (
    "expected ident at line",
    "expected value at line",
    "eof while parsing a value at line",
    "eof while parsing a string at line",
    "eof while parsing a list at line",
    "eof while parsing an object at line",
    "key must be a string at line",
    "trailing characters at line",
    "trailing comma at line",
    "expected `,` or `}` at line",
    "expected `,` or `]` at line",
    "expected `:` at line",
    "invalid escape at line",
    "invalid number at line",
    "found while parsing a string at line",  # "control character (\u0000-\u001F) found while ..."
)


class ReportedCauseError(RuntimeError):
    """A failure whose cause is free text from the other side. ``str()`` leaves that text out, because error
    classification matches words in ``str()`` and a backtrace naming ``max_tokens`` is not a full context.
    ``display_text`` carries it, with secrets already masked, for people to read."""

    def __init__(self, message: str, *, display_text: str):
        super().__init__(message)
        self.display_text = display_text


def is_provider_stream_parse_error(error: BaseException) -> bool:
    """True for a provider stream-parse ``ValueError`` (see ``PROVIDER_STREAM_PARSE_MARKERS``)."""
    return (isinstance(error, ValueError) and not isinstance(error, (UnicodeEncodeError, json.JSONDecodeError))
            and any(marker in str(error).lower() for marker in PROVIDER_STREAM_PARSE_MARKERS))


def html_page_title(text: str) -> Optional[str]:
    """The ``<title>`` of an HTML page found in *text*, ``""`` when the page has none; None when *text*
    carries no HTML page."""
    if not re.search(r"<!doctype|<html", text, re.IGNORECASE):
        return None
    m = re.search(r"<title[^>]*>([^<]+)</title>", text, re.IGNORECASE)
    return " ".join(m.group(1).split()) if m else ""


# Offline DNS failures are wrapped in a generic "Connection error" by SDKs — inspect the chain.
_NETWORK_RESOLUTION_MARKERS = (
    "temporary failure in name resolution",
    "name or service not known",
    "nodename nor servname provided, or not known",
    "getaddrinfo failed",
    "no address associated with hostname",
    "network is unreachable",
)
# The other connect failures SDKs also flatten to "Connection error.".
# Each sentence keeps its marker phrase so the gateway's endpoint-unreachable reply still matches it.
_TLS_VERIFY_MARKERS = ("certificate verify failed", "certificate_verify_failed")
_CONNECTION_REFUSED_MARKERS = ("connection refused", "actively refused", "winerror 10061")
_HOST_UNREACHABLE_MARKERS = ("no route to host", "host is unreachable")
_TLS_DETAIL_RE = re.compile(r"certificate verify failed:\s*([^(\]]+?)\s*(?:\(_ssl\.c|$)", re.IGNORECASE)


def _request_host(error: BaseException) -> str:
    """``host:port`` of the request an SDK connection error carries, else a generic name."""
    try:  # httpx's ``request`` property raises when the error was built without one
        url = getattr(getattr(error, "request", None), "url", None)
    except RuntimeError:
        url = None
    host, port = getattr(url, "host", None), getattr(url, "port", None)
    if not host:
        return "the model provider"
    return f"{host}:{port}" if port else str(host)


def _connect_failure_summary(error: BaseException) -> Optional[str]:
    """Name a connect failure the SDK flattened to "Connection error." from its cause chain."""
    current: Optional[BaseException] = error
    seen: set[int] = set()
    # A gateway that ANSWERED (a status, or an error frame inside a 200 stream) was reached: its
    # "connection refused to upstream" is about another host.
    answered = getattr(error, "status_code", None) is not None or getattr(error, "body", None) is not None
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current)
        lowered = text.lower()
        if any(marker in lowered for marker in _NETWORK_RESOLUTION_MARKERS):
            return ("Hermes can't reach the model provider. You may be offline. "
                    "Check your internet connection and try again.")
        if answered:
            current = current.__cause__ or current.__context__
            continue
        if any(marker in lowered for marker in _TLS_VERIFY_MARKERS):
            detail = _TLS_DETAIL_RE.search(text)
            return (f"TLS certificate verification failed for {_request_host(error)}"
                    f"{f' ({detail.group(1).strip()})' if detail else ''}")
        if any(marker in lowered for marker in _CONNECTION_REFUSED_MARKERS):
            return (f"Couldn't connect to {_request_host(error)} (connection refused). "
                    "Check that the model server, and your proxy if you use one, is running.")
        if any(marker in lowered for marker in _HOST_UNREACHABLE_MARKERS):
            return (f"Couldn't reach {_request_host(error)} (no route to host). "
                    "Check the URL, your network, or proxy.")
        current = current.__cause__ or current.__context__
    return None


_XAI_ENTITLEMENT_HINT = (
    " — xAI rejected this OAuth account. NOTE: X Premium+ does NOT "
    "include xAI API access — only standalone SuperGrok subscribers "
    "can use this provider. Other possible causes: no Grok "
    "subscription, your tier doesn't include this model, or your "
    "quota is exhausted. Check https://grok.com/?_s=usage to see "
    "which, or run `/model` to switch providers."
)
_STEPFUN_STEP_PLAN_HINT = (
    " — the `stepfun-plan` / `stepfun-plan-cn` provider ids call StepFun's "
    "Step Plan endpoint, which serves generation only to accounts with an "
    "active Step Plan subscription. Key auth (and `GET /models`) succeeds on "
    "those ids regardless, so this is not a broken model. Credit-only accounts "
    "should use the `stepfun` or `stepfun-cn` provider id — run `/model` to switch."
)
_ERROR_DETAIL_KEYS = ("message", "detail", "error", "code", "type")


def _is_xai_entitlement_text(lower: str) -> bool:
    """xAI's permission-denied body text for an unsubscribed / under-tiered / exhausted account."""
    return (
        "do not have an active grok subscription" in lower
        or ("out of available resources" in lower and "grok" in lower)
        or ("does not have permission" in lower and "grok" in lower)
    )


def _is_stepfun_step_plan_text(lower: str) -> bool:
    """StepFun's 400 body when a Step Plan model is called by an account without an active subscription."""
    return "no active step plan subscription" in lower


def _http_prefix(error: Exception) -> str:
    status_code = _status_of(error)
    return f"HTTP {status_code}: " if status_code else ""


class _BindsAgentProvider:
    """Static-style method that also receives ``provider=<agent.provider>`` when called on an agent.

    Class access (``ApiErrorSummaryMixin._summarize_api_error(err)``) returns the plain function, and
    callers keep the one-argument call shape, so one-argument stubs set on an instance still work.
    """

    def __init__(self, func):
        self._func = func

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self._func
        return functools.partial(self._func, provider=getattr(obj, "provider", None))


class ApiErrorSummaryMixin:
    """Provider error -> user/log-safe summary (see module docstring)."""

    @staticmethod
    def _is_entitlement_failure(
        error_context: Optional[dict[str, Any]], status_code: Optional[int]
    ) -> bool:
        """Detect subscription/entitlement 401/403s that masquerade as auth failures.

        Refreshing a token cannot fix an unsubscribed account, so callers surface the error instead of looping
        the pool. xAI returns the same permission-denied text for BOTH cases; a ``[WKE=unauthenticated:...]``
        suffix (or "access token could not be validated") means stale token → return False so the refresh path
        runs.

        Disambiguator for xAI (#29344): the same ``code`` text ("The caller does not have permission to
        execute the specified operation") is returned for BOTH an unsubscribed account AND a stale OAuth
        access token.  xAI ships an explicit signal in the ``error`` field that tells the two apart: a
        ``[WKE=unauthenticated:...]`` suffix (and/or the ``OAuth2 access token could not be validated``
        phrasing) means the credentials failed validation — that's recoverable by refreshing the token, NOT
        by surfacing an entitlement message. When either signal is present we return False eagerly so the
        credential-pool refresh path runs, letting long-running TUI sessions recover from stale tokens
        without an exit/reopen cycle.
        """
        if status_code not in {401, 403, None}:
            return False
        if not isinstance(error_context, dict):
            return False
        # Single lowercase haystack over every field shape (message/reason and raw code/error).
        haystack = " ".join(
            str(error_context.get(k) or "").lower() for k in ("message", "reason", "code", "error")
        )
        if not haystack.strip():
            return False
        if "[wke=unauthenticated:" in haystack or "oauth2 access token could not be validated" in haystack:
            return False
        return _is_xai_entitlement_text(haystack)

    @staticmethod
    def _decorate_xai_entitlement_error(detail: str) -> str:
        """Append a neutral hint when xAI's OAuth surface returns the permission-denied 403.

        xAI's ``/v1/responses`` uses one body for several causes (no subscription, tier lacks the model, quota
        exhausted). The least obvious: X Premium+ does NOT include API access — only SuperGrok does. Lead with
        that, keep the raw text, point at https://grok.com/?_s=usage. Idempotent: a substring unique to the
        hint marks prior decoration.
        """
        if not detail or not _is_xai_entitlement_text(detail.lower()):
            return detail
        if "X Premium+ does NOT include" in detail:
            return detail
        return f"{detail}{_XAI_ENTITLEMENT_HINT}"

    @staticmethod
    def _decorate_stepfun_step_plan_error(detail: str) -> str:
        """Append a neutral hint when StepFun's Step Plan endpoint 400s an unsubscribed account.

        The `-plan` provider ids hit ``.../step_plan/v1``, which serves generation only to Step Plan
        subscribers and rejects everyone else with a 400 ``request_params_invalid`` (NOT a 401/403), so the
        raw text reads as "the model is broken" rather than "you're not subscribed". Point credit-only users
        at the ``stepfun`` / ``stepfun-cn`` ids. Idempotent: a substring unique to the hint marks prior
        decoration.
        """
        if not detail or not _is_stepfun_step_plan_text(detail.lower()):
            return detail
        if "Credit-only accounts" in detail:
            return detail
        return f"{detail}{_STEPFUN_STEP_PLAN_HINT}"

    @staticmethod
    def _coerce_api_error_detail(value: Any) -> str:
        """Return a display-safe string for structured provider error fields."""
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            for key in _ERROR_DETAIL_KEYS:
                nested = value.get(key)
                if isinstance(nested, str) and nested.strip():
                    return nested
            for key in _ERROR_DETAIL_KEYS:
                if key in value:
                    nested_detail = ApiErrorSummaryMixin._coerce_api_error_detail(value[key])
                    if nested_detail:
                        return nested_detail
            try:
                return json.dumps(value, ensure_ascii=False, sort_keys=True)
            except TypeError:
                return str(value)
        if isinstance(value, (list, tuple)):
            parts = [ApiErrorSummaryMixin._coerce_api_error_detail(item) for item in value]
            return "; ".join(part for part in parts if part)
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _openrouter_upstream_text(error: dict[str, Any]) -> str:
        """``message: provider: reason``, masked, for an OpenRouter error object; "" for any other. Its message says
        only "Provider returned error"; ``metadata`` has the upstream's name and its own body (JSON or text)."""
        message = ApiErrorSummaryMixin._coerce_api_error_detail(error.get("message"))
        metadata = error.get("metadata")
        if not message or not isinstance(metadata, dict) or not {"raw", "provider_name"} & metadata.keys():
            return ""
        name, raw = metadata.get("provider_name"), metadata.get("raw")
        try:
            raw = unwrap_error_list(json.loads(raw))
        except (ValueError, TypeError, RecursionError):
            pass
        reason = ApiErrorSummaryMixin._coerce_api_error_detail(raw.get("error") or raw if isinstance(raw, dict) else raw)
        name = hidden_head(name.strip(), 60, redact_sensitive_text) if isinstance(name, str) else ""
        # On its own lines while it is masked: some rules need the start of a line ("password=...").
        text = ":\n".join(part for part in (message, name, reason) if part)
        return " ".join(hidden_head(text, 300, redact_sensitive_text).split())

    @_BindsAgentProvider
    def _summarize_api_error(error: Exception, provider: Optional[str] = None) -> str:
        """Extract a human-readable one-liner from an API error.

        Cloudflare HTML pages → ``<title>``; connect failures (even SDK-wrapped) → what failed and where;
        transport timeouts → connect/read phase plus the setting to raise; else truncated str(error).
        """
        if isinstance(error, ReportedCauseError):
            return error.display_text
        raw = str(error)

        connect_failure = _connect_failure_summary(error)
        if connect_failure:
            return connect_failure

        from agent.timeout_error_summary import summarize_timeout_error
        timeout_summary = summarize_timeout_error(error, provider)
        if timeout_summary is not None:
            return timeout_summary

        if is_provider_stream_parse_error(error):
            return f"Malformed provider streaming response: {hidden_head(raw, 300, redact_sensitive_text)}"

        prefix = _http_prefix(error)
        # Cloudflare / proxy HTML pages: grab the <title> (and Ray ID) for a clean summary
        title = html_page_title(raw)
        if title is not None:
            ray = re.search(r"Cloudflare Ray ID:\s*<strong[^>]*>([^<]+)</strong>", raw)
            parts = [prefix[:-2]] if prefix else []
            parts.append(title or "HTML error page (title not found)")
            if ray:
                parts.append(f"Ray {ray.group(1).strip()}")
            return " — ".join(parts)

        # GeminiAPIError already composes a clean one-liner with guidance; don't re-extract the raw body.
        if type(error).__name__ == "GeminiAPIError":
            return hidden_head(raw, 1000, redact_sensitive_text)

        # JSON body errors from OpenAI/Anthropic SDKs
        body = unwrap_error_list(getattr(error, "body", None))
        if isinstance(body, dict):
            err = body["error"] if isinstance(body.get("error"), dict) else body
            if upstream := ApiErrorSummaryMixin._openrouter_upstream_text(err):
                return f"{prefix}{upstream}"
            msg = err.get("message")
            if msg:
                msg = hidden_head(ApiErrorSummaryMixin._coerce_api_error_detail(msg), 300, redact_sensitive_text)
                return ApiErrorSummaryMixin._decorate_stepfun_step_plan_error(
                    ApiErrorSummaryMixin._decorate_xai_entitlement_error(f"{prefix}{msg}")
                )

        # SDK may leave body empty while httpx has the payload. Redact: the body is attacker-influenced
        # and may echo Authorization / x-api-key / request JSON.
        # Redact before returning: the raw provider/proxy error body is attacker-influenced and may echo
        # Authorization / x-api-key / request JSON, which would otherwise leak into final_response + logs
        # (this path widens exposure vs the old empty-body "HTTP 400" string). See #36109.
        response = getattr(error, "response", None)
        if response is not None:
            try:
                snippet = (getattr(response, "text", None) or "").strip()
            except Exception:
                snippet = ""
            if snippet:
                try:
                    payload = unwrap_error_list(json.loads(snippet))
                except (json.JSONDecodeError, TypeError):
                    payload = None
                if isinstance(payload, dict):
                    err = payload.get("error")
                    if isinstance(err, dict) and err.get("message"):
                        if upstream := ApiErrorSummaryMixin._openrouter_upstream_text(err):
                            return f"{prefix}{upstream}"
                        return hidden_head(f"{prefix}{err['message']}", len(prefix) + 300, redact_sensitive_text)
                    if payload.get("message"):
                        return hidden_head(f"{prefix}{payload['message']}", len(prefix) + 300, redact_sensitive_text)
                return hidden_head(f"{prefix}{snippet}", len(prefix) + 300, redact_sensitive_text)

        # Fallback: truncate the raw string but give more room than 200 chars
        return ApiErrorSummaryMixin._decorate_stepfun_step_plan_error(
            ApiErrorSummaryMixin._decorate_xai_entitlement_error(
                f"{prefix}{hidden_head(raw, 500, redact_sensitive_text)}"
            )
        )

    def _mask_api_key_for_logs(self, key: Any) -> Optional[str]:
        # Callable bearer providers (Entra ID, key_cmd, Vertex/MiniMax OAuth) are never invoked in
        # log paths; name the auth surface from the credential-source tag instead.
        if callable(key) and not isinstance(key, str):
            from agent.credential_source import ENTRA_ID, credential_source

            return f"<{credential_source(key) or ENTRA_ID}-bearer>"
        if not key:
            return None
        if len(key) <= 12:
            return "***"
        return f"{key[:8]}...{key[-4:]}"

    def _clean_error_message(self, error_msg: str) -> str:
        """Clean up error messages for user display, removing HTML content and truncating."""
        if not error_msg:
            return "Unknown error"
        # HTML content is common with CloudFlare and gateway error pages
        if error_msg.strip().startswith('<!DOCTYPE html') or '<html' in error_msg:
            return "Service temporarily unavailable (HTML error page returned)"
        cleaned = ' '.join(error_msg.split())
        if len(cleaned) > 150:
            cleaned = cleaned[:150] + "..."
        return cleaned
