from typing import Any

class EmptyStreamError(RuntimeError):
    """Raised when a provider closes a stream without yielding a response."""


class RedirectRefusedError(Exception):
    """The endpoint redirected the request to another origin and the client refused to follow. Deterministic for the
    configured endpoint: every resend meets the same redirect, so it is not a transport failure to retry."""


class MoAPresetNotFoundError(ValueError):
    """Raised when a persisted MoA preset no longer exists in config."""


class InvalidProviderResponseError(RuntimeError):
    """An HTTP-200 answer with no usable ``choices[0].message``: the route cannot answer this request.
    The provider's own ``error`` object, when the body carried one, rides ``provider_error``."""


def _provider_error_is_unconfirmed(detail: Any) -> bool:
    """Recognize an exact structured code, never status alone or message text."""
    code = detail.get("code") if isinstance(detail, dict) else None
    return isinstance(code, str) and code in {
        "provider_outcome_unknown", "thread_outcome_unknown", "upstream_teardown_unconfirmed",
        "tool_call_unconfirmed", "turn_unsettled",
    }


class UnconfirmedProviderResponseError(RuntimeError):
    """An error-only HTTP-200 response reporting an unsettled request."""

    def __init__(self, detail: dict[str, Any]) -> None:
        super().__init__(str(detail.get("message") or "Provider outcome unconfirmed"))
        self.body = {"error": detail}


def unconfirmed_provider_detail(payload: Any, *, allow_bare: bool = False) -> dict[str, Any] | None:
    """An exact positive error code from an error object or explicit failure envelope.

    SDK exceptions may expose the inner error directly (``allow_bare``); a successful
    completion's arbitrary top-level fields are not an error object.
    """
    get = payload.get if isinstance(payload, dict) else lambda key: getattr(payload, key, None)
    error = get("error")
    if error is None and allow_bare and isinstance(payload, dict) and _provider_error_is_unconfirmed(payload):
        return payload
    data = get("data")
    if error is None and get("success") is False and isinstance(data, dict):
        error = data.get("error") or data
    if not isinstance(error, dict):
        error = {"code": getattr(error, "code", None), "message": getattr(error, "message", None)}
    return error if _provider_error_is_unconfirmed(error) else None


def unconfirmed_provider_response_error(response: Any) -> UnconfirmedProviderResponseError | None:
    """Do not flatten an error-only Chat Completions response into a generic invalid reply."""
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if choices:
        return None
    detail = unconfirmed_provider_detail(response)
    return UnconfirmedProviderResponseError(detail) if detail is not None else None
