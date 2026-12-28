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


class WebPageResponseError(Exception):
    """The endpoint answered a model call with HTTP 200 and an HTML page: usually the base URL
    points at a web site (a missing ``/v1``), sometimes a server is still starting."""

    request: Any
