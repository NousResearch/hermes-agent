class EmptyStreamError(RuntimeError):
    """Raised when a provider closes a stream without yielding a response."""


class RedirectRefusedError(Exception):
    """The endpoint redirected the request to another origin and the client refused to follow. Deterministic for the
    configured endpoint: every resend meets the same redirect, so it is not a transport failure to retry."""


class RestrictedDestinationError(Exception):
    """``privacy.restricted_inference`` forbids sending this local-only session to the current route. Raised before
    any byte is sent; deterministic for the route, so it is never retried, and a fallback route is checked anew."""


class MoAPresetNotFoundError(ValueError):
    """Raised when a persisted MoA preset no longer exists in config."""


class InvalidProviderResponseError(RuntimeError):
    """An HTTP-200 answer with no usable ``choices[0].message``: the route cannot answer this request.
    The provider's own ``error`` object, when the body carried one, rides ``provider_error``."""
