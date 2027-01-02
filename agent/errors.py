from typing import Any, Optional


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


class ManagedWorkerPoisonedError(Exception):
    """The managed llama-server child serving ``model`` answered "Compute error" with its backend
    in error state, and the one replacement did not help (it failed the same way, or could not be
    started). Raised in place of the provider's 500 so the turn loop fails fast instead of
    retrying a worker the server itself declared unrecoverable (#132778)."""

    def __init__(self, model: str, detail: str, *, generation: int):
        self.model = model
        self.generation = generation
        super().__init__(
            f"Local model {model!r}: the llama-server worker's GPU backend is in an error state and "
            f"replacing it once did not help (generation {generation}) — {detail}"
        )


def gemini_prompt_block_marker(exc: Any) -> Optional[bool]:
    """True for the native Gemini adapter's blocked-prompt error (cause-chain predicate)."""
    is_block = type(exc).__name__ == "GeminiAPIError" and getattr(exc, "code", None) == "gemini_prompt_blocked"
    return True if is_block else None
