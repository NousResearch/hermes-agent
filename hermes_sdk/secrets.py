"""Read credentials the way Hermes does: from the active profile's ``.env`` and secret sources.

One process can serve several profiles, so never read credentials from ``os.environ`` directly: that
holds the launch profile's values. ``get`` reads the profile the current call runs under.
"""

from __future__ import annotations

from agent.secret_scope import UnscopedSecretError, get_secret

__all__ = ["MissingSecret", "UnscopedSecretError", "get", "require"]


class MissingSecret(LookupError):
    """``require`` found no value for the secret."""


def get(name: str, default: str | None = None) -> str | None:
    """The secret ``name`` for the active profile, or ``default`` when it is unset.

    Raises ``UnscopedSecretError`` when called from a thread with no profile scope while one process
    serves several profiles; start background work with ``hermes_sdk.experimental.spawn_scoped_thread``.
    """
    return get_secret(name, default)


def require(name: str) -> str:
    """The secret ``name``, or ``MissingSecret`` naming it so the user knows what to set."""
    value = get_secret(name)
    if not value:
        raise MissingSecret(f"{name} is not set; add it to this profile's .env")
    return value
