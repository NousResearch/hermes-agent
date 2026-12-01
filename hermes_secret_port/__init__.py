"""The secret store port: the credentials one scope resolves, as a plugin kind.

Only the names below are the port's surface; ``base`` holds its contract in full.

- ``base``: the :class:`SecretStore` / :class:`SecretStoreProvider` ABCs and the contract every
  backend honors, the declared levels, the port's refusals and its one fixed write error
  (:func:`write_failure`), :func:`resolve_secret_store`, which picks a backend by name, the
  process's store selector (:data:`SECRET_STORE_ENV`), and the immutable store snapshot a view
  provider installs (:class:`SecretSnapshot`, held in a :class:`SecretSnapshotCell`).
- ``local``: the default backend, today's profile ``.env`` and ``auth.json``
  (``LocalSecretStore`` / ``LocalSecretStoreProvider``); ``resolve_secret_store("local")``
  imports it on first use.
- ``routing``: the process-wide routing of a profile's ``.env`` and ``auth.json`` reads and writes
  to the store ``HERMES_SECRET_STORE`` selects (its readers and writers, the store's publication
  into ``os.environ``, the bootstrap). Its callers import it by name
  (``hermes_secret_port.routing``); the facade does not, so importing the port loads no routing.
"""

from hermes_secret_port.base import (
    LEVELS,
    SECRET_STORE_ENV,
    SecretAdminRefused,
    SecretLevelRefused,
    SecretPinRefused,
    SecretSnapshot,
    SecretSnapshotCell,
    SecretStore,
    SecretStoreProvider,
    SecretWriteFailed,
    resolve_secret_store,
    write_failure,
)

__all__ = [
    "LEVELS",
    "SECRET_STORE_ENV",
    "SecretAdminRefused",
    "SecretLevelRefused",
    "SecretPinRefused",
    "SecretSnapshot",
    "SecretSnapshotCell",
    "SecretStore",
    "SecretStoreProvider",
    "SecretWriteFailed",
    "resolve_secret_store",
    "write_failure",
]
