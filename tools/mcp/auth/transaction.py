"""Isolated interactive OAuth attempts; publish one coherent grant only after success."""

import contextlib
from pathlib import Path
import tempfile

from hermes_constants import mkdir_under_hermes_home
from tools.mcp.auth import storage as _auth_storage
from tools.mcp.auth.storage import (
    HermesTokenStorage, OAuthStorageDetachedError, PoolAuthority, _STAGED_POOL,
    _storage_fingerprint,
)

class OAuthAuthorization:
    """Keep token/client/metadata writes private until the caller commits its configuration.

    Other processes can keep refreshing the canonical pool throughout the browser interaction.
    Cancellation discards only this attempt; it never restores a potentially consumed token.
    """

    def __init__(self, storage, home: str, server_name: str, requested: dict, *, keep_metadata: bool = False):
        self.original = storage
        self.keep_metadata = keep_metadata
        self.home, self.server_name, self.requested = home, server_name, requested
        self.authority = PoolAuthority.capture(storage.pool_path, home, server_name, requested)

    def __enter__(self):
        parent = Path(self.original.pool_path).parent
        mkdir_under_hermes_home(parent)
        self.directory = tempfile.TemporaryDirectory(prefix=".reauth-", dir=parent)
        self.context_token = _STAGED_POOL.set((self.original.pool_path, Path(self.directory.name)))
        try:
            self.storage = HermesTokenStorage(self.server_name, token_dir=parent)
            if (
                self.keep_metadata
                and self.authority.saved_fingerprint == _storage_fingerprint(self.requested)
                and (metadata := self.original.load_oauth_metadata()) is not None
            ):
                self.storage.save_oauth_metadata(metadata)
        except BaseException:
            _STAGED_POOL.reset(self.context_token)
            self.directory.cleanup()
            raise
        return self

    def __exit__(self, *exc):
        _STAGED_POOL.reset(self.context_token)
        self.directory.cleanup()

    @contextlib.contextmanager
    def publish(self):
        """Hold the canonical refresh fence through replacement AND the caller's config save."""
        original = self.original
        with _auth_storage.hold_refresh_fence(Path(original.pool_path)):
            verdict = self.authority.revocation()
            if verdict is not None:
                raise OAuthStorageDetachedError(verdict[0])
            backup = original.snapshot(fence_held=True)
            replacement = self.storage.snapshot()
            owner = original.quarantine()
            restored = False
            committed = False
            try:
                original.remove()
                original._restore_snapshot_files(replacement)
                yield
                committed = True
                original.quarantine(owner=owner, recoverable=True)
                if self.authority.saved_fingerprint != _storage_fingerprint(self.requested):
                    _auth_storage.advance_pool_epoch(Path(original.pool_path))
                restored = True
            except BaseException:
                if not committed:
                    original._restore_snapshot_files(backup)
                    for path in (*original._state_paths(), original._cimd_rejected_path()):
                        if path.name not in backup:
                            path.unlink(missing_ok=True)
                    restored = True
                raise
            finally:
                if restored:
                    original.cancel_quarantine(owner)
