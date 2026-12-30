"""The sqlite-v2 ``health`` facade, ``StorageHealth``: the process-wide corruption latch and the read-only readiness
probe of the registry's ``V2StorageHealth``, bound to the handle's ``state.db``. Neither creates, opens writable,
migrates nor repairs a store, so a read-only handle and a store that does not exist yet answer the same way.
"""

from __future__ import annotations

from ._backend import register_repository
from ._registry import V2StorageHealth

register_repository("health", lambda store: V2StorageHealth(store.store_path))
