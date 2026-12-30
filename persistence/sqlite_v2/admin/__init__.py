"""Physical admin doors of the sqlite-v2 provider: ``V2StoreAdmin`` and ``V2ProfileRepairAdmin``, registered with
``_backend.register_admin`` so the backend declares ``physical_admin``.

Each handle is bound to one store, named by its ``state.db`` path, with ``payloads.db`` and ``projections.db`` beside
it; a handle on a file with any other name addresses that one file.
"""

from __future__ import annotations

from .._backend import register_admin
from .profile_repair import V2ProfileRepairAdmin
from .store import V2StoreAdmin

__all__ = ["V2ProfileRepairAdmin", "V2StoreAdmin"]

register_admin(V2StoreAdmin, V2ProfileRepairAdmin)
