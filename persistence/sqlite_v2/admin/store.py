"""``StoreAdmin`` on a sqlite-v2 store: its three files (``state.db``, ``payloads.db``, ``projections.db``), or one
database file. The path-targeted verbs (``verify_file``, ``recover_transcripts``, ``has_runtime_ledger_rows``,
``has_runtime_ledger_table``) address the file they are given and need no live store.
"""

from __future__ import annotations

from ._backup import BackupAdmin
from ._maintenance import MaintenanceAdmin

__all__ = ["V2StoreAdmin"]


class V2StoreAdmin(MaintenanceAdmin, BackupAdmin):
    """Every ``StoreAdmin`` operation on the store (or file) the handle was opened for."""
