"""The state.db DATA-migration chain's bookkeeping.

``markers`` records how each best-effort one-time backfill ended (``done`` / ``skipped``) in
``state_meta``, so a backfill that lost the write lock to a sibling process is retried instead of
being dropped by the ``schema_version`` stamp. The chain itself stays in ``persistence.sqlite._schema``.
"""

from __future__ import annotations

from .markers import (
    DATA_MIGRATION_V16_DELEGATE_TAGGING,
    DATA_MIGRATION_V18_GATEWAY_METADATA,
    DATA_MIGRATION_V20_USAGE_SEED,
    DATA_MIGRATION_V25_PROMPT_DEDUPE,
    DATA_MIGRATION_V33_SUBAGENT_RETAG,
    data_migration_owed,
    run_best_effort_backfill,
    settle_data_migration,
)

__all__ = [
    "DATA_MIGRATION_V16_DELEGATE_TAGGING",
    "DATA_MIGRATION_V18_GATEWAY_METADATA",
    "DATA_MIGRATION_V20_USAGE_SEED",
    "DATA_MIGRATION_V25_PROMPT_DEDUPE",
    "DATA_MIGRATION_V33_SUBAGENT_RETAG",
    "data_migration_owed",
    "run_best_effort_backfill",
    "settle_data_migration",
]
