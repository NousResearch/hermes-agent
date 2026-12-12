"""state-declared-schema variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_23_1
from .since_0_23_1 import cache_miss, cached_tables, reference

__all__ = ("VARIANTS", "cache_miss", "cached_tables", "reference")

VARIANTS = (
    Variant(
        since_0_23_1.ROUTINE,
        since_0_23_1.SINCE,
        since_0_23_1.pending,
        phases={
            "base": since_0_23_1.run_base,
            "columns": since_0_23_1.run_columns,
            "deferred": since_0_23_1.run_deferred,
        },
    ),
)
