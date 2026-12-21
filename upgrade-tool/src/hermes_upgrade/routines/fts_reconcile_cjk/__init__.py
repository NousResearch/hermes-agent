"""Pre-retirement reconciliation of the native CJK family."""

from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.routines.floor_search import cjk, cjk_21_0, cjk_pending

from . import since_0_21_3
from .since_0_21_3 import CJK, detach_unavailable, native_external

__all__ = ("CJK", "VARIANTS", "detach_unavailable", "native_external")

VARIANTS = (
    Variant(
        since_0_21_3.ROUTINE,
        since_0_21_3.SINCE,
        since_0_21_3.pending,
        run=since_0_21_3.run,
        deviations=(
            Deviation(
                "F05",
                "Use the unavailable-tokenizer branch; do not load a native extension.",
                "Offline tool does not execute supplied binaries.",
                "state-fts.md §3 fts-reconcile-cjk",
            ),
        ),
    ),
)

VARIANTS = (
    Variant("fts-reconcile-cjk", "0.20.0", cjk_pending, run=cjk),
    Variant("fts-reconcile-cjk", "0.21.0", cjk_pending, run=cjk_21_0),
    *VARIANTS,
)
