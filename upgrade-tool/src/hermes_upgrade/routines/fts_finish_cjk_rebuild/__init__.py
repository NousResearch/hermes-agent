"""Pre-retirement native CJK backfill."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_0, since_0_22_6
from .since_0_22_6 import claim_status as claim_status

VARIANTS = (
    Variant(
        since_0_20_0.ROUTINE, since_0_20_0.SINCE, since_0_20_0.pending, run=since_0_20_0.run,
        deviations=(Deviation(
            "F05", "Preserve the native CJK frontier and report eligible pending work.",
            "The native tokenizer is unavailable offline.", "state-fts.md §3 fts-finish-cjk-rebuild",
        ),),
    ),
    Variant(
        since_0_22_6.ROUTINE,
        since_0_22_6.SINCE,
        since_0_22_6.pending,
        run=since_0_22_6.run,
        deviations=(
            Deviation(
                "F06", "Report unfinishable native claims without consuming their markers.",
                "The tagged worker cannot run without the native tokenizer.",
                "state-fts.md §3 fts-finish-cjk-rebuild",
            ),
            Deviation(
                "F05",
                "Leave native CJK rebuild claims intact and report eligible pending work.",
                "The native tokenizer is unavailable offline.",
                "state-fts.md §3 fts-finish-cjk-rebuild",
            ),
        ),
    ),
)
