from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_0

_KEEP_LAST_COPY = Deviation(
    "skill-sync-last-copy",
    "Keep both files (and report) when the carried object cannot be written as UTF-8 text.",
    "The release logs the failed write and still unlinks the legacy file, losing the only copy.",
    "home-layout.md#skills-import-sync-state ('Source removal best effort; never delete last copy')",
)
_LINKS = Deviation(
    "skill-sync-links",
    "Leave a dangling symlinked destination or a symlinked/special legacy path alone and report it.",
    "The releases differ (replace the link vs write through it) and a pipe would block the reader.",
    "home-layout.md section 8 ('broken/cyclic symlinks ...: preserve originals and report')",
)

VARIANTS = (
    Variant(
        since_0_20_0.ROUTINE,
        since_0_20_0.SINCE,
        since_0_20_0.pending,
        run=since_0_20_0.run,
        deviations=(_KEEP_LAST_COPY, _LINKS),
    ),
)
