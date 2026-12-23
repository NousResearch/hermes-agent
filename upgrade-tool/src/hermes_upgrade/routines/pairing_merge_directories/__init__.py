from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.passes.pairing_open_memory import ROUTINE

from . import since_0_20_0, since_0_20_6, since_0_21_3, since_0_21_6, since_1_0_0

# Damaged input (credentials.md, pairing-merge-directories "Damaged input (A13)"), one report each:
# - `pairing-unreadable-active:<active file>`: a file the release would rewrite without its content
#   (read denied) or a link it would replace; that file only is left byte-identical, the release's
#   independent per-file merges of the other files are published (scoped hold, not a member hold);
# - `pairing-unlisted-alternate:<alternate dir>`: Path.glob finds nothing in a directory it cannot
#   list, so nothing is merged from it (the release's outcome; reported, the pair continues);
# - `pairing-open`: the tagged constructor raises; nothing of the member is staged (state.stop).
_REF = "credentials.md, pairing-merge-directories, Damaged input (A13)"
DEVIATIONS = (
    Deviation(
        "pairing-unreadable-active",
        "An active pairing file the merge would rewrite while its read is denied, or a link it would "
        "replace, is left as it is and reported; the other files are merged as the release merges them.",
        "The release reads a denied file as an empty map and rewrites it (or replaces the link).",
        _REF + " ('Do not treat denied read as safe overwrite', step 2)",
    ),
    Deviation(
        "pairing-constructor-crash",
        "Where the tagged constructor raises (bad UTF-8, non-directory, unencodable), nothing is staged.",
        "Which earlier files the release already replaced depends on directory enumeration order.",
        _REF + "; PASS-BRIEF 'stops there with state.stop'",
    ),
)
VARIANTS = tuple(
    Variant(ROUTINE, m.SINCE, m.pending, run=m.run, deviations=DEVIATIONS)
    for m in (since_0_20_0, since_0_20_6, since_0_21_3, since_0_21_6, since_1_0_0)
)
__all__ = ["ROUTINE", "VARIANTS"]
