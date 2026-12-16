from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_0, since_0_20_5, since_0_21_1, since_0_21_6

_SCOPE = Deviation(
    "H05",
    "Only rewrite an existing manifest for proved removals; no stock deployment or optional adoption.",
    "The updater has package files; the offline tool has names only.",
    "home-layout.md#skills-clean-bundled-provenance",
)
_UNPROVED = Deviation(
    "H06",
    "Preserve the manifest and report scoped debt for an unknown bundle or unreadable input.",
    "An unavailable stock tree or failed read cannot prove provenance obsolete.",
    "home-layout.md#skills-clean-bundled-provenance",
)
VARIANTS = tuple(
    Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run, deviations=(_SCOPE, _UNPROVED))
    for v in (since_0_20_0, since_0_20_5, since_0_21_1, since_0_21_6)
)
