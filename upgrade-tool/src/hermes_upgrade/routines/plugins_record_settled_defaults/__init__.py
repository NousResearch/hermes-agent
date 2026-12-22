from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_23_2, since_0_23_5, since_0_23_6

_OFFLINE = Deviation(
    "H02",
    "Resolve only the checkout fallback; preserve all installer and cache files.",
    "The update discards the old live catalogue; no download or installation is performed.",
    "home-layout.md#plugins-record-settled-defaults",
)
VARIANTS = tuple(
    Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run, publishes=True, deviations=(_OFFLINE,))
    for v in (since_0_23_2, since_0_23_5, since_0_23_6)
)
