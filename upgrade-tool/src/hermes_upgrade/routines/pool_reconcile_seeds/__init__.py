"""Registered pool-reconcile-seeds variants."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_1, since_0_21_0, since_0_21_1, since_0_21_4

# A31 / M14: the tagged saver creates the store and tightens its parent on every changing
# save (v2026.8.13 hermes_cli/auth.py:1328-1352; v2026.9.21 :709-730). Offline, only a proved
# modeled START authorises creation or a parent chmod (and, from 0.21.1, only outside the
# install tree known to be False); otherwise the store stays absent with one names-only report.
START_GATE = (
    Deviation(
        "A31",
        "Create an absent store or tighten a mode only on a proved modeled START; else report once.",
        "Stored data do not prove that the release started in that home and reached its save.",
        "docs/catalogue/credentials.md#pool-reconcile-seeds",
    ),
)

VARIANTS = tuple(
    Variant(module.ROUTINE, module.SINCE, module.pending, run=module.run, deviations=START_GATE)
    for module in (since_0_20_1, since_0_21_0, since_0_21_1, since_0_21_4)
)
