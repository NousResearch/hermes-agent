"""Skills prompt cache generations in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_20_0, since_0_21_5, since_0_21_6, since_0_22_6

VARIANTS = tuple(
    Variant(module.ROUTINE, module.SINCE, module.pending, run=module.run)
    for module in (since_0_20_0, since_0_21_5, since_0_21_6, since_0_22_6)
)
