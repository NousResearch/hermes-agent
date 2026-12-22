from hermes_upgrade.passes.api import Variant

from . import since_1_0_0 as variant

VARIANTS = (Variant(variant.ROUTINE, variant.SINCE, variant.pending, run=variant.run, publishes=True),)
