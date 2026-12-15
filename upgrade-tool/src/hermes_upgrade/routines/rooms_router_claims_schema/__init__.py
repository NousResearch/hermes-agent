from hermes_upgrade.passes.api import Variant

from . import since_0_23_0 as claims

VARIANTS = (Variant(claims.ROUTINE, claims.SINCE, claims.pending, run=claims.run, publishes=True),)
