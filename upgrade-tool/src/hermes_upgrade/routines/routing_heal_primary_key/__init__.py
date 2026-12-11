"""routing-heal-primary-key variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_4

VARIANTS = (Variant(since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending, run=since_0_21_4.run),)
