"""Reset-continuation marker repair variants."""

from hermes_upgrade.passes.api import Variant

from . import since_0_23_2

VARIANTS = (Variant(since_0_23_2.ROUTINE, since_0_23_2.SINCE, since_0_23_2.pending, run=since_0_23_2.run),)
