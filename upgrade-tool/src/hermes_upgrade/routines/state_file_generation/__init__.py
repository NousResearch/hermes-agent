"""state-file-generation variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_1

VARIANTS = (Variant(since_0_21_1.ROUTINE, since_0_21_1.SINCE, since_0_21_1.pending, run=since_0_21_1.run),)
