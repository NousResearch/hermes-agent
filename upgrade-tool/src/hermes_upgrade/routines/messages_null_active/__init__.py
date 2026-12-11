"""messages-null-active variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_20_0

VARIANTS = (Variant(since_0_20_0.ROUTINE, since_0_20_0.SINCE, since_0_20_0.pending, run=since_0_20_0.run),)
