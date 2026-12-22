"""Registered pool-strip-borrowed-secrets variants."""

from hermes_upgrade.passes.api import Variant

from . import since_0_20_0 as entry

VARIANTS = (Variant(entry.ROUTINE, entry.SINCE, entry.pending, run=entry.run),)
