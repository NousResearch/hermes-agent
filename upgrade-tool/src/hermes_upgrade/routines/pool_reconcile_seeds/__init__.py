"""Registered pool-reconcile-seeds variants."""

from hermes_upgrade.passes.api import Variant

from . import since_0_20_1, since_0_21_0, since_0_21_1, since_0_21_4

VARIANTS = (
    Variant(since_0_20_1.ROUTINE, since_0_20_1.SINCE, since_0_20_1.pending, run=since_0_20_1.run),
    Variant(since_0_21_0.ROUTINE, since_0_21_0.SINCE, since_0_21_0.pending, run=since_0_21_0.run),
    Variant(since_0_21_1.ROUTINE, since_0_21_1.SINCE, since_0_21_1.pending, run=since_0_21_1.run),
    Variant(since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending, run=since_0_21_4.run),
)
