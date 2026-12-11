"""state-journal-mode variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_21_3
from .since_0_21_3 import safe

__all__ = ("VARIANTS", "safe")

VARIANTS = (Variant(since_0_21_3.ROUTINE, since_0_21_3.SINCE, since_0_21_3.pending, run=since_0_21_3.run),)
