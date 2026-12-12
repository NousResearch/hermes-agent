"""state-journal-mode variants in data order."""

from functools import partial

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.routines.floor_open import journal, journal_pending

from . import since_0_21_3, since_0_23_2
from .since_0_21_3 import safe
from .since_0_23_2 import NETWORK_MOUNTS

__all__ = ("NETWORK_MOUNTS", "VARIANTS", "safe")

VARIANTS = (
    Variant(since_0_21_3.ROUTINE, since_0_21_3.SINCE, since_0_21_3.pending, run=since_0_21_3.run),
    Variant(since_0_21_3.ROUTINE, "0.23.2", since_0_23_2.pending, run=since_0_23_2.run),
)

VARIANTS = (
    Variant("state-journal-mode", "0.20.1", journal_pending, run=journal),
    Variant("state-journal-mode", "0.21.2", journal_pending, run=partial(journal, verified_wal=True)),
    *VARIANTS,
)
