from hermes_upgrade.passes.api import Variant

from . import since_0_20_0 as skeleton

ROUTINE = skeleton.ROUTINE
# Owner ruling D2 (2026-12-16): the whole skeleton, runtime directories included, is now the
# catalogue's own text (home-layout.md home-create-skeleton step 2), so no deviation is declared.
VARIANTS = (Variant(ROUTINE, skeleton.SINCE, skeleton.pending, run=skeleton.run),)

__all__ = ["ROUTINE", "VARIANTS"]
