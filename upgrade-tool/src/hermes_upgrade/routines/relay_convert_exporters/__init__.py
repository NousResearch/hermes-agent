from hermes_upgrade.passes.api import Variant

from . import offline

ROUTINE = "relay-convert-exporters"
VARIANTS = tuple(
    Variant(ROUTINE, since, offline.pending, run=offline.run) for since in ("0.21.4", "0.21.6", "0.21.7")
)
__all__ = ["ROUTINE", "VARIANTS"]
