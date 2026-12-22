from hermes_upgrade.passes.api import Variant

from .schema import pending, run

ROUTINE = "response-schema"
VARIANTS = tuple(Variant(ROUTINE, since, pending, run=run) for since in ("0.20.0", "0.22.1"))
__all__ = ["ROUTINE", "VARIANTS", "pending"]
