from hermes_upgrade.passes.api import Deviation, Variant

from . import payload
from .payload import scan

ROUTINE = "admissions-compact-api-payload"
_S21 = Deviation("S21", "Keep ambiguous inline media unchanged",
                 "Incomplete correspondence does not prove a retained copy for every image",
                 "state-backfills.md S21")
VARIANTS = tuple(Variant(ROUTINE, since, payload.pending, run=payload.run, deviations=(_S21,))
                 for since in ("0.22.1", "0.22.3", "0.23.6"))

__all__ = ["ROUTINE", "VARIANTS", "scan"]
