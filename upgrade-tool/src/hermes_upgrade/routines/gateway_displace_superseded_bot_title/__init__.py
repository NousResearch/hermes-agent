from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_22_6 as first
from . import since_0_23_1 as archive
from . import since_0_23_6 as guarded
from .displace import unresolved_title

ROUTINE = "gateway-displace-superseded-bot-title"
_G10 = Deviation(
    "G10",
    "Displace the title only where the lane's current routing entry is proved from stored data: a key this "
    "home owns, in the serving process's default sessions directory, a readable primary scope with one live "
    "entry for the route and no disagreeing mirror copy; every other holder keeps the canonical title",
    "The tagged boot reads the entry through the routing loader, whose conversions belong to route-load; "
    "an unproved route must not rename a conversation (the next Hermes start repeats the check)",
    "docs/catalogue/gateway.md#gateway-displace-superseded-bot-title (Left for Hermes G10, Residual G09)",
)
VARIANTS = (
    Variant(ROUTINE, first.SINCE, first.pending, run=first.run, deviations=(_G10,)),
    Variant(ROUTINE, archive.SINCE, archive.pending, run=archive.run, deviations=(_G10,)),
    Variant(ROUTINE, guarded.SINCE, guarded.pending, run=guarded.run, deviations=(_G10,)),
)

__all__ = ["ROUTINE", "VARIANTS", "unresolved_title"]
