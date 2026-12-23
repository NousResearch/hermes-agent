from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_20_6 as desktop
from . import since_0_22_1 as gateway

ROUTINE = gateway.ROUTINE
_S02 = Deviation(
    "S02",
    "Through 0.22.0 and at 0.22.2 unowned rows keep their NULL or SQLite-blank profile_name where the "
    "Desktop's serving home is not established: another home's store, an active_profile the start refuses, "
    "or from 0.21.1 a named profile's store with no name in active_profile",
    "The Desktop start stamps its primary backend's own store only; which home that is can depend on "
    "Electron state outside the home (a score of store size and age at that start); from 0.22.1 every "
    "gateway authority start stamps the same rows",
    "docs/catalogue/state-backfills.md#sessions-owner-profile (Left for Hermes S02)",
)
VARIANTS = (
    Variant(ROUTINE, desktop.SINCE, desktop.pending, run=desktop.run, deviations=(_S02,)),
    Variant(ROUTINE, gateway.SINCE, gateway.pending, run=gateway.run),
)

__all__ = ["ROUTINE", "VARIANTS"]
