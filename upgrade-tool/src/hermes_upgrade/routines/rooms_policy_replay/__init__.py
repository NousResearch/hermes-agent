from hermes_upgrade.passes.api import Variant

from . import offline

VARIANTS = tuple(
    Variant("rooms-policy-replay", since, offline.pending, run=offline.apply)
    for since in ("0.21.0", "0.21.1", "0.22.1", "0.22.6", "0.22.7", "0.23.0", "0.23.1")
)
