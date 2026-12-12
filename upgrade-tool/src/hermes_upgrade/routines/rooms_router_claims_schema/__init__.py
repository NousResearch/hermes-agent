from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_23_0 as claims

VARIANTS = (
    Variant(
        claims.ROUTINE, claims.SINCE, claims.pending, run=claims.run, publishes=True,
        deviations=(Deviation(
            "G24", "Roll back this staged opener if the tagged router declaration fails.",
            "Publish no partial write to a store rejected by the router declaration.",
            "docs/catalogue/gateway.md#rooms-router-claims-schema",
        ),),
    ),
)
