"""Register the request-only operation in every planned cell."""

from hermes_upgrade.passes.api import Variant

from . import offline

VARIANTS = tuple(
    Variant("jobs-pause-legacy-bot-routines", since, offline.pending, run=offline.run)
    for since in ("0.20.3", "0.20.6", "0.21.0", "0.21.3", "1.0.0")
)
