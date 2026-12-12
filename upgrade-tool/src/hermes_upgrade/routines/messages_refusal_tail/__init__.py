"""messages-refusal-tail variants in data order."""

from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_23_1

VARIANTS = (
    Variant(
        since_0_23_1.ROUTINE, since_0_23_1.SINCE, since_0_23_1.pending, run=since_0_23_1.run, publishes=True,
        deviations=(Deviation(
            "S01", "Keep unresolved legacy worker candidates queued without publishing completion.",
            "Offline refusal repair must not treat a worker without a sweep receipt as a chat.",
            "state-backfills.md §3 messages-refusal-tail",
        ),),
    ),
)
