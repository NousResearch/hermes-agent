"""state-title-unique variants in data order."""

from hermes_upgrade.passes.api import Variant

from . import since_0_20_0, since_0_21_6

VARIANTS = (
    Variant(
        since_0_20_0.ROUTINE, since_0_20_0.SINCE, since_0_20_0.pending,
        phases={"attempt": since_0_20_0.run_attempt, "retry": since_0_20_0.run_retry},
        convergence="coordinated", requires=("sessions-duplicate-titles", "state-title-unique/retry"),
    ),
    Variant(
        since_0_21_6.ROUTINE,
        since_0_21_6.SINCE,
        {"attempt": since_0_21_6.pending_attempt, "retry": since_0_21_6.pending},
        phases={"attempt": since_0_21_6.run_attempt, "retry": since_0_21_6.run_retry},
        convergence="coordinated",
        requires=("sessions-duplicate-titles", "state-title-unique/retry"),
    ),
)
