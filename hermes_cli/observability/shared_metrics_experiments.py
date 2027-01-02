"""Feature tests in the shared metrics: which half of a test this install is in, and the routine offer's outcomes.

The daily install snapshot carries one field per test, ``experiment_<name>``: ``on``, ``off`` or ``none``
(not in the test). ``hermes_cli/experiments.py::experiment_group`` draws and keeps the group on this
machine; only the closed value leaves. ``hermes.routine_offer.count`` counts offers to repeat a finished
task on a schedule: shown, accepted, declined. Never the task, the job or its schedule.

The contract imports this module at load time, so it never imports the contract at module level.
"""

from __future__ import annotations

# Every test, running or finished. A name stays after its test ends: rows that carry it must still package.
EXPERIMENTS = ("routine_offer",)
EXPERIMENT_SNAPSHOT_DIMENSIONS = {f"experiment_{name}": frozenset({"none", "off", "on"}) for name in EXPERIMENTS}

ROUTINE_OFFER_METRIC = "hermes.routine_offer.count"
ROUTINE_OFFER_EVENTS = frozenset({"accepted", "declined", "shown"})


def experiment_snapshot_fields() -> dict[str, str]:
    """Read (and, on a machine that can join, draw) each group. Snapshots are only taken once the metrics
    question is answered, so the undrawn ``off`` of an undecided machine never reaches one."""
    from hermes_cli.experiments import experiment_group

    return {f"experiment_{name}": experiment_group(name) or "none" for name in EXPERIMENTS}


def routine_offer_fields(*, event: str, surface: str) -> dict[str, str] | None:
    from .shared_metrics_contract import execution_surface

    if event not in ROUTINE_OFFER_EVENTS:
        return None
    return {"event": event, "execution_surface": execution_surface({"execution_surface": surface})}
