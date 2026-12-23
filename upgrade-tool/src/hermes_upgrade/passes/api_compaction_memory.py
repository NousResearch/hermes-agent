"""Persisted launch and store eligibility for the startup sweep, never a past serving roster."""

from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.responses_open_memory import api_startup, gateway_launch_selected


@dataclass(frozen=True, slots=True)
class Memory:
    eligible: bool


type State = PassState[Memory]


@dataclass(slots=True)
class Sweep:
    ids: tuple[str, ...] = ()
    scan_failed: bool = False
    attempted: bool = False


def api_sweep_proven(ctx: StepContext, home: HomeView, machine: Machine) -> bool:
    if not gateway_launch_selected(ctx, home, machine) or home.id in ctx.held:
        return False
    return home.store_exists("state.db") and api_startup(home, ctx.target, machine).publication
