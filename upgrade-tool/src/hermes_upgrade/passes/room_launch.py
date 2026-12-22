"""Root gateway boot and its served placements, not independent named starts."""

from dataclasses import replace

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.launch import LaunchScope, resolve_launch_scope
from hermes_upgrade.passes.machine import Machine


def root_launch(ctx: StepContext, machine: Machine) -> LaunchScope | None:
    # Scheduler heartbeat bounds are irrelevant here. Reserve clock samples for actual writes.
    scope = resolve_launch_scope(ctx.homes, ctx.target, machine=replace(machine, now=lambda: None))
    root = ctx.root
    if scope.gateway_start_established(root) is True and scope.gateway_launch_home(root) is root:
        return scope
    return None
