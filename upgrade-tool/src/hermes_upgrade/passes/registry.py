"""Static pass table: import each finished module and add 'pass-id': module.BINDING."""

from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Binding, Registry
from hermes_upgrade.routines import VARIANTS

BINDINGS: dict[str, Binding] = {}
_registry = Registry(plan.PLANS, plan.PASSES, BINDINGS, VARIANTS)
steps = _registry.steps
coverage = _registry.coverage
