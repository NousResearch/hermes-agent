"""Plan-derived literal imports for the independence checker and frozen packagers."""

from importlib.util import find_spec

from hermes_upgrade.engine.api import Hold, Migration, UpgradeError
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Binding, Deviation, Registry, Variant


def _build() -> Registry:
    bindings = {}
    variants = []
    guards = {}
    for name, load in plan.LOAD.items():
        if find_spec(f"{__package__}.{name.replace('-', '_')}") is None:
            continue
        module = load()  # Errors inside present modules must propagate.
        if not isinstance(module.BINDING, Binding):
            raise UpgradeError(f"{name}: invalid BINDING")
        bindings[name] = module.BINDING
        guards[name] = getattr(module, "HOLDS", ())
        if not isinstance(guards[name], tuple) or not all(isinstance(h, Hold) for h in guards[name]):
            raise UpgradeError(f"{name}: invalid HOLDS")
        allowed = {(s.routine, s.since) for seq in plan.PLANS.values() for s in seq.get(name, ())}
        if not isinstance(module.VARIANTS, tuple):
            raise UpgradeError(f"{name}: invalid VARIANTS")
        for variant in module.VARIANTS:
            if not isinstance(variant, Variant) or (variant.routine, variant.since) not in allowed:
                raise UpgradeError(f"{name}: unplanned variant")
            variants.append(variant)
    return Registry(plan.PLANS, plan.PASSES, bindings, variants, guards)


_registry = _build()
coverage = _registry.coverage
steps = _registry.complete_steps
holds = _registry.holds


def deviations() -> tuple[tuple[str, str, Deviation], ...]:
    return tuple((v.routine, v.since, d) for v in _registry.variants.values() for d in v.deviations)


def migration(source: str, target: str) -> Migration:
    """Build the executable portion, including the complete passes' whole-home guards."""
    return Migration(source, target, steps=steps(target), holds=holds(target))
