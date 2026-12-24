"""Plan-derived literal imports for the independence checker and frozen packagers."""

from collections.abc import Mapping
from importlib.util import find_spec

from hermes_upgrade.engine.api import Migration, UpgradeError
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Binding, Deviation, NoticePredicate, Registry, Variant


def _build() -> Registry:
    bindings = {}
    variants = []
    guards = {}
    predicates = {}
    for name, load in plan.LOAD.items():
        if find_spec(f"{__package__}.{name.replace('-', '_')}") is None:
            continue
        module = load()  # Errors inside present modules must propagate.
        if not isinstance(module.BINDING, Binding):
            raise UpgradeError(f"{name}: invalid BINDING")
        bindings[name] = module.BINDING
        # A tuple applies at every target; a mapping gives the holds of each target (the damage a
        # release cannot convert changes with its reader).
        guards[name] = getattr(module, "HOLDS", ())
        declared = getattr(module, "NOTICES", {})
        if not isinstance(declared, Mapping):
            raise UpgradeError(f"{name}: NOTICES must map catalogue ids to predicates only")
        for id, predicate in declared.items():
            if id not in plan.NOTICES:
                raise UpgradeError(f"{name}: unknown notice {id}")
            owner = plan.NOTICES[id][1]
            if owner != name:
                raise UpgradeError(f"{name}: notice {id} belongs to {owner}")
            if type(predicate) is not NoticePredicate:
                raise UpgradeError(f"{name}: notice {id} must supply a predicate only")
            predicates[id] = predicate
        allowed = {(s.routine, s.since) for seq in plan.PLANS.values() for s in seq.get(name, ())}
        if not isinstance(module.VARIANTS, tuple):
            raise UpgradeError(f"{name}: invalid VARIANTS")
        for variant in module.VARIANTS:
            if not isinstance(variant, Variant) or (variant.routine, variant.since) not in allowed:
                raise UpgradeError(f"{name}: unplanned variant")
            variants.append(variant)
    return Registry(
        plan.PLANS, plan.PASSES, bindings, variants, guards,
        notice_rows=plan.NOTICES, notice_predicates=predicates,
        notice_triggers=getattr(plan, 'NOTICE_TRIGGERS', {}),
    )


_registry = _build()
coverage = _registry.coverage
steps = _registry.complete_steps
holds = _registry.holds
notices = _registry.notices
notice_coverage = _registry.notice_coverage


def deviations() -> tuple[tuple[str, str, Deviation], ...]:
    return tuple((v.routine, v.since, d) for v in _registry.variants.values() for d in v.deviations)


def migration(source: str, target: str) -> Migration:
    """Build the executable portion, including notices and complete passes' whole-home guards."""
    return Migration(source, target, steps=steps(target), notices=notices(target), holds=holds(target))
