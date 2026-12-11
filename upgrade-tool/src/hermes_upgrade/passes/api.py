"""One Step per pass. The pass owns I/O; variants only see its work and typed state."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Literal

from hermes_upgrade.engine.api import HomeView, Scope, Step, StepContext, UpgradeError


@dataclass(frozen=True, slots=True)
class Slot:
    """One placement in a target's sequence, including the exact membership cell."""

    routine: str
    phase: str | None
    since: str


@dataclass(frozen=True, slots=True)
class Pass:
    """Verbatim catalogue metadata. A family description is not an engine path."""

    id: str
    scope: Scope
    kind: str
    datum_kind: Literal['fixed', 'family', 'tree']
    datum: str


@dataclass(frozen=True, slots=True)
class Member:
    """An evidence key (relative path or path#member) and its owning overlay view."""

    home: HomeView
    key: str


@dataclass(frozen=True, slots=True)
class PassState[E]:
    """Fresh per open. Keep mutable pass-specific memory in an E dataclass."""

    target: str
    home: HomeView
    key: str
    extra: E
    ctx: StepContext


type _Action[W, E] = Callable[[W, PassState[E]], None]


@dataclass(frozen=True, slots=True)
class Variant[W, E]:
    """pending is read-only. Actions recheck their own guards on the current work."""

    routine: str
    since: str
    pending: Callable[[W, PassState[E]], bool]
    run: _Action[W, E] | None = None
    phases: Mapping[str, _Action[W, E]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.run is not None) == bool(self.phases):
            raise ValueError(f'{self.routine}@{self.since}: provide either run or named phases')


@dataclass(frozen=True, slots=True)
class Binding[W, E]:
    """A pass module exports one binding. Register it by catalogue id in registry.py.

    open_work(ctx, member, write) yields (work, extra). With write=False use only readers;
    represent absence in work so pending can decide whether to create. With write=True open
    one staged object and finish the save/transaction on successful context exit only.

    members(ctx) enumerates independent units in release order, including configured paths
    and cross-home placements. Use the same keys as Marker.members. Omit for a fixed datum.
    writes(ctx, member) lists ALL additional dependent outputs before opening for write;
    group interdependent edits under one member, never as independent siblings. Both callbacks
    must be read-only. A later sibling is skipped; a blocked group is owed as a whole.
    """

    open_work: Callable[[StepContext, Member, bool], AbstractContextManager[tuple[W, E]]]
    members: Callable[[StepContext], Iterable[Member]] | None = None
    writes: Callable[[StepContext, Member], Iterable[Member]] | None = None
    verify: Callable[[StepContext], None] | None = None

    def step(self, target: str, spec: Pass, actions: tuple[tuple[Variant[W, E], _Action[W, E]], ...]) -> Step:
        """Bind resolved slots once, before the engine evaluates any predicates."""
        if self.members is None and spec.datum_kind in ('family', 'tree'):
            raise UpgradeError(f'{spec.id}: supply members for {spec.datum}')

        def later(ctx: StepContext, member: Member) -> bool:
            return ctx.evidence.later_than(member.home.id, member.key, target)

        def pending(ctx: StepContext, member: Member) -> bool:
            with self.open_work(ctx, member, False) as (work, extra):
                state = PassState(target, member.home, member.key, extra, ctx)
                return any(variant.pending(work, state) for variant, _ in actions)

        def candidates(ctx: StepContext) -> Iterator[Member]:
            if self.members is None:
                yield Member(ctx.home, spec.datum)
            else:
                for member in self.members(ctx):
                    if not later(ctx, member):
                        yield member

        def needed(ctx: StepContext) -> bool:
            return any(pending(ctx, m) for m in candidates(ctx))

        def apply(ctx: StepContext) -> None:
            # Never cache views from needed. Recheck each sibling, not just the first match.
            for member in tuple(candidates(ctx)):
                if self.members is not None and not pending(ctx, member):
                    continue
                if self.writes is not None:
                    outputs = (member, *self.writes(ctx, member))
                    if any(later(ctx, output) for output in outputs):
                        ctx.owe(spec.id, f'{spec.id}: dependent data newer than {target}')
                        continue
                with self.open_work(ctx, member, True) as (work, extra):
                    state = PassState(target, member.home, member.key, extra, ctx)
                    for _, action in actions:
                        action(work, state)

        # A multi-output step must get to apply to report a veto, even on its primary path.
        datum = spec.datum if spec.datum_kind == 'fixed' and self.writes is None else None
        return Step(spec.id, spec.id, spec.scope, needed, apply, self.verify, datum)


@dataclass(frozen=True, slots=True)
class Coverage:
    """Slots count independently of pass I/O; a complete pass requires both."""

    implemented_passes: tuple[str, ...]
    missing_passes: tuple[str, ...]
    implemented_slots: tuple[Slot, ...]
    missing_slots: tuple[Slot, ...]


class Registry:
    """Join generated sequences to explicit imports. No version arithmetic or best-match fallback."""

    def __init__(self, plans: Mapping[str, Mapping[str, tuple[Slot, ...]]], passes: Mapping[str, Pass],
                 bindings: Mapping[str, Binding], variants: Iterable[Variant]) -> None:
        self.plans = plans
        self.passes = passes
        self.bindings = bindings
        self.variants: dict[tuple[str, str], Variant] = {}
        for variant in variants:
            key = variant.routine, variant.since
            if key in self.variants:
                raise UpgradeError(f'duplicate variant {key}')
            self.variants[key] = variant

    def _lookup(self, slot: Slot) -> tuple[Variant, _Action] | None:
        variant = self.variants.get((slot.routine, slot.since))
        if variant is None:
            return None
        action = variant.run if slot.phase is None else variant.phases.get(slot.phase)
        return (variant, action) if action is not None else None

    def resolve(self, target: str, slot: Slot) -> tuple[Variant, _Action]:
        """Resolve eagerly: not even a false needed predicate can hide a missing phase."""
        result = self._lookup(slot)
        if result is None:
            phase = f'/{slot.phase}' if slot.phase else ''
            raise UpgradeError(f'missing {slot.routine}{phase}@{slot.since} for target {target}')
        return result

    def steps(self, target: str) -> tuple[Step, ...]:
        """Unregistered passes are under construction. Registered ones must be complete."""
        return tuple(
            self.bindings[name].step(target, self.passes[name], tuple(self.resolve(target, s) for s in slots))
            for name, slots in self.plans[target].items() if name in self.bindings
        )

    def coverage(self) -> dict[str, Coverage]:
        reports = {}
        for target, passes in self.plans.items():
            ready, absent, found, missing = [], [], [], []
            for name, slots in passes.items():
                complete = name in self.bindings
                for slot in slots:
                    if self._lookup(slot) is None:
                        missing.append(slot)
                        complete = False
                    else:
                        found.append(slot)
                (ready if complete else absent).append(name)
            reports[target] = Coverage(tuple(ready), tuple(absent), tuple(found), tuple(missing))
        return reports
