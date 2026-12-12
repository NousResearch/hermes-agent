"""One Step per pass. The binding owns I/O and transactions; routines own transformations."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from sqlite3 import Connection
from types import MappingProxyType
from typing import Literal, Never

from hermes_upgrade.engine.api import Hold, HomeView, Scope, Step, StepContext, UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.machine import Machine


@dataclass(frozen=True, slots=True)
class Slot:
    routine: str
    phase: str | None
    since: str

    @property
    def name(self) -> str:
        return self.routine if self.phase is None else f"{self.routine}/{self.phase}"


@dataclass(frozen=True, slots=True)
class Pass:
    id: str
    scope: Scope
    kind: str
    datum_kind: Literal["fixed", "family", "tree"]
    datum: str


@dataclass(frozen=True, slots=True)
class Member:
    """Evidence key (relative path or path#member) and its owning overlay view."""

    home: HomeView
    key: str


@dataclass(frozen=True, slots=True)
class Deviation:
    id: str
    what: str
    why: str
    catalogue_ref: str

    def __post_init__(self) -> None:
        if not all(s.strip() for s in (self.id, self.what, self.why, self.catalogue_ref)):
            raise ValueError("deviation requires id, what, why and catalogue reference")


@dataclass(frozen=True, slots=True)
class Settings:
    foreign_keys: bool
    source: str

    def apply(self, db: Connection) -> None:
        if db.in_transaction or not self.source:
            raise UpgradeError("connection settings require provenance and autocommit")
        db.execute("PRAGMA foreign_keys=ON" if self.foreign_keys else "PRAGMA foreign_keys=OFF")
        if db.execute("PRAGMA foreign_keys").fetchone()[0] != int(self.foreign_keys):
            raise UpgradeError("foreign key setting rejected")


@dataclass(frozen=True, slots=True)
class Group:
    """Inclusive, contiguous span of slot names. Source documents the boundary after last."""

    first: str
    last: str
    mode: Literal["atomic", "autocommit"]
    source: str
    settings: Settings | None = None


class StopMember(Exception):
    """Exit this member, not the migration."""


@dataclass(slots=True)
class _Bar:
    total: int
    offset: int = 0
    weight: int = 0
    sent: int = 0

    def update(self, ctx: StepContext, done: int, total: int) -> None:
        if not 0 <= done <= total or not total:
            raise ValueError("invalid progress")
        value = self.offset + self.weight * done // total
        if value > self.sent:
            ctx.progress(value, self.total)
            self.sent = value


@dataclass(slots=True)
class PassState[E]:
    """Fresh per member open. A damage hold applies to this member's remaining publications."""

    target: str
    home: HomeView
    key: str
    extra: E
    ctx: StepContext
    machine: Machine = field(default_factory=Machine.current)
    _bar: _Bar | None = None
    _damage: set[str] = field(default_factory=set, init=False)

    @property
    def held(self) -> bool:
        return bool(self._damage)

    def hold(self, damage_id: str, message: str) -> None:
        if damage_id not in self._damage:
            self._damage.add(damage_id)
            self.ctx.owe("damaged", f"{damage_id}: {message}")

    def stop(self, damage_id: str, message: str) -> Never:
        self.hold(damage_id, message)
        raise StopMember

    @contextmanager
    def suppressed(self, error: type[Exception], *, source: str) -> Iterator[None]:
        if not source.strip():
            raise ValueError("missing exception boundary source")
        try:
            yield
        except StopMember, RollbackGroup:
            raise
        except error:
            return

    @property
    def weight(self) -> int:
        return self._bar.weight if self._bar else 0

    def progress(self, done: int, total: int) -> None:
        if self._bar is None:
            self.ctx.progress(done, total)
        else:
            self._bar.update(self.ctx, done, total)


type _Action[W, E] = Callable[[W, PassState[E]], None]
type _Predicate[W, E] = Callable[[W, PassState[E]], bool]


@dataclass(frozen=True, slots=True)
class Variant[W, E]:
    """Exactly one action or named phases. A single read-only pending applies to every slot;
    a mapping must cover precisely the phase keys. needed ORs these on the original reader.
    On apply every phase rechecks its guard on current work, even if its own pending was false.
    Coordinated convergence names later routine[/phase] slots, not other membership versions.
    """

    routine: str
    since: str
    pending: _Predicate[W, E] | Mapping[str, _Predicate[W, E]]
    run: _Action[W, E] | None = None
    phases: Mapping[str, _Action[W, E]] = field(default_factory=dict)
    convergence: Literal["standalone", "coordinated"] = "standalone"
    requires: tuple[str, ...] = ()
    publishes: bool = False
    deviations: tuple[Deviation, ...] = ()

    def __post_init__(self) -> None:
        if not all(isinstance(d, Deviation) for d in self.deviations):
            raise ValueError("invalid deviation")
        object.__setattr__(self, "phases", MappingProxyType(dict(self.phases)))
        if isinstance(self.pending, Mapping):
            object.__setattr__(self, "pending", MappingProxyType(dict(self.pending)))
        if (self.run is not None) == bool(self.phases):
            raise ValueError(f"{self.routine}: supply run or phases")
        if isinstance(self.pending, Mapping):
            if (
                not self.phases
                or self.pending.keys() != self.phases.keys()
                or not all(map(callable, self.pending.values()))
            ):
                raise ValueError(f"{self.routine}: predicates must match phases")
        elif not callable(self.pending):
            raise ValueError(f"{self.routine}: invalid predicate")
        if not all(map(callable, self.phases.values())) or (self.run is not None and not callable(self.run)):
            raise ValueError(f"{self.routine}: invalid action")
        if self.convergence not in ("standalone", "coordinated") or bool(self.requires) != (
            self.convergence == "coordinated"
        ):
            raise ValueError(f"{self.routine}: only coordinated variants require later slots")


@dataclass(frozen=True, slots=True)
class _Bound[W, E]:
    name: str
    variant: Variant[W, E]
    pending: _Predicate[W, E]
    run: _Action[W, E]


class RollbackGroup(Exception):
    """After state.hold(), abort this atomic group only, preserving earlier groups."""


@dataclass(frozen=True, slots=True)
class Binding[W, E]:
    """open_work(ctx, member, write, machine) yields (work, extra); never close engine stores.
    members and writes are read-only. weights takes one pre-write snapshot per eligible member.
    groups partitions a SQLite sequence in plan order. machine=None observes the host at execution.
    """

    open_work: Callable[[StepContext, Member, bool, Machine], AbstractContextManager[tuple[W, E]]]
    members: Callable[[StepContext], Iterable[Member]] | None = None
    writes: Callable[[StepContext, Member], Iterable[Member]] | None = None
    verify: Callable[[StepContext], None] | None = None
    groups: Mapping[str, tuple[Group, ...]] = field(default_factory=dict)
    weights: Callable[[StepContext, Member], Mapping[str, int]] | None = None
    machine: Machine | None = None
    settings: Mapping[str, Settings] = field(default_factory=dict)
    admit: _Predicate[W, E] | None = None
    progress_key: Callable[[W], object] | None = None

    def __post_init__(self) -> None:
        if not callable(self.open_work) or any(
            x is not None and not callable(x)
            for x in (self.members, self.writes, self.verify, self.weights, self.progress_key, self.admit)
        ):
            raise ValueError("invalid binding callback")

    def _partition(
        self, target: str, spec: Pass, actions: tuple[_Bound[W, E], ...]
    ) -> tuple[tuple[Group | None, tuple[_Bound[W, E], ...]], ...]:
        if not self.groups and spec.kind != "sqlite connection":
            return ((None, actions),)
        names = [a.name for a in actions]
        start = 0
        result = []
        for g in self.groups.get(target, ()):
            if (
                start >= len(names)
                or names[start] != g.first
                or g.last not in names[start:]
                or g.mode not in ("atomic", "autocommit")
                or not g.source
            ):
                raise UpgradeError(f"{spec.id}: invalid group {g} at {target}")
            end = names.index(g.last, start) + 1
            if g.settings and target not in self.settings:
                raise UpgradeError("group override requires connection defaults")
            result.append((g, actions[start:end]))
            start = end
        if start != len(names):
            raise UpgradeError(f"{spec.id}: uncovered transaction slots at {target}: {names[start:]}")
        return tuple(result)

    def step(self, target: str, spec: Pass, actions: tuple[_Bound[W, E], ...]) -> Step:
        if self.members is None and spec.datum_kind != "fixed":
            raise UpgradeError(f"{spec.id}: supply members for {spec.datum}")
        groups = self._partition(target, spec, actions)

        def blocked(ctx: StepContext, m: Member) -> bool:
            return m.home.id in ctx.held or ctx.evidence.later_than(m.home.id, m.key, target)

        def candidates(ctx: StepContext) -> Iterator[Member]:
            if ctx.home.id in ctx.held or (
                spec.datum_kind == "fixed" and ctx.evidence.later_than(ctx.home.id, spec.datum, target)
            ):
                return
            members = self.members(ctx) if self.members else (Member(ctx.home, spec.datum),)
            for m in members:
                if not blocked(ctx, m):
                    yield m

        defaults = self.settings.get(target)

        def probe(ctx: StepContext, m: Member, machine: Machine) -> tuple[str, ...]:
            with self.open_work(ctx, m, False, machine) as (work, extra):
                state = PassState(target, m.home, m.key, extra, ctx, machine)
                if self.admit and not self.admit(work, state):
                    return ()
                return tuple(a.name for a in actions if a.pending(work, state))

        def needed(ctx: StepContext) -> bool:
            machine = self.machine or Machine.current()
            return any(probe(ctx, m, machine) for m in candidates(ctx))

        def token(work: W) -> object:
            if self.progress_key:
                return self.progress_key(work)
            if isinstance(work, Connection):
                return work.total_changes, work.execute("pragma schema_version").fetchone()[0]
            return None

        def run_groups(work: W, state: PassState[E], weights: Mapping[str, int], bar: _Bar) -> None:
            if defaults:
                defaults.apply(work)
            for span, group in groups:
                atomic = span and span.mode == "atomic"
                if atomic and not isinstance(work, Connection):
                    raise UpgradeError("atomic group requires SQLite")
                if span and span.settings:
                    span.settings.apply(work)
                try:
                    with sqlitex.transaction(work) if atomic else nullcontext():
                        for a in group:
                            bar.weight = weights.get(a.name, 0)
                            if not (a.variant.publishes and state.held):
                                a.run(work, state)
                            if bar.weight:
                                bar.update(state.ctx, 1, 1)
                                bar.offset += bar.weight
                except RollbackGroup:
                    if not atomic or not state.held:
                        raise
                finally:
                    if span and span.settings and defaults:
                        defaults.apply(work)

        def settle(
            ctx: StepContext,
            m: Member,
            machine: Machine,
            pending: tuple[str, ...],
            weights: Mapping[str, int],
            bar: _Bar,
        ) -> None:
            start = bar.offset
            for attempt in range(4):
                # Reuse the same interval on reopens. _Bar.sent never retreats.
                bar.offset = start
                with self.open_work(ctx, m, True, machine) as (work, extra):
                    state = PassState(target, m.home, m.key, extra, ctx, machine, bar)
                    before = token(work)
                    try:
                        run_groups(work, state, weights, bar)
                    except StopMember:
                        return
                    changed = before != token(work)
                if state.held:
                    return
                remaining = probe(ctx, m, machine)
                if not remaining:
                    return
                if attempt == 3 or (not changed and remaining == pending):
                    state.hold(spec.id, "Unsettled slots: " + ", ".join(remaining))
                    return
                pending = remaining

        def apply(ctx: StepContext) -> None:
            machine = self.machine or Machine.current()
            jobs = []
            for m in tuple(candidates(ctx)):
                pending = probe(ctx, m, machine)
                if not pending:
                    continue
                if self.writes and any(blocked(ctx, out) for out in self.writes(ctx, m)):
                    ctx.owe(spec.id, f"{spec.id}: dependent data held or newer than {target}")
                    continue
                weights = dict(self.weights(ctx, m)) if self.weights else {}
                if weights.keys() - {a.name for a in actions} or any(v < 0 for v in weights.values()):
                    raise UpgradeError(f"{spec.id}: invalid progress weights")
                jobs.append((m, pending, weights))
            bar = _Bar(sum(sum(w.values()) for _, _, w in jobs))
            for m, pending, weights in jobs:
                end = bar.offset + sum(weights.values())
                settle(ctx, m, machine, pending, weights, bar)
                bar.offset = end

        return Step(
            spec.id,
            spec.id,
            spec.scope,
            needed,
            apply,
            self.verify,
            spec.datum if spec.datum_kind == "fixed" else None,
        )


@dataclass(frozen=True, slots=True)
class Coverage:
    implemented_passes: tuple[str, ...]
    missing_passes: tuple[str, ...]
    implemented_slots: tuple[Slot, ...]
    missing_slots: tuple[Slot, ...]


class Registry:
    """Exact membership only. A partially implemented sequence is never published."""

    def __init__(
        self,
        plans: Mapping[str, Mapping[str, tuple[Slot, ...]]],
        passes: Mapping[str, Pass],
        bindings: Mapping[str, Binding],
        variants: Iterable[Variant],
        holds: Mapping[str, tuple[Hold, ...] | Mapping[str, tuple[Hold, ...]]] | None = None,
    ) -> None:
        if any(not isinstance(b, Binding) or n not in passes for n, b in bindings.items()):
            raise UpgradeError("invalid binding")
        self.plans = MappingProxyType(
            {t: MappingProxyType({n: tuple(seq) for n, seq in plan.items()}) for t, plan in plans.items()}
        )
        self.passes = MappingProxyType(dict(passes))
        self.bindings = MappingProxyType(dict(bindings))
        self._holds = MappingProxyType(dict(holds or {}))
        for name, guards in self._holds.items():
            # A tuple holds at every target; a mapping gives each target's holds.
            groups = tuple(guards.values()) if isinstance(guards, dict) else (guards,)
            if (
                name not in bindings
                or (isinstance(guards, dict) and not set(guards) <= set(self.plans))
                or not all(
                    isinstance(g, tuple) and all(isinstance(h, Hold) and callable(h.applies) for h in g)
                    for g in groups
                )
            ):
                raise UpgradeError(f"{name}: invalid holds")
        registered: dict[tuple[str, str], Variant] = {}
        known: dict[tuple[str, str], set[str | None]] = {}
        for plan in self.plans.values():
            for seq in plan.values():
                for slot in seq:
                    known.setdefault((slot.routine, slot.since), set()).add(slot.phase)
        for variant in variants:
            if not isinstance(variant, Variant):
                raise UpgradeError("invalid variant")
            key = variant.routine, variant.since
            expected = known.get(key)
            if expected != set(variant.phases or (None,)):
                raise UpgradeError(f"unplanned or incomplete phases for {key}")
            if key in registered:
                raise UpgradeError(f"duplicate variant {key}")
            registered[key] = variant
        self.variants = MappingProxyType(registered)
        for target, passes_at_target in plans.items():
            for seq in passes_at_target.values():
                seen = set()
                for i, s in enumerate(seq):
                    key = s.routine, s.since
                    if key not in seen and (v := self.variants.get(key)):
                        missing = set(v.requires) - {a.name for a in seq[i + 1 :]}
                        if missing:
                            raise UpgradeError(f"{target}: {s.name} requires later slots {sorted(missing)}")
                    seen.add(key)

    def _lookup(self, slot: Slot) -> _Bound | None:
        v = self.variants.get((slot.routine, slot.since))
        if v is None:
            return None
        action = v.run if slot.phase is None else v.phases.get(slot.phase)
        if action is None:
            return None
        predicate = v.pending[slot.phase] if isinstance(v.pending, Mapping) else v.pending
        return _Bound(slot.name, v, predicate, action)

    def resolve(self, target: str, slot: Slot) -> _Bound:
        result = self._lookup(slot)
        if result is None:
            raise UpgradeError(f"missing {slot.name}@{slot.since} for target {target}")
        return result

    def _step(self, target: str, name: str) -> Step:
        return self.bindings[name].step(
            target, self.passes[name], tuple(self.resolve(target, s) for s in self.plans[target][name])
        )

    def steps(self, target: str) -> tuple[Step, ...]:
        """Strict: fail eagerly on incomplete bound passes (useful for isolated tests)."""
        return tuple(self._step(target, n) for n in self.plans[target] if n in self.bindings)

    def complete_steps(self, target: str) -> tuple[Step, ...]:
        return tuple(self._step(target, n) for n in self._coverage(target).implemented_passes)

    def holds(self, target: str) -> tuple[Hold, ...]:
        found: list[Hold] = []
        for name in self._coverage(target).implemented_passes:
            declared = self._holds.get(name, ())
            found.extend(declared.get(target, ()) if isinstance(declared, dict) else declared)
        return tuple(found)

    def _coverage(self, target: str) -> Coverage:
        ready, absent, found, missing = [], [], [], []
        for name, slots in self.plans[target].items():
            complete = name in self.bindings
            for slot in slots:
                if self._lookup(slot) is None:
                    missing.append(slot)
                    complete = False
                else:
                    found.append(slot)
            (ready if complete else absent).append(name)
        return Coverage(tuple(ready), tuple(absent), tuple(found), tuple(missing))

    def coverage(self) -> dict[str, Coverage]:
        return {target: self._coverage(target) for target in self.plans}
