"""One Step per pass. The binding owns I/O and transactions; routines own transformations."""

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from sqlite3 import Connection
from sqlite3 import Error as SQLiteError
from types import MappingProxyType
from typing import Literal, Never, Protocol, cast

from hermes_upgrade.engine.api import Hold, HomeView, Notice, Scope, Step, StepContext, UpgradeError
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.notice_text import render_notice, template_names
from hermes_upgrade.lib.rowid import RowId
from hermes_upgrade.passes.admission import Guard, PassViolation, _owe, guarded_views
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
    """Overlay key and owning view; optionally check a separately dated component."""

    home: HomeView
    key: str
    evidence_key: str | None = None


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
    on_transaction_error: Callable[[PassState, SQLiteError], None] | None = None

    def __post_init__(self) -> None:
        if self.on_transaction_error is not None and (
            self.mode != 'atomic' or not callable(self.on_transaction_error)
        ):
            raise ValueError('transaction error handler requires an atomic group')


class _SuppressedTransaction(Exception):
    """The group's handler explicitly recorded a caught boundary exception."""


class StopMember(Exception):
    """Exit this member, not the migration."""


class StopBeforeOpen(Exception):
    """The tagged opener declined this member before yielding any work."""

    def __init__(self, damage_id: str, message: str) -> None:
        self.damage_id = damage_id
        self.message = message
        super().__init__(f'{damage_id}: {message}')


@dataclass(frozen=True, slots=True)
class Refused:
    """What an opener yields as its facts for a member it leaves alone (the work is not used).

    A refusal while members are admitted is the member's outcome for the whole pair: it is reported
    once, the member is not looked at again and never opened for write. The next pair decides afresh.
    ``final=False`` is for stored permissions the write open repairs before it looks: there the write
    open decides.
    """

    damage_id: str
    message: str
    final: bool = True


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
    invocation: object = None
    _damage: set[str] = field(default_factory=set, init=False)
    _slot: str | None = field(default=None, init=False)
    _caught: dict[str, set[str]] = field(default_factory=dict, init=False)
    _slots: Mapping[str, bool] = field(default_factory=dict, init=False)
    _blocked: set[str] = field(default_factory=set, init=False)
    _hold_all: bool = field(default=False, init=False)
    _closure: Mapping[str, frozenset[str]] = field(default_factory=dict, init=False)
    _admitting: bool = field(default=False, init=False)
    _denied: bool = field(default=False, init=False)
    _preview: bool = field(default=False, init=False)
    _guard: Guard = field(default_factory=Guard, init=False)
    _hold_epoch: int = field(default=0, init=False)
    _stop_recorded: bool = field(default=False, init=False)
    _result_notices: dict[str, tuple[str, str, bool]] | None = field(default=None, init=False)
    _notice_ids: Mapping[str, tuple[str, str]] = field(default_factory=dict, init=False)

    def notice(
        self, id: str, *, integers: Mapping[str, int] = MappingProxyType({}), after_caught: bool = False,
    ) -> None:
        """Queue a catalogue-owned result notice from a successful save, not a predicate.

        A member whose slot caught an error the release catches gives no result notice, because the
        reported result may be the one that failed. ``after_caught=True`` is for a fact no slot decides.
        """
        if self._result_notices is None or id not in self._notice_ids:
            self._guard.fail(f'undeclared result notice or outside save: {id}')
        kind, text = self._notice_ids[id]
        self._result_notices[id] = (kind, _render_notice(self._guard, id, text, integers), after_caught)

    @property
    def blocked_slots(self) -> frozenset[str]:
        """The dependency- and group-closed scoped vetoes, available to the save callback."""
        return frozenset(self._blocked)

    @property
    def held(self) -> bool:
        """Whether the member is under a legacy, all-publications hold."""
        return self._hold_all

    def blocked(self, slot: str) -> bool:
        """Whether a hold vetoes this slot, including a publishing slot under a legacy hold."""
        return slot in self._blocked or (self.held and self._slots.get(slot, False))

    def hold(self, damage_id: str, message: str, *, blocks: Iterable[str] | None = None) -> None:
        """Report damage once per member. Scoped vetoes are legal only in Binding.admit.

        There ``blocks=()`` reports without a veto: damaged input beside data that still converts.
        """
        if blocks is None:
            self._hold_all = True
        else:
            if not self._admitting:
                self._guard.fail('Scoped hold outside read-only admission')
            names = set(blocks)
            if unknown := names.difference(self._slots):
                self._guard.fail(f"Unknown hold slots: {', '.join(sorted(unknown))}")
            self._blocked.update(member for name in names for member in self._closure[name])
        self._hold_epoch += 1
        if damage_id not in self._damage:
            self._damage.add(damage_id)
            if not self._preview:
                self.ctx.owe("damaged", f"{damage_id}: {message}")

    def stop(self, damage_id: str, message: str) -> Never:
        self.hold(damage_id, message)
        self._stop_recorded = True
        raise StopMember

    @contextmanager
    def suppressed(self, error: type[Exception], *, source: str) -> Iterator[None]:
        if not source.strip():
            raise ValueError("missing exception boundary source")
        try:
            yield
        except StopMember, StopBeforeOpen, RollbackGroup, PassViolation:
            raise
        except error as failure:
            if self._slot is not None:
                self._caught.setdefault(self._slot, set()).add(type(failure).__name__)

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


def writable_views(
    ctx: StepContext, m: Member, destinations: Iterable[Member], guard: Guard, *, tree: bool = False,
) -> tuple[StepContext, Member]:
    """The context and member an opener may write with: only ``destinations`` are writable."""
    owned = {(dest.home.id, dest.key) for dest in destinations}

    # Path aliases are not a declaration. A SQLite handle is bound to the member's own key or to a
    # second store its binding declares (a transfer between two databases).
    # Existing file-tree bindings use the relative root as their owning datum.
    def check(view, method, key):
        owner = (view.id, key)
        if method == 'store' and owner != (m.home.id, m.key) and owner not in owned:
            guard.fail(f'Writable store outside member: {key}')
        if owner in owned or (tree and view.id == m.home.id):
            return
        # The stock SQLite opener can move its own damaged family to quarantine.
        if method == 'move' and view.id == m.home.id and key.startswith(m.key + '.'):
            return
        guard.fail(f'Writable path outside member: {key}')

    bound, home = guarded_views(ctx, m.home, check, guard, readonly=False)
    return bound, replace(m, home=home)


@contextmanager
def read_only(ctx: StepContext, message: str, machine: Machine | None = None) -> Iterator[StepContext]:
    """``ctx`` with read-only views; a write fails the pair even when the caller swallows it."""
    guard = Guard(ctx)

    def deny(view, method, key):
        guard.fail(message)

    read, _ = guarded_views(ctx, ctx.home, deny, guard, readonly=True, machine=machine)
    try:
        yield read
    finally:
        guard.close()
        guard.check()


def own_members(ctx: StepContext, members: Iterable[Member]) -> tuple[Member, ...]:
    """The members a read-only callback selected, on the transaction's own views of their homes."""
    views = {h.id: h for h in ctx.homes}
    return tuple(replace(m, home=views[m.home.id]) for m in members)


def _places(out: Member) -> tuple[str | tuple[int, int], ...]:
    """Where a destination is: its resolved path and, when it can be looked up, its identity.

    A look that fails (a loop, a directory without search access) decides nothing here: the opener
    reports or repairs the entry, and the engine refuses a store with a second name it cannot rule out.
    """
    try:
        path = out.home.location(out.key)
    except (OSError, ValueError):
        path = f'{out.home.location()}/{out.key}'
    try:
        info = out.home.info(out.key)
    except (OSError, ValueError):
        return (path,)
    if info is None or info.dev is None or info.ino is None:
        return (path,)
    return path, (info.dev, info.ino)


@dataclass(frozen=True, slots=True)
class _Bound[W, E]:
    name: str
    variant: Variant[W, E]
    pending: _Predicate[W, E]
    run: _Action[W, E]


def _affected(name: str, relationships: Mapping[str, set[str]]) -> frozenset[str]:
    seen = {name}
    pending = [name]
    while pending:
        extra = relationships[pending.pop()] - seen
        seen.update(extra)
        pending.extend(extra)
    return frozenset(seen)


class RollbackGroup(Exception):
    """Abort an atomic group only after a hold raised in that same group."""


@dataclass(frozen=True, slots=True)
class MachineMembers:
    """Member selection that needs the same machine inputs as open_work."""

    select: Callable[[StepContext, Machine], Iterable[Member]]

    def __call__(self, ctx: StepContext, machine: Machine) -> Iterable[Member]:
        return self.select(ctx, machine)


@dataclass(frozen=True, slots=True)
class Binding[W, E]:
    """open_work(ctx, member, write, machine) yields (work, extra); never close engine stores.
    members and writes are read-only. weights takes one pre-write snapshot per eligible member.
    A scoped veto can only be recorded by admit(work, state), using read-only views. The
    entire member list is admitted before any writable open; admit is not replayed on reopen.
    A hold controls scheduling only. An explicit False admission discards the member's
    declared destinations at pass exit; a plain hold leaves already-run work in place.
    """

    open_work: Callable[[StepContext, Member, bool, Machine], AbstractContextManager[tuple[W, E]]]
    members: Callable[[StepContext], Iterable[Member]] | MachineMembers | None = None
    writes: Callable[[StepContext, Member], Iterable[Member]] | None = None
    verify: Callable[[StepContext], None] | None = None
    groups: Mapping[str, tuple[Group, ...]] = field(default_factory=dict)
    weights: Callable[[StepContext, Member], Mapping[str, int]] | None = None
    machine: Machine | None = None
    settings: Mapping[str, Settings] = field(default_factory=dict)
    admit: _Predicate[W, E] | None = None
    progress_key: Callable[[W], object] | None = None
    evidence_key: str | None = None  # replaces the fixed plan datum for level checks
    invocation: Callable[[StepContext, Member, Machine], object] | None = None
    save: Callable[[W, PassState[E], bool], None] | None = None
    result_notice_ids: tuple[str, ...] = ()
    result_notice_integer_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.open_work) or any(
            x is not None and not callable(x)
            for x in (
                self.members, self.writes, self.verify, self.weights, self.progress_key,
                self.admit, self.invocation, self.save,
            )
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
                raise UpgradeError(f"{spec.id}: group override requires connection defaults at {target}")
            result.append((g, actions[start:end]))
            start = end
        if start != len(names):
            raise UpgradeError(f"{spec.id}: uncovered transaction slots at {target}: {names[start:]}")
        return tuple(result)

    def step(
        self, target: str, spec: Pass, actions: tuple[_Bound[W, E], ...], *,
        notice_ids: Mapping[str, tuple[str, str]] = MappingProxyType({}),
        machine: Machine | None = None,
    ) -> Step:
        if self.members is None and spec.datum_kind != "fixed":
            raise UpgradeError(f"{spec.id}: supply members for {spec.datum} at {target}")
        groups = self._partition(target, spec, actions)
        slot_publications = {a.name: a.variant.publishes for a in actions}
        relationships = {a.name: set() for a in actions}
        for action in actions:
            for required in action.variant.requires:
                relationships[required].add(action.name)
        for span, group in groups:
            if span and span.mode == 'atomic':
                group_names = {a.name for a in group}
                for name in group_names:
                    relationships[name].update(group_names)
        closure = {name: _affected(name, relationships) for name in relationships}
        defaults = self.settings.get(target)
        if self.settings and (not isinstance(defaults, Settings) or not defaults.source):
            raise UpgradeError(f"{spec.id}: missing or invalid connection settings at {target}")

        if self.evidence_key is not None and (spec.datum_kind != "fixed" or self.members is not None):
            raise UpgradeError(f"{spec.id}: set evidence_key on each enumerated member")
        fixed_key = self.evidence_key or spec.datum

        def store_held(ctx: StepContext, home: str, *keys: str) -> bool:
            physical = {key.partition('#')[0] for key in keys}
            for finding in ('ambiguous_stamps', 'unrecognised', 'unusable_stamp_structures'):
                held = getattr(ctx.evidence, finding, ())
                if isinstance(held, tuple) and any(
                    h == home and path.partition('#')[0] in physical for h, path in held
                ):
                    return True
            return False

        def blocked(ctx: StepContext, m: Member) -> bool:
            if m.home.id in ctx.held or store_held(ctx, m.home.id, m.key, m.evidence_key or m.key):
                return True
            # Evidence has no path-admissibility method; Detection additionally exposes
            # its preflight findings. Do not equate 'later supported level' with refusal.
            file_key = m.home.id, m.key.partition("#")[0]
            if m.evidence_key is not None and (
                file_key in getattr(ctx.evidence, "below_floor", ())
                or file_key in getattr(ctx.evidence, "too_new", ())
            ):
                return True
            return ctx.evidence.later_than(m.home.id, m.evidence_key or m.key, target)

        def candidates(ctx: StepContext, machine: Machine) -> Iterator[Member]:
            if ctx.home.id in ctx.held or (
                spec.datum_kind == "fixed" and (
                    store_held(ctx, ctx.home.id, spec.datum, fixed_key)
                    or ctx.evidence.later_than(ctx.home.id, fixed_key, target)
                )
            ):
                return
            if self.members is None:
                m = Member(ctx.home, spec.datum, self.evidence_key)
                if not blocked(ctx, m):
                    yield m
                return
            with read_only(ctx, 'Member selection is read-only', machine) as read:
                members = tuple(self.members(read, machine) if isinstance(self.members, MachineMembers)
                                else self.members(read))
            for m in own_members(ctx, members):
                if not blocked(ctx, m):
                    yield m

        def new_invocation(ctx: StepContext, m: Member, machine: Machine) -> object:
            return self.invocation(ctx, m, machine) if self.invocation else None

        def readonly_view(ctx: StepContext, m: Member, guard: Guard):
            def deny(view, method, key):
                guard.fail('Admission and probes are read-only')

            bound, home = guarded_views(ctx, m.home, deny, guard, readonly=True)
            return bound, replace(m, home=home)

        # Members refused in this pair before anything was opened for write. The engine asks ``needed``
        # right before ``apply``: it starts the pair's record and ``apply`` settles from it.
        refused: dict[tuple[str, str], StopBeforeOpen | Refused] = {}

        def note_stop(admitted: PassState, stop: StopBeforeOpen | Refused) -> None:
            admitted.hold(stop.damage_id, stop.message)
            admitted._stop_recorded = True

        def refuse(m: Member, stop: StopBeforeOpen | Refused, admitted: PassState | None) -> tuple[str, ...]:
            refused[m.home.id, m.key] = stop
            if admitted is None:
                return tuple(slot_publications)
            note_stop(admitted, stop)
            return ()

        def probe(
            ctx: StepContext, m: Member, machine: Machine, invocation: object, *,
            admitted: PassState | None = None, admission: bool = False,
        ) -> tuple[str, ...]:
            guard = Guard(ctx)
            read_ctx, read_member = readonly_view(ctx, m, guard)
            yielded = False
            try:
                with self.open_work(read_ctx, read_member, False, machine) as (work, extra):
                    yielded = True
                    guard.check()
                    if isinstance(extra, Refused):
                        if admission and extra.final:
                            return refuse(m, extra, admitted)
                        return tuple(slot_publications)
                    state = PassState(target, read_member.home, m.key, extra, read_ctx, machine,
                                      invocation=invocation)
                    state._slots = slot_publications
                    state._closure = closure
                    state._guard = guard
                    state._preview = admitted is None
                    if admitted is not None:
                        state._blocked = admitted._blocked
                        state._hold_all = admitted.held
                        state._damage = admitted._damage
                    if admission and self.admit:
                        state._admitting = True
                        try:
                            admitted_work = guard.read_store(work) if isinstance(work, Connection) else work
                            eligible = self.admit(cast(W, admitted_work), state)
                        finally:
                            state._admitting = False
                            guard.check()
                        if admitted is not None:
                            admitted._hold_all = state.held
                            admitted._denied = not eligible
                        if not eligible:
                            # Even a debt-free rejection must run the admission sweep on apply,
                            # to discard any already-staged change to the rejected member.
                            return tuple(slot_publications) if admitted is None else ()
                    names = []
                    for action in actions:
                        if not state.blocked(action.name) and action.pending(work, state):
                            names.append(action.name)
                        guard.check()
                    if admitted is None and (state.blocked_slots or state.held or state._damage):
                        # Apply repeats the admission and reports the damage even with nothing to write.
                        return tuple(names or slot_publications)
                    return tuple(names)
            except StopBeforeOpen as stop:
                if yielded:
                    guard.fail('StopBeforeOpen raised after the opener yielded')
                if admission:
                    return refuse(m, stop, admitted)
                if admitted is not None:
                    note_stop(admitted, stop)
                return tuple(slot_publications) if admitted is None else ()
            finally:
                guard.close()
                guard.check()
            raise UpgradeError(f'{spec.id}: read-only opener swallowed an error')

        def host() -> Machine:
            # Read when the pair runs, not when the registry is built: a process fact can change between.
            return self.machine or machine or Machine.current()

        def needed(ctx: StepContext) -> bool:
            refused.clear()
            machine = host()
            for m in candidates(ctx, machine):
                guard = Guard(ctx)
                rctx, rm = readonly_view(ctx, m, guard)
                try:
                    invocation = new_invocation(rctx, rm, machine)
                finally:
                    guard.close()
                    guard.check()
                if probe(ctx, m, machine, invocation, admission=True):
                    return True
            return False

        def token(work: W) -> object:
            if self.progress_key:
                return self.progress_key(work)
            if isinstance(work, Connection):
                return work.total_changes, work.execute("pragma schema_version").fetchone()[0]
            return None

        def on_boundary_error(
            span: Group, group: tuple[_Bound[W, E], ...], state: PassState[E], error: SQLiteError,
        ) -> Never:
            assert span.on_transaction_error is not None
            state._slot = span.first
            previous = state._caught.get(span.first, set()).copy()
            try:
                span.on_transaction_error(state, error)
            finally:
                state._slot = None
                state._guard.check()
            if previous == state._caught.get(span.first, set()):
                raise error
            for action in group:
                state._caught.setdefault(action.name, set()).add(type(error).__name__)
            raise _SuppressedTransaction from error

        def run_groups(work: W, state: PassState[E], weights: Mapping[str, int], bar: _Bar) -> None:
            if defaults:
                defaults.apply(work)
            for span, group in groups:
                atomic = span and span.mode == "atomic"
                boundary = None
                if span is not None and span.on_transaction_error is not None:
                    boundary = partial(on_boundary_error, span, group, state)
                if all(state.blocked(a.name) or (boundary and a.name in state._caught) for a in group):
                    continue
                if atomic and not isinstance(work, Connection):
                    raise UpgradeError("atomic group requires SQLite")
                if span and span.settings:
                    span.settings.apply(work)
                epoch = state._hold_epoch
                try:
                    with sqlitex.transaction(work, on_boundary_error=boundary) if atomic else nullcontext():
                        for a in group:
                            bar.weight = weights.get(a.name, 0)
                            if a.name not in state._caught and not state.blocked(a.name):
                                state._slot = a.name
                                try:
                                    a.run(work, state)
                                finally:
                                    state._slot = None
                                    state._guard.check()
                            if bar.weight:
                                bar.update(state.ctx, 1, 1)
                                bar.offset += bar.weight
                except _SuppressedTransaction:
                    continue
                except RollbackGroup:
                    if not atomic or state._hold_epoch == epoch:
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
            invocation: object,
            admitted: PassState,
            destinations: tuple[Member, ...],
            guard: Guard,
        ) -> None:
            caught: dict[str, set[str]] = {}
            result_notices: dict[str, tuple[str, str, bool]] = {}
            left = settle_rounds(ctx, m, machine, pending, weights, bar, invocation, caught, result_notices,
                                 admitted, destinations, guard)
            for id, (kind, text, after_caught) in result_notices.items():
                if after_caught or not caught:
                    _owe(ctx, kind, text, id)
            if left:
                # An error the release catches is its normal path and is not reported; only the
                # work it then leaves undone is.
                detail = ", ".join(f"{slot} ({'/'.join(sorted(caught[slot]))})" for slot in left)
                ctx.owe("damaged", f"{spec.id}: Left unconverted, as the release leaves it: {detail}")

        def settle_rounds(
            ctx: StepContext,
            m: Member,
            machine: Machine,
            pending: tuple[str, ...],
            weights: Mapping[str, int],
            bar: _Bar,
            invocation: object,
            caught: dict[str, set[str]],
            result_notices: dict[str, tuple[str, str, bool]],
            admitted: PassState,
            destinations: tuple[Member, ...],
            guard: Guard,
        ) -> tuple[str, ...]:
            start = bar.offset
            blocked_slots = admitted._blocked
            damage = admitted._damage
            initial_legacy_hold = admitted.held
            for attempt in range(4):
                bar.offset = start
                state = None
                changed = None
                caught_before = {name: errors.copy() for name, errors in caught.items()}
                bound_ctx, bound_member = writable_views(
                    ctx, m, destinations, guard, tree=spec.datum_kind == 'tree',
                )
                try:
                    with self.open_work(bound_ctx, bound_member, True, machine) as (work, extra):
                        guard.check()
                        if isinstance(extra, Refused):
                            if attempt:
                                # This pair's own work on the member is staged: it is no longer untouched.
                                raise UpgradeError(f'{spec.id}: refused after staging: {extra.message}')
                            note_stop(admitted, extra)
                            result_notices.clear()
                            return ()
                        state = PassState(target, bound_member.home, m.key, extra, bound_ctx, machine,
                                          bar, invocation)
                        state._guard = guard
                        state._caught = caught
                        state._slots = slot_publications
                        state._blocked = blocked_slots
                        state._hold_all = initial_legacy_hold
                        state._damage = damage
                        before = token(work)
                        stopped = False
                        try:
                            run_groups(work, state, weights, bar)
                        except StopMember:
                            stopped = True
                        if self.save:
                            state._notice_ids = notice_ids
                            save_notices: dict[str, tuple[str, str, bool]] = {}
                            state._result_notices = save_notices
                            try:
                                self.save(work, state, stopped)
                            finally:
                                state._result_notices = None
                                guard.check()
                            result_notices.update(save_notices)
                        changed = not stopped and before != token(work)
                except StopBeforeOpen as stop:
                    if state is not None:
                        guard.fail('StopBeforeOpen raised after the opener yielded')
                    note_stop(admitted, stop)
                    result_notices.clear()
                    return ()
                finally:
                    guard.check()
                if state is None:
                    raise UpgradeError(f'{spec.id}: work context suppressed an exception before admission')
                admitted._hold_all = state.held
                if state._stop_recorded or state.held or blocked_slots:
                    result_notices.clear()
                if state._stop_recorded or (changed is not None and (stopped or state.held)):
                    return ()
                if changed is None and caught_before == caught:
                    raise UpgradeError(f'{spec.id}: work context swallowed error without stop or suppression')
                unsettled = probe(ctx, m, machine, invocation, admitted=admitted)
                if admitted._stop_recorded:
                    result_notices.clear()
                    return ()
                remaining = tuple(name for name in unsettled if name not in caught)
                if not remaining:
                    return tuple(name for name in unsettled if name in caught)
                still_pending = tuple(
                    name for name in pending if name not in caught and not state.blocked(name)
                )
                if attempt == 3 or (not changed and remaining == still_pending):
                    state.hold(spec.id, "Unsettled slots: " + ", ".join(remaining))
                    admitted._hold_all = state.held
                    result_notices.clear()
                    return ()
                pending = remaining
            return ()

        def apply(ctx: StepContext) -> None:
            machine = host()
            jobs = []
            denied = []
            owners = {}
            known = dict(refused)
            refused.clear()
            for m in tuple(candidates(ctx, machine)):
                if (stop := known.get((m.home.id, m.key))) is not None:
                    note_stop(PassState(target, m.home, m.key, None, ctx, machine), stop)
                    continue
                guard = Guard(ctx)
                rctx, rm = readonly_view(ctx, m, guard)
                try:
                    invocation = new_invocation(rctx, rm, machine)
                    admitted = PassState(target, m.home, m.key, None, ctx, machine)
                    pending = probe(ctx, m, machine, invocation, admitted=admitted, admission=True)
                    if admitted._stop_recorded and not pending:
                        # The opener can refuse a member whose ancestor cannot be searched.
                        continue
                    outputs = tuple(self.writes(rctx, rm)) if self.writes else ()
                finally:
                    guard.close()
                    guard.check()
                # Resolve declared output views back to their transaction capabilities.
                views = {h.id: h for h in (ctx.home, m.home, *(ctx.homes if outputs else ()))}
                outputs = tuple(replace(out, home=views[out.home.id]) for out in outputs)
                destinations = (m, *outputs)
                # Rows of one store (`state.db#room`) share it; any other shared destination is an overlap.
                store, row, _ = m.key.partition('#')
                owner = (m.home.id, store, bool(row))
                for out in destinations:
                    path, *identity = _places(out)
                    if any(owners.setdefault(place, owner) != owner for place in (path, *identity)):
                        raise UpgradeError(
                            f'{spec.id}: members have overlapping writable destinations: {path}'
                        )
                if admitted._denied:
                    denied.extend(destinations)
                if not pending:
                    continue
                if any(blocked(ctx, out) for out in outputs):
                    ctx.owe(spec.id, f"{spec.id}: dependent data held or newer than {target}")
                    continue
                try:
                    weights = dict(self.weights(rctx, rm)) if self.weights else {}
                finally:
                    guard.close()
                    guard.check()
                if weights.keys() - {a.name for a in actions} or any(v < 0 for v in weights.values()):
                    raise UpgradeError(f"{spec.id}: invalid progress weights")
                jobs.append((m, pending, weights, invocation, admitted, destinations, guard))
            bar = _Bar(sum(sum(job[2].values()) for job in jobs))
            for m, pending, weights, invocation, admitted, destinations, guard in jobs:
                end = bar.offset + sum(weights.values())
                settle(ctx, m, machine, pending, weights, bar, invocation, admitted, destinations, guard)
                bar.offset = end
            written = {(dest.home.id, dest.key) for job in jobs for dest in job[5]}
            for dest in denied:
                if (dest.home.id, dest.key) in written:
                    raise UpgradeError(f'{spec.id}: a declined row shares {dest.key} with a converted one')
                dest.home.discard(dest.key)
            for _, _, _, _, _, _, guard in jobs:
                guard.check()

        return Step(
            spec.id,
            spec.id,
            spec.scope,
            needed,
            apply,
            self.verify,
            fixed_key if spec.datum_kind == "fixed" else None,
        )


type NoticeRow = tuple[str, str, str, str, str, str]  # audit, pass, first, last, kind, text


class SessionId(RowId):
    """A stored ``sessions.id``: the only string a notice may show, and only in ``RowId``'s rendering."""

    __slots__ = ()


# The one notice that shows a stored string (coordinator ruling of 2026-12-22, PASS-BRIEF.md "A NOTICE").
SESSION_ID_NOTICE = "gateway-lane-title"
_SESSION_ID = "{session_id}"


# Original: a name that cannot be rendered costs neither the notice nor the pair that carries it.
def _shown(key: object) -> str:
    with suppress(Exception):
        if isinstance(key, SessionId):
            return str(key)
    return "(its ID could not be shown)"


class NoticeContext(StepContext, Protocol):
    """Read-only notice context with the machine used by its owning step.

    The engine calls notice callbacks after the pair's steps: ``home``, ``root`` and ``homes``
    show what the steps left. ``before()`` is the same context over the views at the start of
    the pair, for evidence a step of the same pair stamps over or removes (PASSES.md section 4).
    It needs the engine's ``HomeView.before``; without it reading a pair-start view raises.
    """

    @property
    def machine(self) -> Machine: ...

    def before(self) -> NoticeContext: ...


def forced_below_floor(ctx: StepContext, key: str) -> bool:
    """Whether this run was admitted by ``--force-older-data`` with ``key`` of this home below the floor.

    Detection lists the datum in ``below_floor`` and can only be ``allowed`` with such a datum when
    the caller forced it; a plan, an unforced caller or evidence without these fields gives False.
    The stored value itself is the predicate's to read; this answers only who admitted the run.
    """
    evidence = ctx.evidence
    listed = getattr(evidence, 'below_floor', ())
    return (
        getattr(evidence, 'allowed', False) is True
        and isinstance(listed, tuple)
        and (ctx.home.id, key) in listed
    )


def _render_notice(guard: Guard, id: str, text: str, values: Mapping[str, int]) -> str:
    try:
        return render_notice(text, values)
    except ValueError as exc:
        guard.fail(f'{id}: {exc}')


def _check_notice_names(id: str, text: str, names: tuple[str, ...]) -> None:
    if len(set(names)) != len(names) or template_names(text) != set(names):
        raise UpgradeError(f'{id}: declared notice integer names do not match the template')


@dataclass(frozen=True, slots=True)
class NoticePredicate:
    """Select a home or enumerate canonical member keys; the catalogue owns the wording.

    With ``names_session`` each entry is a ``SessionId``, shown at the text's one ``{session_id}``. Only
    ``SESSION_ID_NOTICE`` can be bound that way, and an entry of any other type is never shown.
    """

    applies: Callable[[HomeView], bool] | None = None
    entries: Callable[[NoticeContext], Iterable[Hashable]] | None = None
    names_session: bool = False
    integer_names: tuple[str, ...] = ()
    integers: Callable[[NoticeContext], Mapping[str, int] | None] | None = None

    @property
    def template_fields(self) -> tuple[str, ...]:
        """Every field the catalogue text must have: the integers, and the session name when shown."""
        return (*self.integer_names, *(('session_id',) if self.names_session else ()))

    def __post_init__(self) -> None:
        callbacks = tuple(cb for cb in (self.applies, self.entries, self.integers) if cb is not None)
        if len(callbacks) != 1 or not callable(callbacks[0]):
            raise ValueError("notice requires exactly one callable: applies, entries or integers")
        if self.names_session and self.entries is None:
            raise ValueError("notice names entries only")

    def bind(self, id: str, scope: Scope, kind: str, text: str, *, machine: Machine | None = None) -> Notice:
        if self.names_session and id != SESSION_ID_NOTICE:
            raise ValueError(f"notice {id}: only {SESSION_ID_NOTICE} names a session")
        if text.count(_SESSION_ID) != self.names_session:
            raise ValueError(f"notice {id}: {_SESSION_ID} belongs once in a text that names a session")
        _check_notice_names(id, text, self.template_fields)
        if bool(self.integer_names) != (self.integers is not None):
            raise UpgradeError(f'{id}: integer names require an integer predicate')
        select = self.entries
        supply = self.integers
        if select is None and supply is None:
            return Notice(id, scope, kind, text, applies=self.applies)

        def entries(ctx: StepContext) -> Iterator[tuple[str, str]]:
            bound_machine = machine or Machine.current()
            guard = Guard(ctx)

            def refuse(*_):
                guard.fail('Notice predicates are read-only')

            view, _ = guarded_views(ctx, ctx.home, refuse, guard, readonly=True, machine=bound_machine)
            read = cast(NoticeContext, view)
            try:
                if supply is not None:
                    values = supply(read)
                    if values is not None:
                        yield kind, _render_notice(guard, id, text, values)
                elif select is not None:
                    for key in dict.fromkeys(select(read)):
                        yield kind, text.replace(_SESSION_ID, _shown(key)) if self.names_session else text
            finally:
                guard.close()
                guard.check()

        return Notice(id, scope, kind, text, entries=entries)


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
        *,
        notice_rows: Mapping[str, NoticeRow] | None = None,
        notice_predicates: Mapping[str, NoticePredicate] | None = None,
        notice_triggers: Mapping[str, str] | None = None,
        machine: Machine | None = None,
    ) -> None:
        if any(not isinstance(b, Binding) or n not in passes for n, b in bindings.items()):
            raise UpgradeError("invalid binding")
        self.plans = MappingProxyType(
            {t: MappingProxyType({n: tuple(seq) for n, seq in plan.items()}) for t, plan in plans.items()}
        )
        self.passes = MappingProxyType(dict(passes))
        self.bindings = MappingProxyType(dict(bindings))
        self._notice_rows = dict(notice_rows or {})
        self._notice_predicates = dict(notice_predicates or {})
        self._machine = machine
        self._result_notice_owners = self._validate_notice_triggers(notice_triggers or {})
        self._holds = {}
        for name, guards in (holds or {}).items():
            # A tuple holds at every target; a mapping gives each target's holds.
            by_target = isinstance(guards, Mapping)
            buckets = tuple(guards.values()) if by_target else (guards,)
            if (
                name not in bindings
                or (by_target and not set(guards) <= set(self.plans))
                or not all(
                    isinstance(hs, tuple) and all(isinstance(h, Hold) and callable(h.applies) for h in hs)
                    for hs in buckets
                )
            ):
                raise UpgradeError(f"{name}: invalid holds")
            self._holds[name] = dict(guards) if by_target else guards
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
        self._steps = {
            target: {
                name: self._step(target, name)
                for name, slots in plan.items()
                if name in self.bindings and all(self._lookup(slot) is not None for slot in slots)
            }
            for target, plan in self.plans.items()
        }

    def _validate_notice_triggers(self, triggers: Mapping[str, str]) -> dict[str, str]:
        results = {}
        for id, mode in triggers.items():
            if id not in self._notice_rows or mode not in {'predicate', 'save-result'}:
                raise UpgradeError(f'invalid notice trigger: {id}')
            if mode == 'save-result' and id in self._notice_predicates:
                raise UpgradeError(f'{id}: save-result notice cannot have a predicate')
        for name, binding in self.bindings.items():
            if not set(binding.result_notice_integer_names) <= set(binding.result_notice_ids):
                raise UpgradeError(f'{name}: integer names declared for unknown result notice')
            for id in binding.result_notice_ids:
                row = self._notice_rows.get(id)
                if row is None:
                    raise UpgradeError(f'{name}: unknown result notice {id}')
                if row[1] != name:
                    raise UpgradeError(f'{name}: notice {id} belongs to {row[1]}')
                if triggers.get(id, 'predicate') != 'save-result':
                    raise UpgradeError(f'{name}: notice {id} not declared save-result')
                if binding.save is None:
                    raise UpgradeError(f'{name}: result notice {id} requires save')
                _check_notice_names(id, row[-1], binding.result_notice_integer_names.get(id, ()))
                results[id] = name
        for id, predicate in self._notice_predicates.items():
            _check_notice_names(id, self._notice_rows[id][-1], predicate.template_fields)
            if bool(predicate.integer_names) != (predicate.integers is not None):
                raise UpgradeError(f'{id}: integer names require an integer predicate')
        for id, mode in triggers.items():
            owner = self._notice_rows[id][1]
            if mode == 'save-result' and owner in self.bindings and id not in results:
                raise UpgradeError(f'{owner}: missing binding result notice {id}')
        return results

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
            target, self.passes[name], tuple(self.resolve(target, s) for s in self.plans[target][name]),
            machine=self._machine_for(name),
            notice_ids={
                id: (kind, text) for id, (_, _, _, _, kind, text) in self._notices_at(target)
                if self._result_notice_owners.get(id) == name
            },
        )

    def _machine_for(self, name: str) -> Machine | None:
        """The injected machine; ``None`` reads the current one at each evaluation."""
        return self.bindings[name].machine or self._machine

    def steps(self, target: str) -> tuple[Step, ...]:
        """Strict: fail eagerly on incomplete bound passes (useful for isolated tests)."""
        for name, slots in self.plans[target].items():
            if name in self.bindings and name not in self._steps[target]:
                for slot in slots:
                    self.resolve(target, slot)
        return self.complete_steps(target)

    def complete_steps(self, target: str) -> tuple[Step, ...]:
        return tuple(self._steps[target].values())

    def holds(self, target: str) -> tuple[Hold, ...]:
        found: list[Hold] = []
        for name in self._steps[target]:
            declared = self._holds.get(name, ())
            found.extend(declared.get(target, ()) if isinstance(declared, dict) else declared)
        return tuple(found)

    def _notices_at(self, target: str) -> Iterator[tuple[str, NoticeRow]]:
        if not self._notice_rows:
            return
        position = index_of(target)
        for id, row in self._notice_rows.items():
            _, _, first, last, _, _ = row
            if index_of(first) <= position <= index_of(last):
                yield id, row

    def notices(self, target: str) -> tuple[Notice, ...]:
        found = []
        ready = self._steps[target]
        for id, (_, name, _, _, kind, text) in self._notices_at(target):
            predicate = self._notice_predicates.get(id)
            if predicate is None:
                continue
            # A notice can outlive its sequence (PASSES.md §4).
            if name in ready or (name not in self.plans[target] and any(
                name in steps for steps in self._steps.values()
            )):
                found.append(predicate.bind(
                    id, self.passes[name].scope, kind, text, machine=self._machine_for(name),
                ))
        return tuple(found)

    def notice_coverage(self, target: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        present, missing = [], []
        for id, _ in self._notices_at(target):
            implemented = (
                id in self._notice_predicates or self._result_notice_owners.get(id) in self._steps[target]
            )
            (present if implemented else missing).append(id)
        return tuple(present), tuple(missing)

    def _coverage(self, target: str) -> Coverage:
        ready, absent, found, missing = [], [], [], []
        for name, slots in self.plans[target].items():
            for slot in slots:
                if self._lookup(slot) is None:
                    missing.append(slot)
                else:
                    found.append(slot)
            (ready if name in self._steps[target] else absent).append(name)
        return Coverage(tuple(ready), tuple(absent), tuple(found), tuple(missing))

    def coverage(self) -> dict[str, Coverage]:
        return {target: self._coverage(target) for target in self.plans}
