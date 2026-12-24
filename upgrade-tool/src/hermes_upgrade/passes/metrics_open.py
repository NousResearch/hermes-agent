"""Shared metrics declarations, not collection, reporting, or export.

(c) For an existing store the transactional v1 carry and additive DDL depend
only on stored shape and fixed SQL. Package readers always go through the
constructor: v2026.8.13:hermes_cli/observability/shared_metrics.py:50-62,300-407,
489-525; v0.22.2 same file:189-200,503-535; v1.0.2:209-220,547-582,622-654.
The resource literals preserve each old counter and the DDL introduces no
consent, sending, or package eligibility by itself. If a custom trigger, view,
or FK can observe carry/stamping, defer: all tags retain the v1 carry, including
v1.0.2:547-582. A proved opener still writes its stamp once and fires triggers.

(a) From v0.21.6, CLI/gateway start can open via the install consent probe:
main.py:1814,2744 or gateway.py:4631 -> shared_metrics_process.py:88-125,218-220
-> shared_metrics_install_run.py:106-130,153-169. v0.22.2 uses the same path;
v1.0.2 main.py:1547,2404 / gateway.py:4424 -> process:135-171,265-267 ->
install_run:105-131,156-175. A proved root gateway launch, pending directory,
raw collection and send consent reach the constructor before
reading any receipt. The idle worker has no inherited Relay turn. Receipt and
process-marker emission, CLI-only launch selection and update-tail emission
are not inferred from directory presence. Process-marker recovery, parked
update and abandoned setup (v1.0.2 shared_metrics_process.py:188-211,239-267)
need actual claim outcomes; ready-gateway and first-prompt claims
(shared_metrics_startup.py:99-128, gateway/run_startup.py:1744-1755) need
readiness/first-render and timing, not just launch intent. Not modeled.

(b) The first target's runtime constructs on a qualifying session/hook, not
on idle gateway start (v2026.8.13:hermes_cli/observability/relay_shared_metrics.py:
1067-1122,1161-1175,1254-1280). Task/desktop/setup events, selected counter
values, and successful live report saves are not synthesized offline.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.admission import pair_token
from hermes_upgrade.passes.api import Binding, Group, Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.metrics_open_memory import OUTBOX, ROOT, Memory, Open, observed, reached_boot
from hermes_upgrade.passes.other_store_boundary import protect, repair, repairable
from hermes_upgrade.routines.metrics_counter_resource_key import VARIANTS as COUNTER_VARIANTS
from hermes_upgrade.routines.metrics_schema import ROUTINE as SCHEMA
from hermes_upgrade.routines.metrics_schema import VARIANTS as SCHEMA_VARIANTS

__all__ = ["BINDING", "VARIANTS"]
VARIANTS = (*SCHEMA_VARIANTS, *COUNTER_VARIANTS)


def _modes(store: str) -> dict[str, int]:
    return {ROOT: 0o700, OUTBOX: 0o700, store: 0o600}


def _owed_mode(home: HomeView, path: str, mode: int) -> bool:
    try:
        return home.info(path) is None or repairable(home, path, mode)
    except (OSError, ValueError):
        return False  # the boundary reports an entry the constructor cannot use


_answer: tuple[object, dict[str, bool]] | None = None


def _reached(ctx: StepContext, home: HomeView, machine: Machine) -> bool:
    """``reached_boot``, asked once per pair and home.

    The boundary takes the constructor's directory steps by this answer and ``open_work`` writes the
    store by it: a look that fails in between must not leave one without the other.
    """
    global _answer
    pair = pair_token(ctx)
    if _answer is None or _answer[0] is not pair:
        _answer = pair, {}
    if home.id not in _answer[1]:
        _answer[1][home.id] = reached_boot(ctx, home, machine)
    return _answer[1][home.id]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    existing = home.store_exists(key)
    boot = _reached(ctx, home, machine)
    needs_modes = boot and any(_owed_mode(home, p, mode) for p, mode in _modes(key).items())
    mem = Memory(existing or boot, boot, needs_modes)
    if existing:
        if not boot:
            try:
                if observed(home.store_reader(key)):
                    with closing(sqlite3.connect(":memory:")) as scratch:
                        yield scratch, Memory(False, False, False)
                    return
            except sqlite3.Error:
                pass  # the declaration probe owns invalid stored shapes
        yield home.store(key) if write else home.store_reader(key), mem
    elif write and boot:
        yield home.store(key), mem
    else:
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, mem


def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    # The directories a reached constructor creates or makes private.
    yield Member(member.home, ROOT)
    yield Member(member.home, OUTBOX)


def save(db: sqlite3.Connection, state: PassState[Memory], stopped: bool) -> None:
    if stopped:
        state.home.discard(state.key)
        if state.extra.boot:
            # The tag's chmod precedes the schema transaction that failed.
            repair(state.home, state.key, _modes(state.key)[state.key])
        return
    if not state.extra.boot:
        return
    # The boundary took the directory steps before the open; the open can have created the main.
    repair(state.home, state.key, _modes(state.key)[state.key])


_END = SCHEMA + "/finish"
_START = SCHEMA + "/bootstrap"


def invocation(ctx: StepContext, member: Member, machine: Machine) -> Open:
    return Open()


_BINDING = Binding(open_work, invocation=invocation, writes=writes, save=save, groups={
    target: (Group(_START, _END, "atomic", "v1.0.2:hermes_cli/observability/shared_metrics.py:547-582"),)
    for target in RELEASES[1:]
})


def repairs(ctx: StepContext, member: Member, machine: Machine) -> dict[str, int]:
    # The reached constructor chmods directory, outbox and main before _ensure_schema opens the
    # file (v1.0.2:hermes_cli/observability/shared_metrics.py:195-218); declarations alone do not.
    if not _reached(ctx, member.home, machine):
        return {}
    return _modes(member.key)


_PROTECTED = protect(_BINDING, VARIANTS, repairs=repairs, directories=(ROOT, OUTBOX))
BINDING = _PROTECTED[0]
VARIANTS = _PROTECTED[1]
