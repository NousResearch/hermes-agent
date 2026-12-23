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
from hermes_upgrade.passes.api import Binding, Group, Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.metrics_open_memory import OUTBOX, ROOT, Memory, Open, observed, reached_boot
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.routines.metrics_counter_resource_key import VARIANTS as COUNTER_VARIANTS
from hermes_upgrade.routines.metrics_schema import ROUTINE as SCHEMA
from hermes_upgrade.routines.metrics_schema import VARIANTS as SCHEMA_VARIANTS

__all__ = ["BINDING", "VARIANTS"]
VARIANTS = (*SCHEMA_VARIANTS, *COUNTER_VARIANTS)


def _repair(home: HomeView, store: str) -> None:
    # Before the opener writes, as _ensure_private does; the engine judges the store's access by it.
    for key, mode in ((ROOT, 0o700), (OUTBOX, 0o700), (store, 0o600)):
        info = home.info(key)
        if info is not None and info.mode is not None and info.mode != mode:
            home.chmod(key, mode)


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    existing = home.store_exists(key)
    boot = reached_boot(ctx, home, machine)
    needs_modes = boot and any(
        (info := home.info(p)) is None or (info.mode is not None and info.mode != mode)
        for p, mode in ((ROOT, 0o700), (OUTBOX, 0o700), (key, 0o600))
    )
    mem = Memory(existing or boot, boot, needs_modes)
    if write and boot:
        _repair(home, key)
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
    for suffix in ("-wal", "-shm", "-journal"):
        key = member.key + suffix
        if member.home.info(key, follow_symlinks=False):
            yield Member(member.home, key)


def save(db: sqlite3.Connection, state: PassState[Memory], stopped: bool) -> None:
    if stopped:
        state.home.discard(state.key)
        return
    if not state.extra.boot:
        return
    for key in (ROOT, OUTBOX):
        if state.home.info(key) is None:
            state.home.mkdir(key, mode=0o700, exist_ok=True)
    _repair(state.home, state.key)


_END = SCHEMA + "/finish"
_START = SCHEMA + "/bootstrap"


def invocation(ctx: StepContext, member: Member, machine: Machine) -> Open:
    return Open()


BINDING = Binding(open_work, invocation=invocation, writes=writes, save=save, groups={
    target: (Group(_START, _END, "atomic", "v1.0.2:hermes_cli/observability/shared_metrics.py:547-582"),)
    for target in RELEASES[1:]
})


def repairs(ctx: StepContext, member: Member, machine: Machine) -> dict[str, int]:
    # The reached constructor chmods directory, outbox and main before _ensure_schema opens the
    # file (v1.0.2:hermes_cli/observability/shared_metrics.py:195-218); declarations alone do not.
    if not reached_boot(ctx, member.home, machine):
        return {}
    return {ROOT: 0o700, OUTBOX: 0o700, member.key: 0o600}


BINDING, VARIANTS = protect(BINDING, VARIANTS, repairs=repairs)
