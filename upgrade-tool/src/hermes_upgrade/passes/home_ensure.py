"""Ensure the home skeleton (FRESH.md section 3; home-layout.md home-create-skeleton).

Trigger (a): every surface's config load runs `ensure_hermes_home` for the home it serves
(v2026.8.3 hermes_cli/config.py:867; v1.0.2 hermes_cli/config.py:553). Each admitted home.
Writes only directories, their modes and (elevated Windows, from 0.22.3) their ACL grants;
SOUL.md belongs to stock-persona.

HOLDS (owner ruling D7): where the release's walk raises (a non-directory or a dangling link at a
skeleton path, an unavailable directory link, a managed home missing a provisioned directory, an
invalid HERMES_HOME_MODE), every start of that home fails at the same point, so nothing of the
release's start happens there: the whole home is held, reported once, byte-identical. A tombstoned
profile is held as well when its walk would fail (the hold sees only the home); the release does
not initialize it, so holding it withholds nothing the release would do.

NOTICES (owner ruling D1): `home-layout-owner-ids` whenever the walk would chown a directory to
HERMES_UID/HERMES_GID, also when nothing else is pending.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

from hermes_upgrade.engine.api import Hold, HomeView, StepContext
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.home_ensure_memory import Memory, live, walk
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.home_create_skeleton import VARIANTS

__all__ = ["BINDING", "HOLDS", "NOTICES", "VARIANTS", "holds", "notices"]

PASS = "home-ensure"
HOLD_ID = "home-ensure"
OWNER_NOTICE = "home-layout-owner-ids"


# Original: the walk reads the overlay through the member's view; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


# Original: the datum is the home tree itself.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.home, ".")


def _held(target: str, machine: Machine | None, home: HomeView) -> str | None:
    w = walk(None, home, target, machine or Machine.current())
    if w.failure is None:
        return None
    return f"Home initialization fails here at every start of {target}: {w.failure}."


def holds(machine: Machine | None = None) -> dict[str, tuple[Hold, ...]]:
    """The per-target holds; ``machine`` None observes the host when the hold is evaluated."""
    return {t: (Hold(HOLD_ID, partial(_held, t, machine)),) for t, p in plan.PLANS.items() if PASS in p}


def _owner_ids(machine: Machine | None, ctx: StepContext) -> Iterator[str]:
    home = ctx.home
    if not live(ctx.root, home, ctx.target):
        return
    if walk(ctx.root, home, ctx.target, machine or Machine.current()).owner_ids:
        yield home.id


def notices(machine: Machine | None = None) -> dict[str, NoticePredicate]:
    return {OWNER_NOTICE: NoticePredicate(entries=partial(_owner_ids, machine))}


BINDING = Binding(open_work, members=_members)
HOLDS = holds()
NOTICES = notices()
