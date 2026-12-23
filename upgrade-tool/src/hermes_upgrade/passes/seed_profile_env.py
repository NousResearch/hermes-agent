"""Seed missing named-profile `.env` files as the update tail's sweep does.

Catalogue: credentials.md dotenv-seed-profile.

Trigger (a): the update tail of every target calls `backfill_profile_envs(quiet=True)`
(v2026.8.13 hermes_cli/profiles.py:1269 via update_cmd; v1.0.2 hermes_cli/profiles.py:1489 via
update_cmd_maint.py:1096). Root scope; the members are the profiles' `.env` files. It runs before
config-migration and dotenv-start, so a copy takes the root bytes before the root's own sanitizers.

Owner ruling F5=B (2026-12-16): the target's own sweep is always used; the competing-eras contest
that raised notice A01 (credentials-profile-settings) is dropped, so this pass exports no notice.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.seed_profile_env_memory import (
    PATH,
    Memory,
    pending_names,
    profile_view,
)
from hermes_upgrade.routines.dotenv_seed_profile import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# Original: files are read and staged through the views; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


# Original: one member for the sweep, keyed by the roster directory it walks.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.root, "profiles")


# Original: every profile `.env` the sweep will create is an additional output. Eligibility and
# contest do not depend on the platform; POSIX only selects how the compared images are spelled.
def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for name in pending_names(ctx, ctx.target, POSIX):
        if (view := profile_view(ctx, name)) is not None:
            yield Member(view, PATH)


BINDING = Binding(open_work, members=_members, writes=_writes)
