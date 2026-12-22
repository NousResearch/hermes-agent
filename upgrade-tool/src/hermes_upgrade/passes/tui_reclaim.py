"""Leave subscription reclaim to the actual live session's poll."""

from contextlib import nullcontext

from hermes_upgrade import RELEASES, git_tag
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.tui_reclaim_memory import narrowing_entries
from hermes_upgrade.routines.kanban_tui_subscription_reclaim import VARIANTS as RECLAIM

VARIANTS = RECLAIM


# The poll requires a live session; no offline board is a candidate.
def _members(ctx: StepContext) -> tuple[Member, ...]:
    return ()


def _open(ctx: StepContext, member: Member, write: bool, machine: Machine):
    return nullcontext((None, None))


_SLOT = "kanban-tui-subscription-reclaim"
BINDING = Binding(
    _open,
    members=_members,
    groups={
        target: (
            Group(
                _SLOT,
                _SLOT,
                "autocommit",
                f"{git_tag(target)}:tui_gateway/session_notifications.py:"
                + {"0.23.1": "542-551", "0.23.2": "565-574"}.get(target, "566-575"),
            ),
        )
        for target in RELEASES[RELEASES.index("0.23.1") :]
    },
)

NARROWING = NoticePredicate(entries=narrowing_entries)
NOTICES = {"kanban-tui-reclaim-narrowed": NARROWING}
