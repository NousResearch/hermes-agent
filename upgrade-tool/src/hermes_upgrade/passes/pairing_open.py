"""Merge split pairing directories where a represented gateway start constructs the PairingStore.

``PairingStore()`` (and ``PairingStore(profile=<name>)`` for every profile a multiplexing gateway
serves) creates the resolved active directory and merges the alternate layout into it:
v2026.8.3:gateway/pairing.py:340-376,421-447, constructed by the gateway runner
(v2026.8.13:gateway/run.py:6667,14120-14126; v1.0.2:gateway/run_runtime_init.py:226,
gateway/run_adapters.py:1115-1127). PASS-BRIEF class (a): the pass runs only for a home that
``launch.gateway_launch_home`` places under a represented gateway start (gateway.md launch
premise); unknown or no start writes nothing. CLI and dashboard constructions are live requests.

The merge depends on stored pairing files alone. Readers of the merged active files at the
target and at 1.0.2: ``PairingStore._load_json`` / ``is_approved`` / ``list_approved``
(v1.0.2:gateway/pairing.py:289-313,405-445). Nothing is removed from the alternate directory.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes import launch
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.pairing_open_memory import (
    Memory,
    State,
    construct,
    json_children,
    legacy_has_content,
    report,
)
from hermes_upgrade.routines.pairing_merge_directories import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


def _active(home: HomeView) -> str:
    return "pairing" if legacy_has_content(home, "pairing") else "platforms/pairing"


def members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.home, _active(ctx.home))


def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    # Every active file a merge can replace; an alternate file is read only. The binding has no
    # Machine here, so this takes the case-insensitive candidate set, a superset of both platform
    # rules of construct(); an alternate the release cannot list (or a link loop) yields nothing.
    home = member.home
    if member.key == "platforms/pairing":
        yield Member(home, "platforms")  # created with it
    for alternate in ("pairing", "platforms/pairing"):
        try:
            if alternate == member.key or home.info(alternate) is None or not home.is_dir(alternate):
                continue
        except ValueError:  # a loop: Path.exists() is False
            continue
        for name in json_children(home, alternate, fold_case=True) or ():
            yield Member(home, f"{member.key}/{name}")


def served(ctx: StepContext, member: Member, machine: Machine) -> bool:
    """The invocation value: a represented gateway start constructs this home's PairingStore."""
    try:
        owner = launch.gateway_launch_home(member.home, ctx.target, homes=ctx.homes, machine=machine)
    except ValueError:  # the resolver needs the complete installation
        return False
    return owner is not None


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[HomeView, Memory]]:
    # Path.glob folds case where the platform's paths do (Windows), whatever the filesystem.
    yield member.home, Memory(machine.platform, machine.created_mode(0o777), machine.family == "win32")


def admit(home: HomeView, state: State) -> bool:
    if state.invocation is True:
        bom = RELEASES.index(state.target) >= RELEASES.index("0.21.6")  # the variants' reader boundary
        report(state, construct(home, state.target, state.extra, bom=bom))
    return True


BINDING = Binding(open_work, members=members, writes=writes, invocation=served, admit=admit)
