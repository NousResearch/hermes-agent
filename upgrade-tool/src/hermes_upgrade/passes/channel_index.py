"""Leave channel_directory.json to the next gateway start's discovery.

``build_channel_directory(adapters)`` receives the adapters that connected in this gateway process
and asks each for its live channel list (``list_channels``, Discord guilds, Slack Web API), adds
session-derived targets only for platforms connected in this process, overlays the aliases and
then writes ``{"updated_at": now, "platforms": ...}`` unconditionally:
v2026.8.3:gateway/channel_directory.py:142-213 (called after the connect loop,
v2026.8.13:gateway/run.py:12159-12166); v1.0.2:gateway/channel_directory.py:132-175, called from
``_start_post_connect_services`` (v1.0.2:gateway/run_startup.py:1520-1546) and the reconnect
watcher (gateway/run_adapters.py:966-967). Which adapters connect, and what a platform's API lists,
are network outcomes at run time, not stored data (PASS-BRIEF class (c) exclusion "a network peer
or a connected adapter"; gateway.md, gateway-create-directory: "Unavailable remote lists are
unknown, not empty"). The golden driver used an inert fixture adapter (DRIVER.md:5), which is not
an input the tool has. So nothing is written offline.

Long jump (DESIGN.md rule 6): ``build_channel_directory`` exists at every target from 0.20.0
through 1.0.2 and never reads the previous file for its result: every start rebuilds the whole
directory from discovery and replaces it (v1.0.2:gateway/channel_directory.py:160-175). No stored
shape can be stranded; the first gateway start after the upgrade produces the target's file.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.channel_index_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.gateway_create_directory import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[None, Memory]]:
    # Discovery over the connected adapters precedes any read or write of the directory.
    yield None, Memory()


BINDING = Binding(open_work)
