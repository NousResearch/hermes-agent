"""(b) Provider initialization for a live agent opens this store, not an idle
gateway/dashboard or updater (v2026.8.13 and v2026.8.31 plugins/memory/
holographic/__init__.py:156-172; v0.21.6:139-146). Config selects the path,
not whether a live agent actually opened it. (c) Existing-store declarations
use only fixed DDL; retrieval opens through _init_db first, and NULL vectors
are excluded by the tagged reader (v0.21.6 store.py:126-134,253). No vector
generation. From 0.21.7 the bundled opener is gone; 1.0.2 only names the
external provider. The catalogue cannot prove that provider's reader.
"""

from contextlib import contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate
from hermes_upgrade.passes.holographic_open_memory import Memory, members, shards
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.routines.holographic_schema import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    yield (member.home.store(member.key) if write else member.home.store_reader(member.key)), Memory()


_GROUP = Group(ROUTINE, ROUTINE, "autocommit", "v0.21.6:plugins/memory/holographic/store.py:126-134")
_BINDING = Binding(open_work, members=members, groups=dict.fromkeys(
    RELEASES[1:RELEASES.index("0.21.7")], (_GROUP,),
))
NOTICES = {"other-stores-holographic-shards": NoticePredicate(entries=shards)}
_PROTECTED = protect(_BINDING, VARIANTS)
BINDING = _PROTECTED[0]
VARIANTS = _PROTECTED[1]
