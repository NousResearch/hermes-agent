"""skill-sync: carry a legacy `skills/.sync_manifest` to `skills/.sync_state` (0.20.1..0.21.5).

Classification and readers: routines/skills_import_sync_state/since_0_20_0.py.
Outputs: `skills/.sync_state` (created) and removal of `skills/.sync_manifest`; nothing else.
Notice `home-layout-cloud-skills` (H07) is deliberately non-firing (LEFT-TO-HERMES-TRIAGE.md:1253:
'no ... universal pending marker for H07 or O16. The predicates are deliberately non-firing absent
explicit proof'; PASSES.md:1295 'H07 and O16 require affirmative pending evidence'). The tagged pull
adopts opt-ins from the REMOTE plane manifest (v2026.8.3 tools/skills_sync_client.py:1542-1577,
v2026.9.24 :195-207, :426-446) and records nothing locally until it succeeds, so no stored file is
such evidence.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.skill_sync_memory import LEGACY, Memory
from hermes_upgrade.routines import skills_import_sync_state

VARIANTS = skills_import_sync_state.VARIANTS


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[HomeView, Memory]]:
    yield member.home, Memory()


def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    yield Member(member.home, LEGACY)


BINDING = Binding(open_work, writes=writes)


# Original: no local datum records an outstanding remote choice (module docstring).
def _no_affirmative_pending_evidence(home: HomeView) -> bool:
    return False


NOTICES = {"home-layout-cloud-skills": NoticePredicate(applies=_no_affirmative_pending_evidence)}
