"""Local runtime start (root scope): model root, then (0.21.6+) adoption of profile GGUFs.

See ``model_files_memory`` for the trigger, the gate and what is left to Hermes.
"""

from hermes_upgrade.passes.api import Binding
from hermes_upgrade.passes.model_files_memory import invocation, members, open_work, writes
from hermes_upgrade.routines.models_adopt_profile_ggufs import VARIANTS as ADOPT
from hermes_upgrade.routines.models_create_root import VARIANTS as ROOT

__all__ = ["BINDING", "VARIANTS"]

VARIANTS = ROOT + ADOPT
BINDING = Binding(open_work, members=members, writes=writes, invocation=invocation)
