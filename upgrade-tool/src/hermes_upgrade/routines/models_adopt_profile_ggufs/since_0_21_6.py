"""Move GGUFs from each identified named profile's ``models/`` (and ``assets/``) into the root's.

Span 0.21.6..1.0.2 (v0.21.6:hermes_cli/local_runtime/bootstrap.py:92-133; identical body through
v1.0.2:hermes_cli/local_runtime/bootstrap.py:93-133 except a return annotation at 0.21.7).
"""

from hermes_upgrade.passes.model_files_memory import State, Work, has_work, perform

ROUTINE = "models-adopt-profile-ggufs"
SINCE = "0.21.6"


# Original: probe of the tagged adoption under the enabled gate (model_files_memory.adopt).
def pending(work: Work, state: State) -> bool:
    return has_work(work, state, fold=state.machine.family == "win32")


# Copied from hermes-agent v0.21.6 hermes_cli/local_runtime/bootstrap.py:92-133; changes: adopt.
def run(work: Work, state: State) -> None:
    perform(work, state, fold=state.machine.family == "win32")
