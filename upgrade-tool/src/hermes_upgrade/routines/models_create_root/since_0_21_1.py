"""The start's ``models_dir().mkdir(parents=True, exist_ok=True)``: never a creation offline.

Span 0.21.1..1.0.2. An unforced start reaches the mkdir only after ``staged_models()`` found a servable
GGUF IN that directory (v2026.9.7:hermes_cli/local_runtime/bootstrap.py:79-81,188,234;
v0.21.6 same file :136-138,419,455; v1.0.2 same file :137-139,427,463), so the directory
already exists there. A forced start (``force=True``) is a request from the Local Models pane or the
``hermes`` CLI, not a start of the data (PASS-BRIEF (b)). Where adoption needs the directory it makes
it itself (models-adopt-profile-ggufs).
"""

from hermes_upgrade.passes.model_files_memory import State, Work

ROUTINE = "models-create-root"
SINCE = "0.21.1"


# Original: the mkdir is reached only when the directory holds a staged model (see docstring).
def pending(work: Work, state: State) -> bool:
    return False


# Original: nothing to create offline (see docstring).
def run(work: Work, state: State) -> None:
    return None
