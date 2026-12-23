"""setup-adopt-named-profile at 0.21.5 (the only target): see setup_adopt_memory."""

from hermes_upgrade.passes.setup_adopt_memory import PATH, Adoption, State, decide

ROUTINE = "setup-adopt-named-profile"
SINCE = "0.21.5"


# Original: needed when the Desktop start's ensure would record the role, or owes a creation.
def pending(work: None, state: State) -> bool:
    if isinstance(state.invocation, Adoption) and state.invocation.published:
        return False
    d = decide(state.ctx, state.target, state.machine)
    return d.image is not None or d.owed is not None


# Changes: a creation the release would make stops the member and is reported instead.
# Copied from hermes-agent v2026.9.24 hermes_cli/setup_profile.py:62-67; changes: staged write
def run(work: None, state: State) -> None:
    d = decide(state.ctx, state.target, state.machine)
    if d.owed is not None:
        state.stop("setup-adopt", f"{d.owed}.")
    if d.image is None or d.view is None:
        return
    try:
        staged = d.view.writable(PATH) if d.view.exists(PATH) else d.view.create(PATH)
    except OSError:
        state.stop("H14", "Cannot stage profile.yaml with its rollback image; setup role unpublishable.")
    staged.write_bytes(d.image.data)
    if d.image.mode is not None:
        d.view.chmod(PATH, d.image.mode)
    if isinstance(state.invocation, Adoption):
        state.invocation.published = True
