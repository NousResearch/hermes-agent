from dataclasses import replace

from hermes_upgrade.passes.pool_open_memory import State, Work

from . import since_0_20_0 as common


# Original: test post-heal owner rows; the binding does not load borrowed rows for pruning.
def pending(work: Work, state: State) -> bool:
    probe = replace(state, extra=replace(state.extra, custom_candidates=True))
    return common.pending(work, probe)


# Original: use the tagged active sources from the post-heal source view.
def run(work: Work, state: State) -> None:
    common.run(work, state)


ROUTINE = "pool-prune-borrowed-grants"
SINCE = "0.21.1"
