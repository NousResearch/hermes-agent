"""Report a determinate coupled claim; never publish the auth half without H12.

Only 0.22.0 and 0.22.2 reach the local check. A contest is not a known claim:
credentials-welcome-owner alone reports it. See welcome_guest_memory for the trigger.
"""

from hermes_upgrade.passes.welcome_guest_memory import AUTH, State, outcome

ROUTINE = "nous-grandfather-welcome-guest"
SINCE = "0.22.0"


# Original: a report settles this invocation, not the next independent upgrade.
def pending(work: None, state: State) -> bool:
    if state.key != AUTH or state.invocation.reported:
        return False
    o = outcome(state.ctx, state.target, state.machine)
    return o.stamp is not None or o.undetermined is not None


# Ruling A withholds the claim and marker together instead of saving either.
# Copied from hermes-agent v0.22.0 hermes_cli/welcome_trial.py:132-152; changes: report only.
def run(work: None, state: State) -> None:
    if state.key != AUTH or state.invocation.reported:
        return
    o = outcome(state.ctx, state.target, state.machine)
    if o.undetermined is not None:
        state.stop("H13", f"welcome-trial grandfathering not decided: {o.undetermined}.")
    if o.stamp is not None:
        state.ctx.owe(
            "external",
            "H12: Guest trial status was left unchanged because its machine record is outside the "
            "installation. On its next local Desktop start, Hermes 0.22.0 or 0.22.2 will check "
            "eligibility again. Releases from 0.22.5 no longer perform this check.",
        )
        state.invocation.reported = True
