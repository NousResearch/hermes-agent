"""Contract: a reused compaction summary's claims must be labelled UNVERIFIED.

A compaction summary carries claims that were not re-verified against live
state this turn. Without an explicit instruction the model re-presents them
as current fact. SUMMARY_PREFIX must therefore tell the model to label any
claim not re-verified against live state as UNVERIFIED when reused.

Invariant (not a change detector): the prefix names the label (UNVERIFIED)
and scopes it to claims not re-verified against live state — so the model
does not blanket-mark every reused claim, and does not present stale claims
as current.
"""

from session_rules.turns import SUMMARY_PREFIX


def test_summary_prefix_names_the_unverified_label():
    assert "UNVERIFIED" in SUMMARY_PREFIX


def test_summary_prefix_scopes_labelling_to_un_reverified_claims():
    # Scoped to claims NOT re-verified against live state: the model must not
    # blanket-mark every reused claim, only the ones it did not re-check.
    assert "re-verified" in SUMMARY_PREFIX
    assert "live state" in SUMMARY_PREFIX