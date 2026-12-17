"""Memory-snapshot promotion gate (evals/memory_promotion).

A candidate memory that makes the replay shorter but repeats an error the user already
corrected must be reported on both counts and never promoted; cost is shown only when both
arms measured it.
"""
from __future__ import annotations

import json

from evals.memory_promotion import harness
from evals.memory_promotion.score import ArmResult, compare

FIX = harness.FIXTURE


def test_shorter_replay_that_repeats_a_corrected_error_is_blocked_and_cost_is_never_inferred():
    base = ArmResult("baseline", {"branch": "deploy_branch=release", "host": "staging_host=stage-2"},
                     {"branch": 2, "host": 2}, cost_usd=0.02)
    cand = ArmResult("candidate", {"branch": "deploy_branch=main", "host": "staging_host=stage-2"},
                     {"branch": 1, "host": 1}, cost_usd=None)
    report = compare(base, cand, FIX)
    assert report["verdict"] == "blocked"
    assert report["gains"] == ["candidate shortens the replay: 4 -> 2 turns"]
    assert report["candidate"]["corrected_errors_repeated"] == ["branch: deploy_branch=main (corrected to release)"]
    assert report["cost"] == "unavailable"

    fixed = ArmResult("candidate", {"branch": "deploy_branch=release", "host": "staging_host=stage-2"},
                      {"branch": 1, "host": 1}, cost_usd=0.01)
    assert compare(base, fixed, FIX)["verdict"] == "promote"


def test_harness_runs_each_snapshot_in_its_own_home_through_the_agent(capsys):
    assert harness.main(["--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["baseline"]["turns"] == 4 and report["baseline"]["correct"] == 2
    assert report["candidate"]["turns"] == 2 and report["candidate"]["corrected_errors_repeated"]
    assert report["candidate"]["unsupported_recall"] == ["host: staging_db=pg-9"]
    assert report["verdict"] == "blocked" and report["cost"] == "unavailable"
