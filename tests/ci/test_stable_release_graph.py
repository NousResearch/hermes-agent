"""The release workflow's dependency graph enforces publication ordering."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scripts.releases import lanes as lane_set, stable

from tests.ci.desktop_release_roles import evaluate, gate
from tests.ci.workflow_steps import is_checkout

ROOT = Path(__file__).resolve().parents[2]


def workflow(name):
    return YAML(typ="base").load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))


def direct_needs(jobs, name):
    needs = jobs[name].get("needs", [])
    return [needs] if isinstance(needs, str) else needs


def ancestors(jobs, name):
    seen = set()
    pending = [name]
    while pending:
        needs = jobs[pending.pop()].get("needs", [])
        for item in [needs] if isinstance(needs, str) else needs:
            if item not in seen:
                seen.add(item)
                pending.append(item)
    return seen


def test_diagnostic_archive_cannot_hold_a_docker_release_while_bundle_claims_still_require_it():
    jobs = workflow("stable-release.yml")["jobs"]
    gate_cmd = next(step["run"] for step in jobs["acceptance"]["steps"] if "stable gate " in step.get("run", ""))
    required = gate_cmd.split("stable gate ")[1].split()

    # 1. Docker + diagnostic Linux: archive-inputs serves only diagnostic Linux, so its failure
    #    must not block Docker acceptance or appear as a direct acceptance dependency.
    docker_linux = lane_set.select(only=["docker", "linux"])
    needs_docker = {name: {"result": result} for name, result in stable.gate_expectations(required, docker_linux).items()}
    needs_docker["archive-inputs"] = {"result": "failure"}
    stable.require_gate(needs_docker, required, lanes=docker_linux)
    assert "archive-inputs" not in direct_needs(jobs, "acceptance")

    # 2. A claim with a required bundle (macos-arm64): an archive-inputs failure skips the
    #    candidate build, which still blocks acceptance cleanly through the candidate's own result.
    macos_lanes = lane_set.select(only=["macos-arm64", "smoke"])
    candidate_runs = gate(
        jobs["candidates-darwin-arm64"]["if"],
        {},
        {
            "admit": {"result": "success", "outputs": {"jobs": json.dumps(lane_set.jobs_to_run(macos_lanes)),
                                                      "reused": "[]"}},
            "archive-inputs": {"result": "failure"},
        },
    )
    assert not candidate_runs
    needs_macos = {name: {"result": result} for name, result in stable.gate_expectations(required, macos_lanes).items()}
    needs_macos["candidates-darwin-arm64"] = {"result": "skipped"}
    with pytest.raises(ValueError, match="candidates-darwin-arm64=skipped"):
        stable.require_gate(needs_macos, required, lanes=macos_lanes)


def test_admit_can_read_the_claim_draft():
    jobs = workflow("stable-release.yml")["jobs"]
    assert jobs["admit"]["permissions"]["contents"] == "write"


def test_release_reuses_whole_ci_and_docker_before_publication():
    jobs = workflow("stable-release.yml")["jobs"]
    assert jobs["ci"]["uses"] == "./.github/workflows/ci.yaml"
    assert jobs["ci"]["with"]["release"] == "true"
    assert "secrets" not in jobs["ci"]
    assert jobs["docker"]["uses"] == jobs["publish-docker"]["uses"]
    assert jobs["docker"]["with"]["release-phase"] == "test"
    # B7: every gate and every signed candidate starts straight after admit.
    # The acceptance join requires CI, so a slow gate cannot delay a build.
    for parallel in ("docker", "nix", "pm-bundle", "termux-checks", "windows-live", "install-e2e"):
        assert direct_needs(jobs, parallel) == ["admit"], parallel
    candidate_calls = ["candidates-darwin-arm64", "candidates-win32-arm64",
                       "candidates-win32-x64", "candidates-win32-bundle", "candidates-termux"]
    smoke_calls = ["smoke-darwin-arm64", "smoke-win32-arm64", "smoke-win32-x64"]
    assert direct_needs(jobs, "archive-inputs") == ["admit"]
    # Candidate builds wait only on admit + single shared archive-inputs; win32-bundle waits on both Windows arches.
    for call in candidate_calls:
        assert set(direct_needs(jobs, call)) <= {
            "admit", "archive-inputs", "candidates-win32-arm64", "candidates-win32-x64"}, call
    required = {"archive-inputs", "ci", "docker", "nix", "pm-bundle", "install-e2e", "windows-packaged",
                "macos-packaged-arm64", "termux-checks", "windows-live",
                "candidate-manifest", "transitions-darwin-arm64",
                "transitions-win32", "bootstrap-version", *candidate_calls, *smoke_calls}
    assert required <= ancestors(jobs, "acceptance")
    # B3: stable calls one build group at a time; win32-bundle uses its own 2-job workflow
    # and the Linux groups use desktop-release-linux.yml instead of spawning 31-job graphs.
    assert "candidates" not in jobs
    for name, group in (("candidates-darwin-arm64", "darwin-arm64"),
                        ("candidates-win32-arm64", "win32-arm64"),
                        ("candidates-win32-x64", "win32-x64"),
                        ("candidates-termux", "termux")):
        call = jobs[name]
        assert call["uses"] == "./.github/workflows/desktop-bundled-release.yml"
        assert call["with"]["release-phase"] == "candidate"
        assert call["with"]["jobs"] == group
        assert call["with"]["skip-archive-inputs"] == "true"
        assert call["with"]["skip-smoke"] == "true"
        assert {"tag", "claim-tag", "claim-object"} <= set(call["with"])
    win_bundle = jobs["candidates-win32-bundle"]
    assert win_bundle["uses"] == "./.github/workflows/desktop-release-win32-bundle.yml"
    assert win_bundle["with"]["release-phase"] == "candidate"
    assert {"tag", "claim-tag", "claim-object"} <= set(win_bundle["with"])
    assert {"candidates-win32-arm64", "candidates-win32-x64"} <= set(win_bundle["needs"])
    # Native smokes run directly at top level in parallel with bundle assembly and upgrade acceptance.
    for smoke_job, build_job in (("smoke-darwin-arm64", "candidates-darwin-arm64"),
                                 ("smoke-win32-arm64", "candidates-win32-arm64"),
                                 ("smoke-win32-x64", "candidates-win32-x64")):
        assert direct_needs(jobs, smoke_job) == ["admit", build_job], smoke_job
        assert jobs[smoke_job]["uses"] == "./.github/workflows/desktop-bundle-smoke.yml", smoke_job
    # Diagnostic Linux AppImage builds run on canaries (off on default stable) and
    # never gate candidate-manifest, publish-canary, acceptance, publication, or complete.
    diagnostic_calls = ("candidates-linux-x64", "candidates-linux-arm64")
    for name, arch in zip(diagnostic_calls, ("x64", "arm64"), strict=True):
        call = jobs[name]
        assert direct_needs(jobs, name) == ["admit", "archive-inputs"]
        assert call["uses"] == "./.github/workflows/desktop-release-linux.yml"
        assert call["with"]["arch"] == arch
        assert {"tag", "claim-tag", "claim-object"} <= set(call["with"])
    for gated in ("candidate-manifest", "publish-canary", "acceptance", "publish-bundles", "publication", "complete"):
        assert set(diagnostic_calls).isdisjoint(ancestors(jobs, gated)), gated
    # Diagnostic Linux updater feed publication is strictly one-way downstream of
    # publish-canary and both single-arch diagnostic Linux calls, and never gates any release job.
    linux_pub = jobs["publish-linux-updater"]
    assert set(direct_needs(jobs, "publish-linux-updater")) == {
        "admit", "candidates-linux-x64", "candidates-linux-arm64", "publish-canary",
    }
    assert linux_pub.get("continue-on-error") == "true"
    for gated in ("candidate-manifest", "publish-canary", "acceptance", "publish-bundles",
                  "publication", "complete", "track-canary-red"):
        assert "publish-linux-updater" not in ancestors(jobs, gated), gated
    # Cross-run Linux stable smoke evidence recorder is likewise strictly one-way and non-gating.
    linux_ev = jobs["stage-linux-evidence"]
    assert set(direct_needs(jobs, "stage-linux-evidence")) == {
        "admit", "candidates-linux-x64", "candidates-linux-arm64",
    }
    assert linux_ev.get("continue-on-error") == "true"
    for gated in ("candidate-manifest", "publish-canary", "acceptance", "publish-bundles",
                  "publication", "complete", "track-canary-red"):
        assert "stage-linux-evidence" not in ancestors(jobs, gated), gated
    # B4: each install arm starts from its own receipt, and the manifest is
    # written after every candidate build and native smoke.
    for name in ("transitions", "macos-packaged"):
        assert name not in jobs
    assert set(jobs["candidate-manifest"]["needs"]) == \
        {"admit", *candidate_calls, *smoke_calls}
    for receipt, call, packaged, matrix, planner in (
            ("transitions-darwin-arm64", "candidates-darwin-arm64", "macos-packaged-arm64", "macos",
             "transitions-darwin-arm64"),
            # The Windows legs start from the published OLD at admit time (windows-baseline) and
            # wait for transitions-win32's check run themselves before they read NEW.
            ("transitions-win32", "candidates-win32-bundle", "windows-packaged", "windows", "windows-baseline")):
        assert jobs[receipt]["needs"] == ["admit", call]
        # The packaged leg names the claim commit, so it reads admit directly.
        assert jobs[packaged]["needs"] == ["admit", planner]
        assert jobs[packaged]["strategy"]["matrix"] == \
            "${{ fromJSON(needs." + planner + ".outputs." + matrix + ") }}"
    assert direct_needs(jobs, "windows-baseline") == ["admit"]
    # The planner the Windows arm runs on, and the job that blocks a leg whose wait for NEW ran
    # out, are both acceptance gates (stable.PACKAGED_BY excuses them when there is no OLD).
    gated = next(step["run"] for step in jobs["acceptance"]["steps"] if "stable gate" in step.get("run", ""))
    for name in ("windows-baseline", "windows-packaged-wait"):
        assert name in jobs["acceptance"]["needs"] and f" {name}" in gated
    assert jobs["windows-packaged-wait"]["needs"] == ["admit", "windows-baseline", "windows-packaged"]
    assert jobs["windows-packaged"]["with"]["await-check"] == jobs["transitions-win32"]["name"]
    # B5: publish-docker starts when the docker tests pass; it does not wait
    # for the acceptance join. Neither does publish-bundles: it waits for the built, signed,
    # staged and smoked candidate, so the run turns publishable while the test callers run.
    assert jobs["publish-docker"]["needs"] == ["admit", "docker"]
    assert {"admit", "docker"} <= ancestors(jobs, "publish-docker")
    assert "acceptance" not in ancestors(jobs, "publish-docker")
    shipped = {"archive-inputs", "candidate-manifest", *candidate_calls, *smoke_calls}
    assert shipped <= ancestors(jobs, "publish-bundles")
    from scripts.releases import waiver

    for early in ("publish-bundles", "publishable"):
        assert ancestors(jobs, early).isdisjoint({"acceptance", *waiver.WAIVABLE}), early
    assert shipped | {"docker", "publish-docker", "publish-bundles"} <= ancestors(jobs, "publishable")
    # complete (the green verdict and autopublish) still waits for every test, and the canary
    # and commit publications still wait for acceptance, so require-green keeps its meaning.
    assert required | {"acceptance", "publishable"} <= ancestors(jobs, "complete")
    for held in ("publish-canary", "publish-commit"):
        assert "acceptance" in direct_needs(jobs, held), held
    assert {"publish-docker", "publish-bundles", "publication"} <= ancestors(jobs, "complete")
    assert "promote-docker" not in jobs and "promote-bundles" not in jobs
    # The gates must run to judge a failed or skipped prerequisite, not skip with it.
    for name in ("acceptance", "publication", "complete"):
        failed = {need: {"result": "failure"} for need in ancestors(jobs, name)}
        assert gate(jobs[name]["if"], {}, failed), name
    # publishable judges a red build too (always()), once admission passed.
    admitted = {"admit": {"result": "success", "outputs": {"jobs": json.dumps({"publishable": True})}}}
    failed = {need: {"result": "failure"} for need in ancestors(jobs, "publishable") - {"admit"}}
    assert gate(jobs["publishable"]["if"], {}, {**failed, **admitted})


LANE_SETS = {
    "default": lane_set.DEFAULT,
    "everything": frozenset(lane_set.NAMES),
    "windows and docker, untested": lane_set.select(only=["windows", "docker"]),
    "docker only": lane_set.select(only=["docker"]),
    "no mac": lane_set.select(without=["macos-arm64"]),
    "no tests": lane_set.select(without=lane_set.NAMES[6:]),
    "nothing": frozenset(),
    # Each lane alone and each lane missing, so no job's condition can borrow another lane's flag.
    **{f"only {name}": frozenset({name}) for name in lane_set.NAMES},
    **{f"everything but {name}": frozenset(lane_set.NAMES) - {name} for name in lane_set.NAMES},
}


@pytest.mark.parametrize("policy", lane_set.POLICIES)
@pytest.mark.parametrize("lanes", LANE_SETS.values(), ids=LANE_SETS)
def test_every_lane_controlled_job_runs_exactly_when_the_lane_table_says(lanes, policy):
    """The workflow's `if` conditions and the gate's expectations describe the same graph."""
    jobs = workflow("stable-release.yml")["jobs"]
    runs = lane_set.jobs_to_run(lanes, policy)
    admit = {"result": "success", "outputs": {"lanes": json.dumps(lane_set.flags(lanes)),
                                              "jobs": json.dumps(runs), "policy": policy, "reused": "[]"}}

    def result(name):
        if name == "admit":
            return admit
        # What the job does under these lanes is what the table says (a job outside it never skips).
        return {"result": "success" if runs.get(name, True) else "skipped",
                "outputs": {"baseline": "published"}}

    for name, wanted in runs.items():
        assert name in jobs, name
        needs = {need: result(need) for need in direct_needs(jobs, name)}
        assert gate(jobs[name].get("if", "true"), {}, needs) == wanted, (name, sorted(lanes))
    # A job that is not lane-controlled never skips with the lanes.
    for name in set(jobs) - set(runs) - {"admit", "acceptance", "publication", "complete",
                                         "candidate-manifest", "publish-bundles"}:
        assert "outputs.jobs" not in str(jobs[name].get("if", "")), name


@pytest.mark.parametrize("policy", ("stable", "canary"))
def test_a_retry_runs_every_consumer_of_a_reused_build(policy):
    """A retry (release.py retry --from smoke) switches the reused builds off in `jobs`; every
    job downstream of them still runs, because `reused` stands in for their success."""
    from scripts.releases import resume

    jobs = workflow("stable-release.yml")["jobs"]
    lanes = lane_set.NAMES if policy == "stable" else lane_set.CANARY
    runs = lane_set.jobs_to_run(lanes, policy)
    chosen = resume.plan(start="smoke", runs=runs, earlier={job: "success" for job in resume.JOB_STAGE})
    admit = {"result": "success", "outputs": {"lanes": json.dumps(lane_set.flags(lanes)), "policy": policy,
                                              "jobs": json.dumps(chosen.jobs(runs)),
                                              "reused": json.dumps(sorted(chosen.reused))}}
    assert {"archive-inputs", "candidates-darwin-arm64", "candidates-win32-bundle"} <= chosen.reused

    def result(name):
        if name == "admit":
            return admit
        return {"result": "skipped" if name in chosen.reused else "success", "outputs": {"baseline": "published"}}

    for name in chosen.fresh | {job for job in runs if job not in resume.JOB_STAGE and runs[job]}:
        needs = {need: result(need) for need in direct_needs(jobs, name)}
        assert gate(jobs[name].get("if", "true"), {}, needs), name


def test_a_canary_runs_every_stable_job_with_every_lane_and_differs_only_in_publication():
    """canary-release.yml runs this same workflow: nothing to keep in sync. With the canary's lanes
    (every lane except the signed-package upgrade arms and opt-in Termux) the canary runs the same
    jobs a stable release with those lanes runs, except the other policy's publication job."""
    jobs = workflow("stable-release.yml")["jobs"]
    # The canary app cannot upgrade a stable install; install-e2e tests old stable -> this commit.
    # Termux and Microsoft Store stay opt-in via --with termux / --with windows-store.
    assert lane_set.CANARY == frozenset(lane_set.NAMES) - {"upgrade", "termux", "windows-store"}
    canary = lane_set.jobs_to_run(lane_set.CANARY, "canary")
    assert set(canary) <= set(jobs)
    upgrade = {job for job, needs in lane_set.JOB_LANES.items() if "upgrade" in needs}
    assert upgrade == {"transitions-darwin-arm64", "transitions-win32", "windows-baseline",
                       "macos-packaged-arm64", "windows-packaged", "windows-packaged-wait"}
    termux_jobs = {"candidates-termux", "termux-checks"}
    stable_all = lane_set.jobs_to_run(lane_set.NAMES, "stable")
    policy_diff = {job for job, policies in lane_set.POLICY_JOBS.items()
                   if ("canary" in policies) != ("stable" in policies)}
    assert {job for job in canary if canary[job] != stable_all[job]} == policy_diff | upgrade | termux_jobs
    # Diagnostic Linux runs on canaries even though a default stable claim leaves it out, while
    # Termux remains opt-in via --with termux.
    assert {job for job, runs in canary.items() if not runs} == (
        {"publish-bundles", "publishable", "publish-commit"} | upgrade | termux_jobs
    )
    for linux_job in ("candidates-linux-x64", "candidates-linux-arm64"):
        assert canary[linux_job] and not lane_set.jobs_to_run(lane_set.DEFAULT)[linux_job], linux_job
    canary_with_termux = lane_set.jobs_to_run(lane_set.select(policy="canary", with_=["termux"]), "canary")
    for termux_job in termux_jobs:
        assert not canary[termux_job] and not lane_set.jobs_to_run(lane_set.DEFAULT)[termux_job], termux_job
        assert canary_with_termux[termux_job], termux_job
    with pytest.raises(ValueError, match="policy"):
        lane_set.jobs_to_run(lane_set.CANARY, "preview")
    # The run is titled by policy; stable keeps the title the sequencer matches runs by.
    from scripts.releases.stable import claim_run_title
    title = workflow("stable-release.yml")["run-name"]
    prefix, rest = title.split(" release ", 1)
    assert rest == "${{ inputs.tag }}"
    assert evaluate(prefix, {"tag": "rc.1-v1.2.3"}, {}) == "Stable"
    assert evaluate(prefix, {"tag": "canary.20261021T064100Z-v1.2.3"}, {}) == "Canary"
    assert evaluate(prefix, {"tag": "commit.20261021T064100Z-v1.2.3"}, {}) == "Commit"
    assert claim_run_title("rc.1-v1.2.3") == "Stable release rc.1-v1.2.3"
    assert claim_run_title("commit.20261021T064100Z-v1.2.3") == "Commit release commit.20261021T064100Z-v1.2.3"


def test_diagnostic_linux_updater_feed_runs_only_after_canary_publication():
    """publish-linux-updater runs only after publish-canary succeeds on a canary run; never on stable rehearsals or commit builds."""
    jobs = workflow("stable-release.yml")["jobs"]
    pub = jobs["publish-linux-updater"]
    canary_needs = {
        "admit": {"result": "success", "outputs": {"policy": "canary"}},
        "candidates-linux-x64": {"result": "success"},
        "candidates-linux-arm64": {"result": "success"},
        "publish-canary": {"result": "success"},
    }
    assert gate(pub["if"], {}, canary_needs)
    # Must never run on stable (including green rehearsals) or commit builds.
    for policy in ("stable", "commit"):
        assert not gate(pub["if"], {}, {**canary_needs, "admit": {"result": "success", "outputs": {"policy": policy}}}), policy
    # Must never run if publish-canary did not succeed or if the run was cancelled.
    for state in ("failure", "skipped", "cancelled"):
        assert not gate(pub["if"], {}, {**canary_needs, "publish-canary": {"result": state}}), state
    assert not gate(pub["if"], {}, canary_needs, cancelled=True)
    # Must invoke scripts.releases.linux through ruamel-provisioned python_packages (bootstrap Python lacks ruamel).
    run_steps = [step.get("run", "") for step in pub["steps"]]
    assert any("scripts.ci.python_packages ruamel.yaml==" in cmd and "-m scripts.releases.linux publish" in cmd for cmd in run_steps)
    for key in ("LINUX_X64_STAGED", "LINUX_X64_SMOKE_PASSED", "LINUX_ARM64_STAGED", "LINUX_ARM64_SMOKE_PASSED", "PUBLISH_CANARY_RESULT"):
        assert key in pub["env"], key


def test_stage_linux_evidence_runs_only_for_stable_when_both_arches_pass_smoke():
    """stage-linux-evidence runs only on stable claims where both Linux arches staged and passed smoke; never on canary, commit, or partial/failed smokes."""
    jobs = workflow("stable-release.yml")["jobs"]
    ev = jobs["stage-linux-evidence"]
    both_passed = {
        "admit": {"result": "success", "outputs": {"policy": "stable"}},
        "candidates-linux-x64": {"result": "success", "outputs": {"linux-x64-staged": "true", "linux-x64-smoke-passed": "true"}},
        "candidates-linux-arm64": {"result": "success", "outputs": {"linux-arm64-staged": "true", "linux-arm64-smoke-passed": "true"}},
    }
    assert gate(ev["if"], {}, both_passed)
    for policy in ("canary", "commit"):
        assert not gate(ev["if"], {}, {**both_passed, "admit": {"result": "success", "outputs": {"policy": policy}}}), policy
    # Default stable without --with linux (candidates skipped -> empty outputs) or either arch failing smoke must skip.
    for broken in (
        {"candidates-linux-x64": {"result": "skipped", "outputs": {}}},
        {"candidates-linux-x64": {"result": "success", "outputs": {"linux-x64-staged": "true", "linux-x64-smoke-passed": "false"}}},
        {"candidates-linux-arm64": {"result": "success", "outputs": {"linux-arm64-staged": "false", "linux-arm64-smoke-passed": "true"}}},
    ):
        assert not gate(ev["if"], {}, {**both_passed, **broken}), broken
    assert not gate(ev["if"], {}, both_passed, cancelled=True)
    run_steps = [step.get("run", "") for step in ev["steps"]]
    assert any("scripts.ci.python_packages ruamel.yaml==" in cmd and "-m scripts.releases.linux record-evidence" in cmd for cmd in run_steps)


def test_canary_publication_follows_its_claims_green_policy_and_never_touches_stable():
    jobs = workflow("stable-release.yml")["jobs"]
    canary = lane_set.jobs_to_run(lane_set.CANARY, "canary")
    publish = jobs["publish-canary"]
    assert publish["needs"] == ["admit", "candidate-manifest", "acceptance"]
    # Custody re-checks the same flag the job's `if` reads.
    assert publish["env"]["REQUIRE_GREEN"] == "${{ needs.admit.outputs.require-green }}"
    assert jobs["admit"]["outputs"]["require-green"] == "${{ steps.admit.outputs.require-green }}"
    manifest = {"result": "success"}

    def admit_with(green: str) -> dict:
        return {"result": "success", "outputs": {"jobs": json.dumps(canary), "policy": "canary",
                                                 "require-green": green}}

    for green, red_suite_publishes in (("false", True), ("true", False)):
        needs = {"admit": admit_with(green), "candidate-manifest": manifest}
        # Without require-green a red suite reports in the same run and does not hold the canary
        # back; with it, publication waits for acceptance exactly as a stable release does.
        assert gate(publish["if"], {}, {**needs, "acceptance": {"result": "failure"}}) is red_suite_publishes
        assert gate(publish["if"], {}, {**needs, "acceptance": {"result": "success"}})
        # A failed or skipped candidate (a build or smoke went red) publishes nothing either way.
        for result in ("failure", "skipped", "cancelled"):
            assert not gate(publish["if"], {}, {**needs, "candidate-manifest": {"result": result},
                                                "acceptance": {"result": "success"}}), result
        assert not gate(publish["if"], {}, {**needs, "acceptance": {"result": "success"}}, cancelled=True)
    admit = admit_with("false")
    # A stable release never runs it, and a canary never runs stable publication (Store included).
    stable_admit = {"result": "success", "outputs": {"jobs": json.dumps(lane_set.jobs_to_run(lane_set.NAMES))}}
    assert not gate(publish["if"], {}, {"admit": stable_admit, "candidate-manifest": manifest,
                                        "acceptance": {"result": "success"}})
    bundles = jobs["publish-bundles"]
    accepted = {"admit": admit, "acceptance": {"result": "success"}, "candidate-manifest": manifest}
    assert not gate(bundles["if"], {}, accepted)
    store = workflow("desktop-release-publish.yml")["jobs"]["stable-store"]["if"]
    publish_phase = {"skip-store": False}
    assert gate(store, {**publish_phase, "tag": "rc.1-v1.2.3"}, {"validate": {"result": "success"}})
    assert not gate(store, {**publish_phase, "tag": "canary.20261021T064100Z-v1.2.3"},
                    {"validate": {"result": "success"}})
    # Publication runs the canary controller under the job's own needs, with the pinned candidate.
    steps = publish["steps"]
    assert any("release_artifacts publish" in step.get("run", "") for step in steps)
    advance = next(step for step in steps if "channel_releases canary" in step.get("run", ""))
    assert publish["env"]["RELEASE_NEEDS"] == "${{ toJSON(needs) }}"
    assert publish["env"]["CANDIDATE_MANIFEST_SHA256"] == "${{ needs.candidate-manifest.outputs.manifest-sha256 }}"
    assert publish["env"]["RELEASE_TAG_OBJECT"] == "${{ needs.admit.outputs.claim-object }}"
    assert advance["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert publish["permissions"] == {"contents": "write"}
    # The stable publication pass (stable heads, stable/latest aliases, Store commit) is stable-only;
    # the canary aliases move only for a canary whose image was pushed.
    complete = jobs["complete"]["steps"]
    canary_needs = {"admit": admit, "publish-docker": {"result": "success"},
                    "publish-canary": {"result": "success"}}
    for step in complete:
        name = step.get("name", "")
        if name.startswith(("Reconcile ordered", "Set up Docker Buildx for ordered", "Log in to Docker Hub for ordered")):
            assert not gate(step["if"], {}, canary_needs, job_if=False), name
            assert gate(step["if"], {}, {"admit": {"result": "success", "outputs": {"policy": "stable"}}},
                        job_if=False), name
        if "canary aliases" in name or "canary Docker aliases" in name:
            # They follow the published canary: a red suite the canary's claim does not wait for
            # (the gate step failing) still moves them, ...
            assert gate(step["if"], {}, canary_needs, job_if=False, failed=True), name
            # ... but never ahead of the canary itself. publish-canary is skipped when a
            # require-green claim's acceptance is red, a package failed, or the lanes are narrowed.
            for held in ("skipped", "failure", "cancelled"):
                assert not gate(step["if"], {}, {**canary_needs, "publish-canary": {"result": held}},
                                job_if=False, failed=True), (name, held)
            assert not gate(step["if"], {}, {**canary_needs, "publish-docker": {"result": "failure"}},
                            job_if=False), name


def test_lane_inputs_reach_the_workflows_they_configure():
    jobs = workflow("stable-release.yml")["jobs"]
    # Tests the image and Linux diagnostic builds run for themselves follow their own lane;
    # native desktop smokes run as decoupled top-level calls gated by the smoke lane.
    assert jobs["docker"]["with"]["skip-tests"] == "${{ !fromJSON(needs.admit.outputs.lanes)['docker-tests'] }}"
    for name in ("candidates-darwin-arm64", "candidates-win32-arm64",
                 "candidates-win32-x64", "candidates-termux"):
        assert jobs[name]["with"]["skip-tests"] == "${{ !fromJSON(needs.admit.outputs.lanes).smoke }}", name
        assert jobs[name]["with"]["skip-smoke"] == "true", name
    for name in ("candidates-linux-x64", "candidates-linux-arm64"):
        assert jobs[name]["with"]["skip-tests"] == "${{ !fromJSON(needs.admit.outputs.lanes).smoke }}", name
    # Which Windows packages the shared builds make follows the two Windows lanes, and the Store
    # submission follows the Store lane.
    store_off = "${{ !fromJSON(needs.admit.outputs.lanes)['windows-store'] }}"
    for name in ("candidates-win32-arm64", "candidates-win32-x64", "candidates-win32-bundle"):
        assert jobs[name]["with"]["skip-signed"] == "${{ !fromJSON(needs.admit.outputs.lanes).windows }}", name
        assert jobs[name]["with"]["skip-store"] == store_off, name
    assert jobs["publish-bundles"]["with"]["skip-store"] == store_off
    publish_wf = workflow("desktop-release-publish.yml")["jobs"]
    assert "inputs.skip-store" in publish_wf["stable-store"]["if"]
    assert {"lanes", "jobs"} <= set(jobs["admit"]["outputs"])
    for name in ("acceptance", "publication", "complete"):
        gate_step = next(step for step in jobs[name]["steps"]
                         if "scripts.releases.stable gate" in step.get("run", ""))
        lanes = {"RELEASE_NEEDS": "${{ toJSON(needs) }}",
                 "LANES": "${{ needs.admit.outputs.lanes }}",
                 "POLICY": "${{ needs.admit.outputs.policy }}"}
        # acceptance and complete also name the claim so a stable gate can read its waivers
        # (scripts/releases/waiver.py); publication reads none.
        waivers = {"GH_TOKEN": "${{ github.token }}",
                   "RELEASE_CLAIM_TAG": "${{ needs.admit.outputs.claim-tag }}",
                   "RELEASE_COMMIT": "${{ needs.admit.outputs.commit }}"}
        expected = lanes if name == "publication" else {**lanes, **waivers}
        if name == "acceptance":  # the acceptance gate writes the run's failure report artifact
            expected["FAILURE_REPORT_DIR"] = "${{ runner.temp }}/failure-report"
        assert gate_step["env"] == expected, name
        if name != "publication":  # the gate lists the run's jobs when a waiver is recorded
            assert jobs[name]["permissions"].get("actions") == "read", name
        gated = gate_step["run"].split(" gate ", 1)[1].split()
        assert set(gated) <= set(direct_needs(jobs, name)), name


def test_a_store_only_build_is_handed_no_signing_variables():
    """after-pack and electron-builder sign whenever AZURE_SIGN_* are set; the Azure login is skipped
    with the signed lane, so the build step must see them empty."""
    jobs = workflow("desktop-bundled-release.yml")["jobs"]
    step = next(step for step in jobs["build-win32-x64-release"]["steps"] if step.get("name") == "Build and package")
    azure = {key: value for key, value in step["env"].items() if key.startswith("AZURE_") and key != "AZURE_TOKEN_CREDENTIALS"}
    assert set(azure) == {"AZURE_SIGN_ENDPOINT", "AZURE_SIGN_ACCOUNT", "AZURE_SIGN_PROFILE", "AZURE_SIGN_PUBLISHER",
                          "AZURE_CLIENT_ID", "AZURE_TENANT_ID"}
    for key, value in azure.items():
        assert value == f"${{{{ inputs.skip-signed != true && vars.{key} || '' }}}}", key


def test_admit_emits_the_same_lanes_and_jobs_the_gate_reads(tmp_path):
    from scripts.releases import stable

    output = tmp_path / "output"
    summary = tmp_path / "summary"
    admitted = {"claim_tag": "rc.1-v1.2.3", "claim_object": "a" * 40, "tag": "v1.2.3", "commit": "b" * 40,
                "version": "1.2.3", "attempt": 1, "claim_epoch": 1, "autopublish": False,
                "lanes": lane_set.select(only=["windows", "docker"]), "require_green": True,
                "policy": "stable"}
    env = {"GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(summary), "GITHUB_REPOSITORY": "o/r"}
    from unittest import mock
    with mock.patch.object(stable, "check_claim", return_value=admitted), \
            mock.patch.object(stable, "output", return_value=json.dumps(
                {"tagName": "rc.1-v1.2.3", "isDraft": True, "isPrerelease": False, "databaseId": 7})):
        stable.admit(env)
    emitted = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert lane_set.from_flags(json.loads(emitted["lanes"])) == admitted["lanes"]
    assert json.loads(emitted["jobs"]) == lane_set.jobs_to_run(admitted["lanes"])
    assert emitted["policy"] == "stable" and emitted["claim-tag"] == "rc.1-v1.2.3"
    assert "on: docker, windows" in summary.read_text(encoding="utf-8")


def test_a_skipped_upgrade_arm_never_skips_a_gated_publish_job():
    """The signed-package upgrade arms skip when there is no published baseline (the first bundled
    release). A gated job downstream of one without a status function inherits that skip, and the
    publication gate then refuses it: rc.11-v0.21.7 blocked on publish-bundles=skipped."""
    from scripts.releases.stable import PACKAGED_BY

    jobs = workflow("stable-release.yml")["jobs"]

    for name, job in jobs.items():
        if set(PACKAGED_BY) & ancestors(jobs, name):
            condition = str(job.get("if", ""))
            assert "always()" in condition or "!cancelled()" in condition, (
                f"{name} skips whenever an upgrade arm skips")


# Report-only lanes: they run on a release but must never hold one.
ADVISORY_CI_JOBS = frozenset({"e2e-desktop-perf"})


def test_all_applicable_ci_jobs_are_aggregated():
    jobs = workflow("ci.yaml")["jobs"]
    checks = {name for name, job in jobs.items() if "uses" in job}
    assert checks - ADVISORY_CI_JOBS <= set(jobs["all-checks-pass"]["needs"])
    assert "e2e-desktop" not in jobs
    assert "workflow_call" in workflow("ci.yaml")["on"]


def test_an_advisory_ci_job_can_never_fail_a_release():
    """Not in the gate, and every job it runs is continue-on-error, so the called workflow (and
    with it stable-release's `ci` result, which acceptance reads) stays green on a red perf run."""
    jobs = workflow("ci.yaml")["jobs"]
    for name in ADVISORY_CI_JOBS:
        assert name not in jobs["all-checks-pass"]["needs"], name
        called = workflow(jobs[name]["uses"].removeprefix("./.github/workflows/"))
        for job_name, job in called["jobs"].items():
            assert str(job.get("continue-on-error")).lower() == "true", f"{name}: {job_name} can fail the caller"


def test_claim_custody_and_final_payload_identity_reach_every_privileged_phase():
    release = workflow("stable-release.yml")
    jobs = release["jobs"]
    # The claim is the one record of the attempt's policy; a dispatch cannot override it.
    inputs = set(release["on"]["workflow_dispatch"]["inputs"])
    assert not {"autopublish", "lanes", "skip-bundles", "skip-tests"}.intersection(inputs)
    assert {"claim-tag", "claim-object", "tag", "commit", "version", "release-id", "release-epoch"} <= \
        set(jobs["admit"]["outputs"])
    for name in ("publish-bundles", *("candidates-darwin-arm64",
                                      "candidates-win32-arm64", "candidates-win32-x64",
                                      "candidates-win32-bundle", "candidates-termux")):
        call = jobs[name]["with"]
        assert call["tag"] == "${{ needs.admit.outputs.tag }}"
        assert call["claim-tag"] == "${{ needs.admit.outputs.claim-tag }}"
        assert call["claim-object"] == "${{ needs.admit.outputs.claim-object }}"
    desktop = workflow("desktop-bundled-release.yml")
    assert "release-epoch" in desktop["jobs"]["validate"]["outputs"]
    for termux_job in ("termux-deb-release", "termux-deb-commit", "termux-deb"):
        assert "HERMES_RELEASE_EPOCH" not in desktop["jobs"][termux_job]["env"]
    # B3: each build group stages its own receipt before its smoke, and the
    # receipt URL and digest cross the call boundary as workflow outputs.
    assert "manifest-url" not in desktop["on"]["workflow_call"]["outputs"]
    assert "manifest-sha256" not in desktop["on"]["workflow_call"]["outputs"]
    win_bundle_wf = workflow("desktop-release-win32-bundle.yml")
    receipts = {
        "darwin-arm64": (desktop, "stage-receipt-darwin-arm64"),
        "win32-bundle": (win_bundle_wf, "assemble-win32-bundle"),
    }
    for group, (wf_doc, job) in receipts.items():
        producer = wf_doc["jobs"][job]
        assert producer["outputs"]["receipt-url"] == "${{ steps.receipt.outputs.receipt-url }}"
        assert producer["outputs"]["receipt-sha256"] == "${{ steps.receipt.outputs.receipt-sha256 }}"
        for suffix, output in (("url", "receipt-url"), ("sha256", "receipt-sha256")):
            expected = "${{ jobs." + job + ".outputs." + output + " }}"
            assert wf_doc["on"]["workflow_call"]["outputs"][f"{group}-receipt-{suffix}"]["value"] == expected
    for name in ("smoke-darwin-arm64",):
        assert f"stage-receipt-{name.removeprefix('smoke-')}" in desktop["jobs"][name]["needs"]
    for call, key, output in (("candidates-darwin-arm64", "RECEIPT_URL", "darwin-arm64-receipt-url"),
                              ("candidates-darwin-arm64", "RECEIPT_SHA256", "darwin-arm64-receipt-sha256"),
                              ("candidates-win32-bundle", "RECEIPT_URL", "win32-bundle-receipt-url"),
                              ("candidates-win32-bundle", "RECEIPT_SHA256", "win32-bundle-receipt-sha256")):
        receipt_job = {"candidates-darwin-arm64": "transitions-darwin-arm64",
                       "candidates-win32-bundle": "transitions-win32"}[call]
        # A retry that reuses the build reads the receipt admission verified on R2 (resume.py).
        expected = "${{ needs." + call + ".outputs." + output + " || needs.admit.outputs." + output + " }}"
        assert jobs[receipt_job]["steps"][-1]["env"][key] == expected
    for name in ("docker", "nix"):
        assert jobs[name]["with"]["version"] == "${{ needs.admit.outputs.version }}"
    assert "version" not in jobs["pm-bundle"]["with"]
    assert "release-epoch" not in jobs["docker"]["with"]
    assert "release-epoch" not in jobs["nix"]["with"]
    assert "release-epoch" not in jobs["pm-bundle"]["with"]
    assert "release-epoch" not in jobs["publish-docker"]["with"]
    complete = jobs["complete"]["steps"]
    # A6: the green workflow validates the accepted candidate archive; the
    # final tag and the retarget move to the publication pass.
    validation = next(i for i, step in enumerate(complete)
                      if step.get("name", "").startswith("Validate the accepted candidate archive"))
    assert "DOCKER_MANIFEST_DIGEST" not in complete[validation]["env"]
    assert "RELEASE_ID" not in complete[validation]["env"]
    # B4: complete and the render read the manifest that stable-release.yml's
    # candidate-manifest job wrote.
    assert complete[validation]["env"]["CANDIDATE_MANIFEST_SHA256"] == \
        "${{ needs.candidate-manifest.outputs.manifest-sha256 }}"
    assert jobs["publish-bundles"]["with"]["manifest-sha256"] == \
        "${{ needs.candidate-manifest.outputs.manifest-sha256 }}"
    render = next(i for i, step in enumerate(complete) if step.get("name", "").startswith("Render the admitted"))
    reconcile = next(i for i, step in enumerate(complete) if step.get("name", "").startswith("Reconcile ordered"))
    assert validation < render < reconcile
    assert not any("Create the final tag" in step.get("name", "") for step in complete)


def test_docker_dev_stamp_checkout_has_release_history():
    build = workflow("docker.yml")["jobs"]["build"]
    checkout = next(step for step in build["steps"] if is_checkout(step))

    assert checkout["with"]["fetch-depth"] == "0"


def test_release_gates_extract_consumer_facing_versions():
    release_jobs = workflow("stable-release.yml")["jobs"]
    bootstrap = next(
        step["run"] for step in release_jobs["bootstrap-version"]["steps"]
        if step.get("name") == "Stamp and verify the Cargo and Tauri release identity"
    )
    assert "cargo metadata" in bootstrap
    assert "tauri.conf.json" in bootstrap
    assert "uv build --wheel --sdist" not in bootstrap

    docker = workflow("docker.yml")["jobs"]
    image_check = next(
        step["run"] for step in docker["build"]["steps"]
        if step.get("name") == "Verify release image identity"
    )
    # baseVersion is the stable core: a canary's +canary.<stamp> lives only in displayVersion.
    assert '["baseVersion"]' in image_check and '"${RELEASE_VERSION%%+*}"' in image_check

    nix = workflow("nix.yml")["jobs"]
    nix_check = next(
        step["run"] for step in nix["flake-check"]["steps"]
        if step.get("name") == "Verify release package runtime identity"
    )
    assert '"$package/bin/hermes" --version' in nix_check
    assert "actual != expected" in nix_check
    # A path: flake has no git metadata; without ?rev= the stamp has no commit
    # and the packaged CLI reports "unknown".
    assert 'release-source?rev=$CANDIDATE_COMMIT' in nix_check
    flake_check = next(step["run"] for step in nix["flake-check"]["steps"] if step.get("name") == "nix flake check")
    assert "release-source?rev={1}" in flake_check and "env.CANDIDATE_COMMIT" in flake_check


def test_versioned_docker_images_belong_to_one_attempt():
    # The final vX.Y.Z does not exist until publish; a second attempt pushing
    # under it collides with the first attempt's immutable manifest list.
    jobs = workflow("stable-release.yml")["jobs"]
    for name in ("docker", "publish-docker"):
        assert jobs[name]["with"]["tag"] == "${{ needs.admit.outputs.claim-tag }}"


def test_packaged_stamp_writers_receive_versions_without_rewriting_python_metadata():
    docker_steps = workflow("docker.yml")["jobs"]["build"]["steps"]
    assert not any(step.get("name") == "Stamp release build context" for step in docker_steps)
    write = next(step["run"] for step in docker_steps if step.get("name") == "Write install stamp")
    assert "--base-version" in write and "--display-version" in write

    nix_steps = workflow("nix.yml")["jobs"]["flake-check"]["steps"]
    prepare = next(step["run"] for step in nix_steps if step.get("name") == "Prepare isolated release source")
    assert "scripts/releases/stamping.py" in prepare


def test_publication_reconciler_has_every_recovery_trigger_and_shared_lock():
    stable = workflow("stable-release.yml")
    publication = workflow("stable-release-publication.yml")

    assert publication["concurrency"]["cancel-in-progress"] == "false"
    # A stable run shares the reconciler's lock; a canary run of the same workflow never does.
    group = stable["concurrency"]["group"]
    assert stable["concurrency"]["cancel-in-progress"] == "false"
    assert evaluate(group, {"tag": "rc.1-v1.2.3"}, {}) == "stable-release"
    assert evaluate(group, {"tag": "canary.20261021T064100Z-v1.2.3"}, {}) == "canary-release-pipeline"
    assert {"workflow_dispatch", "workflow_run"} <= set(publication["on"])
    assert publication["on"]["workflow_run"] == {
        "workflows": ["Stable Release"], "types": ["completed"],
    }
    reconcile = publication["jobs"]["reconcile"]
    assert reconcile["environment"] == "release-signing"
    assert publication["permissions"] == {"contents": "write", "actions": "write"}
    # Reconcile after a dispatched run of this repository that did not succeed;
    # a manual dispatch of the reconciler always runs.
    def run_of(**overrides):
        workflow_run = {"conclusion": "failure", "event": "workflow_dispatch",
                        "head_repository": {"full_name": "o/r"}, **overrides}
        return {"event_name": "workflow_run", "repository": "o/r", "run_id": "424242",
                "event": {"workflow_run": workflow_run}}

    from tests.ci import _gha_expr as gha

    pub_group = publication["concurrency"]["group"]
    assert gha.render(pub_group, {"github": {"event_name": "workflow_dispatch", "run_id": "1"}}) == "stable-release"
    assert gha.render(pub_group, {"github": run_of(display_title="Stable release rc.1-v1.2.3")}) == "stable-release"
    # Canary completions (green or red) and skipped workflow_runs must never enter the
    # shared stable-release group where they could cancel a pending stable run or rerun.
    for skipped in (
        {"display_title": "Canary release canary.20261021T064100Z-v1.2.3", "conclusion": "success"},
        {"display_title": "Canary release canary.20261021T064100Z-v1.2.3", "conclusion": "failure"},
        {"display_title": "Stable release rc.1-v1.2.3", "conclusion": "success"},
        {"display_title": "Stable release rc.1-v1.2.3", "event": "push"},
        {"display_title": "Stable release rc.1-v1.2.3", "head_repository": {"full_name": "fork/r"}},
    ):
        assert gha.render(pub_group, {"github": run_of(**skipped)}) == "424242", skipped

    assert gate(reconcile["if"], {}, {}, github=run_of())
    assert gate(reconcile["if"], {}, {}, github={"event_name": "workflow_dispatch"})
    for refused in ({"conclusion": "success"}, {"event": "push"}, {"head_repository": {"full_name": "fork/r"}},
                    # A red canary is a Stable Release run too; it must never be reconciled or rerun.
                    {"display_title": "Canary release canary.20261021T064100Z-v1.2.3"}):
        assert not gate(reconcile["if"], {}, {}, github=run_of(**refused)), refused
    assert gate(reconcile["if"], {}, {}, github=run_of(display_title="Stable release rc.1-v1.2.3"))
    checkout = reconcile["steps"][0]
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    assert checkout["with"]["persist-credentials"] == "false"
    assert not any(step.get("run", "").startswith("sleep ") for step in reconcile["steps"])


def test_both_stable_publishers_request_catch_up_only_on_the_sequencer_signal():
    controller = workflow("stable-release.yml")
    dispatch = controller["jobs"]["canary-catch-up"]
    reconcile = workflow("stable-release-publication.yml")["jobs"]["reconcile"]
    follow_up = next(step for step in reconcile["steps"] if "canary-release.yml" in step.get("run", ""))
    for requested in (True, False):
        steps = {"sequencer": {"outputs": {"check-canary": "true"} if requested else {}}}
        output = controller["jobs"]["complete"]["outputs"]["check-canary"]
        needs = {
            "complete": {"result": "success", "outputs": {"check-canary": evaluate(output, {}, {}, steps=steps)}},
            "admit": {"result": "success", "outputs": {"policy": "stable"}},
        }
        assert gate(dispatch["if"], {}, needs) == requested
        assert gate(follow_up["if"], {}, {}, steps=steps) == requested
        assert not gate(dispatch["if"], {}, needs, cancelled=True)
        for policy in ("canary", "commit"):
            needs["admit"]["outputs"]["policy"] = policy
            assert not gate(dispatch["if"], {}, needs)
    for step in (dispatch["steps"][0], follow_up):
        assert "-f catch_up=true" in step["run"] and "-f require_green=false" in step["run"]
        assert step["continue-on-error"] == "true"

    tag = workflow("canary-release.yml")["jobs"]["tag"]
    pipeline = evaluate(controller["concurrency"]["group"], {"tag": "canary.20261021T064100Z-v1.2.3"}, {})
    assert tag["concurrency"]["group"] == pipeline
    assert tag["concurrency"]["queue"] == "max"


def test_docker_recovery_refuses_to_replace_a_divergent_version_tag(tmp_path):
    publish = workflow("docker.yml")["jobs"]["release-publish-manifest"]
    step = next(item for item in publish["steps"] if item.get("name") == "Create both immutable versioned manifest lists")
    digest_dir = tmp_path / "digests"
    digest_dir.mkdir()
    for variant in ("slim", "desktop"):
        for arch, digest in (("amd64", "a" * 64), ("arm64", "b" * 64)):
            artifact = digest_dir / f"docker-publish-digest-{variant}-{arch}-0.21.5"
            artifact.mkdir()
            (artifact / f"{arch}.digest").write_text(f"sha256:{digest}\n", encoding="utf-8")

    marker = tmp_path / "create-called"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    # The fake runs under this interpreter: a ``python3`` shebang finds no interpreter (or the
    # Store stub) on Windows. Paths reach bash in POSIX form; it eats backslashes.
    fake = bindir / "docker.py"
    fake.write_text(
        "import json, os, pathlib, sys\n"
        "if 'create' in sys.argv:\n"
        "    pathlib.Path(os.environ['CREATE_MARKER']).write_text('called')\n"
        "    raise SystemExit(0)\n"
        "print(json.dumps({'manifests': [{'digest': 'sha256:' + 'c' * 64}]}))\n",
        encoding="utf-8",
    )
    docker = bindir / "docker"
    docker.write_text(f'#!/bin/sh\nexec "{Path(sys.executable).as_posix()}" "{fake.as_posix()}" "$@"\n',
                      encoding="utf-8", newline="\n")
    docker.chmod(0o755)
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c",
         # Relative to cwd: the step's ``cd /tmp/digests`` is unquoted, so an absolute temp path
         # with a space (a Windows profile like C:/Users/Jane Doe) would split.
         step["run"].replace("/tmp/digests", "digests")], cwd=tmp_path,
        env={**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
             "IMAGE_NAME": "owner/repo", "RELEASE_TAG": "0.21.5",
             "CREATE_MARKER": str(marker)},
        capture_output=True, text=True, encoding="utf-8",
        check=False,
    )
    assert result.returncode != 0
    assert "versioned Docker manifest differs" in result.stderr
    assert not marker.exists()


def test_every_run_step_receives_the_variables_it_reads():
    """A run step reading $VAR it was never given gets an empty string: rc.14-v0.21.7 passed
    every build and gate, then 'complete' died rendering the builds table without
    CLOUDFLARE_R2_PUBLIC_URL or RELEASE_CLAIM_TAG."""
    import re

    runner = {"GITHUB_REPOSITORY", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "GITHUB_ENV", "GITHUB_SHA",
              "GITHUB_RUN_ID", "GITHUB_WORKSPACE", "RUNNER_TEMP", "HOME", "PATH"}
    for name, job in workflow("stable-release.yml")["jobs"].items():
        given = set(job.get("env") or {})
        for step in job.get("steps", []):
            used = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]+)", step.get("run", ""))) - runner
            missing = used - given - set(step.get("env") or {})
            assert not missing, f"{name} / {step.get('name') or step['run'][:40]}: {sorted(missing)}"


def test_the_builds_table_render_cannot_block_the_release_and_has_its_r2_inputs():
    """The table is presentation: it never fails 'Stable release is green', and it gets the
    R2 credentials its listing and page writes need."""
    step = next(step for step in workflow("stable-release.yml")["jobs"]["complete"]["steps"]
                if step.get("name") == "Render the admitted candidate smoke results")
    assert str(step.get("continue-on-error")).lower() == "true"  # base YAML loader: a string
    assert {"CLOUDFLARE_R2_ACCOUNT_ID", "CLOUDFLARE_R2_ACCESS_KEY_ID", "CLOUDFLARE_R2_SECRET_ACCESS_KEY",
            "CLOUDFLARE_R2_BUCKET", "CLOUDFLARE_R2_PUBLIC_URL", "RELEASE_CLAIM_TAG"} <= set(step["env"])


@pytest.mark.parametrize("arch", ["arm64"])
def test_macos_smoke_runs_without_a_receipt_outside_the_candidate_phase(arch):
    """Only a candidate stages a receipt; a canary's skipped stage-receipt must not skip the smoke,
    or its publish gate (which needs every job to succeed) fails on every canary."""
    smoke = workflow("desktop-bundled-release.yml")["jobs"][f"smoke-darwin-{arch}"]["if"]
    base = {"validate": {"result": "success", "outputs": {"sha": "a" * 40, f"darwin-{arch}": "true"}},
            f"build-darwin-{arch}": {"result": "success"}}
    inputs = {"release-phase": "", "upload_release": True, "skip-tests": False}
    skipped = {**base, f"stage-receipt-darwin-{arch}": {"result": "skipped"}}
    staged = {**base, f"stage-receipt-darwin-{arch}": {"result": "success"}}
    assert gate(smoke, inputs, skipped)
    assert not gate(smoke, {**inputs, "release-phase": "candidate"}, skipped)
    assert gate(smoke, {**inputs, "release-phase": "candidate"}, staged)


def test_docker_alias_steps_use_docker_driver_buildx_not_blacksmith_builder():
    """Docker Hub imagetools steps must use docker/setup-buildx-action with driver: docker:
    useblacksmith/setup-docker-builder breaks Docker Hub manifest list commits (and a commit SHA
    in buildx-version 404s its release download on every run)."""
    alias_steps = [
        ("stable-release.yml", step)
        for step in workflow("stable-release.yml")["jobs"]["complete"]["steps"]
        if "Buildx" in step.get("name", "")
    ] + [
        ("stable-release-publication.yml", step)
        for step in workflow("stable-release-publication.yml")["jobs"]["reconcile"]["steps"]
        if "Buildx" in step.get("name", "")
    ]
    assert len(alias_steps) == 3
    for wf, step in alias_steps:
        uses = step.get("uses", "")
        assert uses.startswith("docker/setup-buildx-action@"), f"{wf}: {step.get('name')} uses {uses}"
        assert (step.get("with") or {}).get("driver") == "docker", f"{wf}: {step.get('name')} missing driver: docker"
        assert "buildx-version" not in (step.get("with") or {}), f"{wf}: {step.get('name')} sets buildx-version"
    canary_promote = next(
        step for step in workflow("stable-release.yml")["jobs"]["complete"]["steps"]
        if step.get("name") == "Point the canary Docker aliases at this canary"
    )
    assert "--repository" in canary_promote["run"] and "--public-base" in canary_promote["run"]
    assert "CLOUDFLARE_R2_PUBLIC_URL" in canary_promote["env"]


def test_sandbox_image_ignores_canary_completions_of_stable_release():
    """Canaries run Stable Release too; sandbox-image.yml must only rebuild on green stable runs,
    never on Canary release completions (whose merge step would reject the canary title anyway)."""
    build_if = workflow("sandbox-image.yml")["jobs"]["build"]["if"]
    base = {
        "event_name": "workflow_run",
        "repository": "NousResearch/hermes-agent",
        "event": {
            "workflow_run": {
                "conclusion": "success",
                "head_repository": {"full_name": "NousResearch/hermes-agent"},
                "display_title": "Stable release rc.1-v0.23.3",
            }
        },
    }
    assert gate(build_if, {}, {}, github=base)
    canary_run = {
        **base,
        "event": {
            "workflow_run": {
                **base["event"]["workflow_run"],
                "display_title": "Canary release canary.20261120T064100Z-v0.23.3",
            }
        },
    }
    assert not gate(build_if, {}, {}, github=canary_run)


def test_only_test_jobs_that_nothing_but_the_gates_consumes_are_waivable():
    """``release.py waive`` excuses a red only where no build, staging or publication job needs it."""
    from scripts.releases import waiver

    jobs = workflow("stable-release.yml")["jobs"]
    gates = {name for name, job in jobs.items() if job.get("name") in waiver.GATES}
    assert len(gates) == len(waiver.GATES)
    for job_id, shown in waiver.WAIVABLE.items():
        # GitHub prefixes a caller's jobs with its name, or its id when it has none.
        assert jobs[job_id].get("name", job_id) == shown.name, job_id
        assert lane_set.JOB_LANES[job_id] & lane_set._TEST_LANES, job_id
        dependents = {name for name in jobs if job_id in direct_needs(jobs, name)}
        # windows-packaged-wait only reads the legs' annotations, and runs always(): it turns a leg
        # whose wait for NEW ran out into a blocking red, never consumes what a leg produced.
        assert dependents <= gates | {"track-canary-red", "windows-packaged-wait"}, (job_id, dependents - gates)



def test_every_release_gate_step_has_the_yaml_reader_a_waiver_needs():
    """A gate reads waivers against the workflow graph (YAML); the release interpreter is bare."""
    steps = [step.get("run", "") for job in workflow("stable-release.yml")["jobs"].values()
             for step in job.get("steps", [])]
    gates = [run for run in steps if "-m scripts.releases.stable gate" in run]
    assert len(gates) >= 3
    assert all("scripts.ci.python_packages ruamel.yaml==" in run for run in gates), gates


def test_cdn_purge_follows_every_r2_writer_and_never_reddens_the_release():
    """purge-cdn waits for all publication, runs for stable and canary only once something was
    published, and cannot fail the run the sequencer reads the conclusion of."""
    jobs = workflow("stable-release.yml")["jobs"]
    purge = jobs["purge-cdn"]
    assert {"publish-bundles", "publish-canary", "publish-linux-updater", "stage-linux-evidence",
            "publication", "complete"} <= set(direct_needs(jobs, "purge-cdn"))
    assert {"publish-docker", "candidate-manifest"} <= ancestors(jobs, "purge-cdn")
    assert str(purge.get("continue-on-error")).lower() == "true"
    for gated in ("acceptance", "publication", "complete", "track-canary-red"):
        assert "purge-cdn" not in ancestors(jobs, gated), gated

    def needs(policy, bundles="skipped", canary="skipped", admit="success", complete="failure",
              publication="failure"):
        return {"admit": {"result": admit, "outputs": {"policy": policy}},
                "publish-bundles": {"result": bundles}, "publish-canary": {"result": canary},
                "publish-linux-updater": {"result": "skipped"},
                "stage-linux-evidence": {"result": "skipped"}, "complete": {"result": complete},
                "publication": {"result": publication}}

    assert gate(purge["if"], {}, needs("stable", bundles="success"))
    assert gate(purge["if"], {}, needs("canary", canary="success"))
    # A publication that half-ran may have overwritten objects, so a red one still purges.
    assert gate(purge["if"], {}, needs("canary", canary="failure"))
    assert gate(purge["if"], {}, needs("stable", bundles="failure"))
    # A Docker-only stable run publishes no bundles, but its green sequencer pass can finish an
    # older release or repair Linux feeds.
    assert gate(purge["if"], {}, needs("stable", complete="success"))
    # A green publication gate lets complete's sequencer pass run, and a pass that fails after
    # moving heads or repairing feeds on every attempt still wrote objects.
    assert gate(purge["if"], {}, needs("stable", publication="success"))
    assert not gate(purge["if"], {}, needs("canary", publication="success"))
    # A canary publishes only through publish-canary; a held-back one wrote nothing public.
    assert not gate(purge["if"], {}, needs("canary", complete="success"))
    assert not gate(purge["if"], {}, needs("canary", bundles="success"))
    # Nothing published (tests red, or the other policy's job), a commit build, a failed admit.
    assert not gate(purge["if"], {}, needs("stable"))
    assert not gate(purge["if"], {}, needs("commit", complete="success"))
    assert not gate(purge["if"], {}, needs("commit", bundles="success"))
    assert not gate(purge["if"], {}, needs("stable", bundles="success", admit="failure"))
    assert not gate(purge["if"], {}, needs("stable", bundles="success"), cancelled=True)
    env = purge["env"]
    assert {"CDN77_API_TOKEN", "CDN77_CDN_ID", "CLOUDFLARE_R2_ACCOUNT_ID", "CLOUDFLARE_R2_ACCESS_KEY_ID",
            "CLOUDFLARE_R2_SECRET_ACCESS_KEY", "CLOUDFLARE_R2_BUCKET", "CLOUDFLARE_R2_PUBLIC_URL",
            "GH_TOKEN"} <= set(env)
    steps = [step for step in purge["steps"] if "-m scripts.releases.cdn77 purge" in step.get("run", "")]
    assert len(steps) == 1
    # The job still LISTS as failed under job-level continue-on-error alone, and the waived
    # release check and the canary red tracker read that listing.
    assert str(steps[0].get("continue-on-error")).lower() == "true"


def test_reconciler_purges_after_a_failed_sequencer_pass_but_not_one_that_never_ran():
    """A failed pass may already have replaced feeds and heads; a skipped one wrote nothing."""
    steps = workflow("stable-release-publication.yml")["jobs"]["reconcile"]["steps"]
    names = [step.get("name", "") for step in steps]
    sequencer = steps[names.index("Reconcile stable drafts and protected heads")]
    purge = steps[names.index("Purge the CDN77 cache of every R2 object this run wrote")]
    assert names.index(purge["name"]) > names.index(sequencer["name"])
    assert str(purge.get("continue-on-error")).lower() == "true"
    assert sequencer["id"] == "sequencer"

    def runs(conclusion, **state):
        return gate(purge["if"], {}, {}, steps={sequencer["id"]: {"conclusion": conclusion}}, **state)

    assert runs("success")
    assert runs("failure", failed=True)
    assert not runs("skipped", failed=True)
    assert not runs("failure", cancelled=True)


def test_extracted_release_workflows_enforce_candidate_admission_and_preserve_contracts():
    """Guard workflow security and backward-compat contracts across extracted release workflows."""
    win_bundle = workflow("desktop-release-win32-bundle.yml")
    bundle_inputs = win_bundle["on"]["workflow_call"]["inputs"]
    assert not [k for k in bundle_inputs if k.startswith("prevalidated-")]
    admission_step = next(s for s in win_bundle["jobs"]["validate"]["steps"] if s.get("id") == "admission")
    assert "scripts.releases.stable verify" in admission_step["run"]
    assert 'RELEASE_PHASE" != "candidate"' in admission_step["run"]

    # Base permissions are preserved across extracted candidate/publish calls.
    expected_perms = {"contents": "write", "actions": "read", "packages": "write", "id-token": "write"}
    stable_jobs = workflow("stable-release.yml")["jobs"]
    for name in ("candidates-win32-bundle", "candidates-linux-x64", "candidates-linux-arm64", "publish-bundles"):
        assert stable_jobs[name]["permissions"] == expected_perms, name
    for wf_name in ("desktop-release-win32-bundle.yml", "desktop-release-linux.yml", "desktop-release-publish.yml"):
        assert workflow(wf_name)["permissions"] == expected_perms, wf_name

    # desktop-bundled-release.yml: skip-archive-inputs defaults false (and empty on workflow_dispatch
    # still runs archive_inputs), and skip-smoke suppresses nested smokes without skipping contract tests.
    bundled = workflow("desktop-bundled-release.yml")
    validate_steps = bundled["jobs"]["validate"]["steps"]
    archive_step = next(s for s in validate_steps if s.get("name") == "Archive every pinned input")
    assert gate(archive_step["if"], {"skip-archive-inputs": "", "disposable_run": "", "disposable_channel": "", "release-phase": ""}, {}, job_if=False)
    assert not gate(archive_step["if"], {"skip-archive-inputs": True, "disposable_run": "", "disposable_channel": "", "release-phase": "candidate"}, {}, job_if=False)
    win_steps = bundled["jobs"]["build-win32-x64-release"]["steps"]
    sig_test = next(s for s in win_steps if s.get("name") == "Verify native signature cache contracts")
    assert "skip-smoke" not in str(sig_test.get("if", ""))
    assert gate(sig_test["if"], {"skip-tests": False, "skip-smoke": True}, {}, job_if=False)
    for smoke_name in ("smoke-darwin-arm64", "smoke-win32-x64", "smoke-win32-arm64"):
        assert "inputs.skip-smoke != true" in bundled["jobs"][smoke_name]["if"]
