"""A red TEST leg never blocks a stable release; a red build, signature, stage or smoke does.

The gates auto-waive a red test caller whose every red is an executed test leg (or an
aggregator of them) from the run's own job listing, and ``release.py publish`` must accept
those legs explicitly. ``release.py waive`` still records an admin's waiver as a permanent
annotated tag; a leg it names needs no acceptance at publish. Builds, signing, staging,
Docker and publication jobs, planners, and jobs that are green or absent are never waived.
"""
import json
import re

import pytest

from scripts.releases import lanes as lane_set, stable, waiver, workflow_jobs
from scripts.releases.versioning import tag_record
from tests.scripts.test_release_entrypoint import _claim, git, source as source  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import

LEG = "Install and update E2E / windows: installer-script -> hermes-update (v0.22.0 -> HEAD) / e2e"
GATE = "Install and update E2E / Source matrix gate"
# The live-system guard refuses a child argv holding the word "update" (as the install-e2e
# caller's name does), so the git-backed waive test waives a CI job instead.
CI_JOB = "Full CI pipeline / Python tests / Run tests (1/6)"
REQUIRED = ["admit", "ci", "install-e2e", "candidates-win32-x64"]
COMMIT = "c" * 40
RUN_ID = 777


def _waiver(**overrides) -> dict:
    return {"schema": 1, "version": "0.22.1", "attempt": 1, "attemptRef": "rc.1-v0.22.1", "runId": RUN_ID,
            "runAttempt": 1, "jobs": {"install-e2e": [LEG]}, "reason": "runner disk blip", "waivedBy": "maint",
            **overrides}


def _github(waivers: list[dict], *, commit: str = COMMIT, failed: tuple[str, ...] = (LEG,),
            steps: dict[str, list[dict]] | None = None):
    """``gh api`` answering the git refs API for the claim's waiver tags, and the run's jobs
    (``steps``: a job's step results, as the real listing carries them)."""
    def run(argv):
        assert argv[:2] == ["gh", "api"], argv
        if argv[2] == "--paginate" and f"/actions/runs/{RUN_ID}/jobs" in argv[3]:
            # A leg per OS passed beside them: auto-waive never empties a platform's update coverage.
            return "".join(json.dumps({"name": name, "conclusion": "failure" if name in failed else "success",
                                       **({"steps": (steps or {})[name]} if name in (steps or {}) else {})}) + "\n"
                           for name in dict.fromkeys((*failed, *_source_legs(""))))
        if "/git/matching-refs/tags/waived-rc.1-v0.22.1-" in argv[2]:
            return json.dumps([{"ref": f"refs/tags/waived-rc.1-v0.22.1-{n}",
                                "object": {"type": "tag", "sha": f"{n}" * 40}} for n in range(1, len(waivers) + 1)])
        index = int(argv[2].rsplit("/", 1)[1][0])
        return json.dumps({"tag": f"waived-rc.1-v0.22.1-{index}", "object": {"type": "commit", "sha": commit},
                           "message": json.dumps(waivers[index - 1]) + "\n"})
    return run


def _gate(tmp_path, results: dict, waivers: list[dict] | None, *, commit: str = COMMIT,
          failed: tuple[str, ...] = (LEG,), steps: dict[str, list[dict]] | None = None):
    """The gate over REQUIRED; ``waivers`` None means the workflow names no claim."""
    needs = {name: {"result": results.get(name, "success")} for name in REQUIRED}
    env = {"RELEASE_NEEDS": json.dumps(needs), "LANES": json.dumps(lane_set.flags(lane_set.DEFAULT)),
           "POLICY": "stable", "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
           "GITHUB_REPOSITORY": "example/hermes-agent", "GITHUB_RUN_ID": str(RUN_ID), "RELEASE_COMMIT": COMMIT,
           **({"RELEASE_CLAIM_TAG": "rc.1-v0.22.1"} if waivers is not None else {})}

    def no_lookup(argv):
        raise AssertionError(f"the gate looked up waivers it had no reason to read: {argv}")

    stable.gate(REQUIRED, env, run=no_lookup if waivers is None else _github(waivers, commit=commit, failed=failed,
                                                                             steps=steps))


def test_a_red_test_leg_is_auto_waived_and_a_red_build_still_blocks(tmp_path):
    # No claim to read the run against (not a stable claim's gate): the red blocks as before.
    with pytest.raises(ValueError, match="install-e2e=failure"):
        _gate(tmp_path, {"install-e2e": "failure"}, None)
    # A red test leg is auto-waived from the run's own listing: no tag, no rerun, no wait.
    _gate(tmp_path, {"install-e2e": "failure"}, [])
    assert "install-e2e: failure AUTO-WAIVED (1 failed test leg" in (tmp_path / "summary.md").read_text()
    # A manual waiver of this run still reads as passed, whether its rerun failed again or passed.
    _gate(tmp_path, {"install-e2e": "failure"}, [_waiver()])
    _gate(tmp_path, {"install-e2e": "success"}, [_waiver()])
    assert "WAIVED install-e2e: failure waived" in (tmp_path / "summary.md").read_text()
    # Two red test callers: both auto-waived, each from its own failed legs.
    _gate(tmp_path, {"install-e2e": "failure", "ci": "failure"}, [], failed=(LEG, CI_JOB))
    # A red caller whose listing shows no red under it is not explained, so it blocks.
    with pytest.raises(ValueError, match="ci=failure"):
        _gate(tmp_path, {"install-e2e": "failure", "ci": "failure"}, [])
    # A build is never waived.
    with pytest.raises(ValueError, match="candidates-win32-x64=failure"):
        _gate(tmp_path, {"install-e2e": "failure", "candidates-win32-x64": "failure"}, [_waiver()])
    # A rerun turned a sibling leg red: it is auto-waived too, and listed.
    sibling = "Install and update E2E / linux: installer-script -> hermes-update (v0.22.0 -> HEAD) / install & update"
    _gate(tmp_path, {"install-e2e": "failure"}, [_waiver()], failed=(LEG, sibling))
    assert sibling in (tmp_path / "summary.md").read_text()
    # A waiver tag that is not on the claim's commit is refused, not trusted.
    with pytest.raises(ValueError, match="does not point at"):
        _gate(tmp_path, {"install-e2e": "failure"}, [_waiver()], commit="d" * 40)


def _leg_steps(failed: str) -> list[dict]:
    """A test leg's step results with ``failed`` as its red step: every step after it skipped."""
    names = ["Set up job", "Checkout code", "Set up locked Python and test dependencies", "Run tests", "Complete job"]
    at = names.index(failed)
    return [{"name": name, "conclusion": "success" if index < at or name == "Complete job"
             else "failure" if index == at else "skipped"} for index, name in enumerate(names)]


@pytest.mark.parametrize("setup", ["Checkout code", "Set up locked Python and test dependencies"])
def test_a_leg_whose_setup_step_failed_never_ran_its_tests_so_only_a_person_can_waive_it(tmp_path, setup):
    summary = tmp_path / "summary.md"
    # Setup failed and the test step was skipped: no test ran, so nothing auto-waives it.
    with pytest.raises(ValueError, match="install-e2e=failure"):
        _gate(tmp_path, {"install-e2e": "failure"}, [], steps={LEG: _leg_steps(setup)})
    assert f"NOT auto-waived, a setup step failed, so these legs never ran their tests: {LEG}" in summary.read_text()
    # The same leg whose test step ran and failed is an executed test red: auto-waived as before.
    _gate(tmp_path, {"install-e2e": "failure"}, [], steps={LEG: _leg_steps("Run tests")})
    assert "install-e2e: failure AUTO-WAIVED (1 failed test leg" in summary.read_text()
    # A person who read the red may still waive the setup-failed leg by name.
    _gate(tmp_path, {"install-e2e": "failure"}, [_waiver()], steps={LEG: _leg_steps(setup)})
    assert "WAIVED install-e2e: failure waived" in summary.read_text()


def _source_legs(result: str) -> dict[str, str]:
    """One source leg per OS besides LEG, each concluded ``result``."""
    return {f"Install and update E2E / {os_name}: installer-script -> installer-script (v0.22.0 -> HEAD) / {job}": result
            for os_name, job in (("linux", "install & update"), ("macos", "install & update"), ("windows", "e2e"))}


def test_waive_refuses_a_build_job_and_a_green_or_absent_job():
    jobs = [{"name": LEG, "conclusion": "failure"},
            {"name": "Install and update E2E / linux: installer-script -> hermes-update (v0.22.0 -> HEAD) / install & update",
             "conclusion": "failure"},
            {"name": CI_JOB, "conclusion": "success"},
            {"name": "Build signed release candidates (win32-x64) / bundled win32-x64 (sign)", "conclusion": "failure"},
            {"name": "All release acceptance checks pass", "conclusion": "failure"}]
    with pytest.raises(ValueError, match="not a test leg"):
        waiver.plan(jobs, ["Build signed release candidates (win32-x64) / bundled win32-x64 (sign)"])
    with pytest.raises(ValueError, match="not a test leg"):
        waiver.plan(jobs, ["All release acceptance checks pass"])
    with pytest.raises(ValueError, match="is success"):
        waiver.plan(jobs, [CI_JOB])
    with pytest.raises(ValueError, match="no job named"):
        waiver.plan(jobs, ["Install and update E2E / windows: nothing"])
    # Every red leg of a waived caller must be named, so its rerun cannot hide a red nobody read.
    with pytest.raises(ValueError, match="other failed legs"):
        waiver.plan(jobs, [LEG])


def _inspect_for(run_status: str, jobs: list[dict]):
    calls = []

    def inspect(command):
        calls.append(command)
        if command[:3] == ["gh", "run", "list"]:
            return json.dumps([{"databaseId": RUN_ID, "url": "https://example.test/runs/777", "headBranch": "main", "event": "workflow_dispatch",
                                "headSha": "0" * 40, "displayTitle": "Stable release rc.1-v0.22.1",
                                "status": run_status}])
        if command[:3] == ["gh", "api", "user"]:
            return "maint\n"
        if command[:4] == ["gh", "api", "--paginate", "--slurp"]:
            return json.dumps([{"jobs": jobs}])
        if command[:2] == ["gh", "api"] and command[2].endswith(f"/runs/{RUN_ID}"):
            return json.dumps({"id": RUN_ID, "run_attempt": 3, "conclusion": "failure",
                               "html_url": "https://example.test/runs/777"})
        raise AssertionError(command)
    return inspect, calls


def test_waive_records_the_waiver_on_the_finished_attempt_then_reruns_its_failed_jobs(source):
    from scripts.releases.entrypoint import ReleaseRefused, waive

    commit = git(source, "rev-parse", "HEAD")
    _claim(source, "0.22.1", commit)
    jobs = [{"name": CI_JOB, "conclusion": "failure"}, {"name": "Stable release is green", "conclusion": "failure"}]
    executed = []
    arguments = {"repo": source, "remote": "origin", "repository": "example/hermes-agent",
                 "execute": executed.append}
    running, _calls = _inspect_for("in_progress", jobs)
    with pytest.raises(ReleaseRefused, match="waive only after it has finished"):
        waive("0.22.1", [CI_JOB], "runner disk blip", inspect=running, **arguments)
    finished, _calls = _inspect_for("completed", jobs)
    with pytest.raises(ReleaseRefused, match="not a test leg"):
        waive("0.22.1", ["Stable release is green"], "x", inspect=finished, **arguments)
    assert executed == [] and "waived-" not in git(source, "ls-remote", "origin", "refs/tags/*")

    result = waive("0.22.1", [CI_JOB], "runner disk blip", inspect=finished, **arguments)

    assert result["waiver"] == "waived-rc.1-v0.22.1-1"
    assert git(source, "rev-parse", "waived-rc.1-v0.22.1-1^{commit}") == commit
    record = tag_record(git(source, "tag", "-l", "waived-rc.1-v0.22.1-1", "--format=%(contents)"))
    assert record == {**_waiver(jobs={"ci": [CI_JOB]}), "runAttempt": 3}
    assert "refs/tags/waived-rc.1-v0.22.1-1" in git(source, "ls-remote", "origin", "refs/tags/*")
    assert executed == [["gh", "run", "rerun", str(RUN_ID), "--failed", "--repo", "example/hermes-agent"]]
    # A second waiver is a new record, never a rewrite of the first.
    assert waive("0.22.1", [CI_JOB], "again", inspect=finished, **arguments)["waiver"] == "waived-rc.1-v0.22.1-2"


def test_the_published_notes_end_with_each_waived_job_once(tmp_path):
    body = {"id": 42, "tag_name": "rc.1-v0.22.1", "draft": True, "prerelease": False, "body": "## Notes"}

    def run(argv):
        if argv[:3] == ["gh", "api", "--method"]:
            body.update({key: value for key, _, value in (field.partition("=") for field in argv[6::2])
                         if key in {"tag_name", "body"}})
            return "{}"
        return json.dumps(body)

    for _pass in range(2):  # a publication pass that is retried edits the same draft again
        stable.edit_draft_release("example/hermes-agent", 42, "v0.22.1", COMMIT, waivers=[_waiver()],
                                  auto_waived=[CI_JOB], run_url="https://example.test/runs/777", run=run)
    # Owner rule: the waiver note goes at the BOTTOM of the notes, never the top.
    assert body["body"] == ("## Notes\n\n"
                            f"> [!NOTE]\n> Published with waived test: `{LEG}` (runner disk blip, waived by @maint)\n"
                            f"> Published with auto-waived test: `{CI_JOB}` (failed in "
                            "[the release run](https://example.test/runs/777); accepted at publish)")


def test_publication_reads_the_attempts_waivers_and_skips_a_malformed_one():
    from scripts.releases.sequencer import discover
    from tests.scripts.test_release_sequencer import _claim_message, _discover_run

    tags = {"rc.1-v0.22.1": ("1" * 40, COMMIT, _claim_message("0.22.1", 1, COMMIT)),
            "waived-rc.1-v0.22.1-1": ("2" * 40, COMMIT, _waiver()),
            # A reconcile reads every attempt's tags forever, so junk must not crash it.
            "waived-rc.1-v0.22.1-2": ("3" * 40, COMMIT, {"reason": "no record"})}
    (record,) = discover("example/hermes-agent", _discover_run(tags))
    assert record["waivers"] == [_waiver()]
    # An attempt without waivers reads exactly as before.
    (plain,) = discover("example/hermes-agent", _discover_run({"rc.1-v0.22.1": tags["rc.1-v0.22.1"]}))
    assert plain["waivers"] == []


def test_a_waived_run_that_ends_red_is_green_for_publication_only_while_every_red_is_waived():
    from scripts.releases.sequencer import discover
    from tests.scripts.test_release_sequencer import _claim_message, _discover_run

    tags = {"rc.1-v0.22.1": ("1" * 40, COMMIT, _claim_message("0.22.1", 1, COMMIT)),
            "waived-rc.1-v0.22.1-1": ("2" * 40, COMMIT, _waiver())}
    draft = {"id": 9, "tag_name": "rc.1-v0.22.1", "draft": True, "prerelease": False}
    # The waived leg failed its rerun: the final gate passed, the workflow run still ended red,
    # on its last automatic attempt.
    red_run = {"id": RUN_ID, "run_attempt": 3, "status": "completed", "conclusion": "failure",
               "head_branch": "rc.1-v0.22.1", "head_sha": COMMIT}

    def state(jobs: dict) -> str:
        base = _discover_run(tags, releases=[draft], workflow_runs=[red_run])

        def run(argv):
            if argv[:3] == ["gh", "api", "--paginate"] and f"/actions/runs/{RUN_ID}/jobs" in argv[3]:
                return "".join(json.dumps({"name": name, "conclusion": result}) + "\n" for name, result in jobs.items())
            return base(argv)
        (record,) = discover("example/hermes-agent", run)
        return record["state"]

    green = {LEG: "failure", CI_JOB: "success", "All release acceptance checks pass": "success",
             "Stable release is green": "success"}
    assert state(green) == "green"
    # Another red test leg is auto-waived; a red build keeps it red, and so does a final
    # gate that did not pass.
    assert state({**green, CI_JOB: "failure"}) == "green"
    assert state({**green, "Build signed release candidates (win32-x64) / bundled win32-x64 (sign)": "failure"}) == "burned"
    assert state({**green, "Stable release is green": "failure"}) == "burned"


def test_a_red_best_effort_job_never_blocks_the_auto_waive_of_a_flaky_leg():
    # Prepare <os> leg inputs is continue-on-error: the legs need it but run whatever it did, so
    # its red hides no test. A network blip there plus one flaky leg stays auto-waivable.
    prepare = "Install and update E2E / Prepare macos leg inputs"
    jobs = {"Install and update E2E / Expand combinations": "success", prepare: "failure",
            GATE: "failure", LEG: "failure", **_source_legs("success")}
    excused, blocking = waiver.auto_waive(jobs)
    assert blocking == {} and excused["install-e2e"].legs == (LEG,)
    assert waiver.verdicts(jobs, [], RUN_ID)[prepare].verdict is waiver.Verdict.ADVISORY
    # Red on its own (every leg passed) it is no failed test either.
    assert waiver.failed_tests({prepare: "failure", LEG: None}) == []
    assert waiver.auto_waive({prepare: "failure", **_source_legs("success")}) == ({}, {})


def test_only_an_executed_leg_is_waivable_and_its_lanes_gate_is_excused_only_alongside_it():
    planner = "Install and update E2E / Expand combinations"
    needs = {"install-e2e": {"result": "failure"}}
    # The planner failed, so no OS leg ever ran and the source gate went red.
    never_ran = {planner: "failure", GATE: "failure", **_source_legs("skipped")}
    listing = [{"name": name, "conclusion": result} for name, result in never_ran.items()]
    for name in (planner, GATE):
        with pytest.raises(ValueError, match="not a test leg"):
            waiver.plan(listing, [name])
    forged = _waiver(jobs={"install-e2e": [planner, GATE]})
    with pytest.raises(ValueError, match="is invalid"):
        waiver.validate(forged, attempt_ref="rc.1-v0.22.1")
    excused, notes = waiver.apply(needs, [forged], RUN_ID, never_ran)
    assert excused["install-e2e"]["result"] == "failure", notes

    # One leg red and the gate red because of it, every OS still tested: naming the leg is enough.
    ran = {planner: "success", GATE: "failure", LEG: "failure", **_source_legs("success")}
    assert waiver.plan([{"name": name, "conclusion": result} for name, result in ran.items()], [LEG]) == {
        "install-e2e": [LEG]}
    excused, notes = waiver.apply(needs, [_waiver()], RUN_ID, ran)
    assert excused["install-e2e"]["result"] == "success", notes
    # The waived leg was the only Windows leg that ran: the gate's Windows coverage is gone.
    lone = {**ran, **{name: "skipped" for name in _source_legs("") if "/ windows:" in name}}
    excused, notes = waiver.apply(needs, [_waiver()], RUN_ID, lone)
    # Neither a manual waiver nor auto-waiving passes a red that leaves Windows untested.
    assert "NOT waived, no windows source leg passed" in notes[0], notes
    assert excused["install-e2e"]["result"] == "failure" and "NOT auto-waived, every windows leg failed" in notes[1]


def test_a_waived_red_caller_needs_a_listed_red_it_names(tmp_path):
    # The run's job listing shows no failed job: nothing proves the caller's red is the waived leg.
    with pytest.raises(ValueError, match="install-e2e=failure"):
        _gate(tmp_path, {"install-e2e": "failure"}, [_waiver()], failed=())
    assert "NOT waived, no failed job is listed under it" in (tmp_path / "summary.md").read_text()
    # Publication asks the same: a red run whose listing shows no red is not green.
    assert not waiver.waived_green({"Stable release is green": "success"}, [_waiver()], RUN_ID)
    assert not waiver.waived_green({}, [_waiver()], RUN_ID)


def _ran(caller: str) -> tuple[dict[str, tuple[str, dict, dict]], int]:
    """A run of ``caller`` in which every job ran: ``{name: (workflow, job, its jobs)}``.

    Each expression is filled with its job's id, as distinct matrix legs get distinct names;
    a call that ran is listed only as its jobs. Also counts the jobs another job waits on.
    """
    rows, needed = {}, 0

    def visit(workflow: str, job_id: str, jobs: dict, prefix: str) -> None:
        nonlocal needed
        job = jobs[job_id]
        name = str(job.get("name", job_id))
        shown = re.sub(r"\$\{\{.*?\}\}", f"{job_id}-value", name)
        if (job.get("strategy") or {}).get("matrix") and shown == name:
            shown += f" ({job_id}-value)"
        uses = str(job.get("uses", ""))
        if not uses.startswith("./.github/workflows/"):
            rows[prefix + shown] = (workflow, job, jobs)
            needed += any(job_id in workflow_jobs.needs(other) and not workflow_jobs.aggregator(other)
                          for other in jobs.values())
            return
        called = uses.removeprefix("./.github/workflows/")
        children = workflow_jobs.jobs_of(called)
        for child in children:
            visit(called, child, children, f"{prefix}{shown} / ")

    visit("stable-release.yml", caller, workflow_jobs.jobs_of("stable-release.yml"), "")
    return rows, needed


def test_a_job_is_a_waivable_leg_exactly_when_nothing_but_an_aggregator_waits_on_it():
    """Over every job each test caller runs: a leg is a real job no non-aggregator needs."""
    planners = 0
    for caller in waiver.WAIVABLE:
        rows, needed = _ran(caller)
        planners += needed
        listing = frozenset(rows)
        for name, (workflow, job, jobs) in rows.items():
            job_id = next(key for key, value in jobs.items() if value is job)
            always = workflow_jobs.aggregator(job)
            waited_on = workflow != "stable-release.yml" and any(
                job_id in workflow_jobs.needs(other) and not workflow_jobs.aggregator(other) for other in jobs.values())
            # A continue-on-error job (the advisory Desktop perf check) fails nothing: no waiver needed.
            advisory = job.get("continue-on-error") is True
            assert waiver.leg_of(name, listing) == (None if always or waited_on or advisory else caller), name
            assert waiver.caller_of(name) == caller, name
            kind = workflow_jobs.kind(caller, name, listing)
            assert (kind is workflow_jobs.Kind.AGGREGATOR) == always, (name, kind)
    # The corpus holds planners, so the property is not true only because nothing is waited on.
    assert planners >= 3


def test_planners_are_refused_and_reusable_workflow_legs_are_waivable():
    """The review cases: a planner under a suite, and test callers that call workflows."""
    plan_job = "Full CI pipeline / Python tests / e2e-upgrade-plan"
    with pytest.raises(ValueError, match="cannot be waived"):
        waiver.plan([{"name": plan_job, "conclusion": "failure"},
                     {"name": "Full CI pipeline / Python tests / e2e-upgrade (core)", "conclusion": "skipped"}],
                    [plan_job])
    termux = {f"termux-checks / {job}": "success" for job in (
        "Termux packaging contracts on Linux", "Prebuilt TUI checks", "Detect R2 credentials",
        "Verify bionic runtime tools")}
    contracts = "termux-checks / Termux packaging contracts on Linux"
    listing = [{"name": name, "conclusion": result} for name, result in {**termux, contracts: "failure"}.items()]
    assert waiver.plan(listing, [contracts]) == {"termux-checks": [contracts]}
    detect = "termux-checks / Detect R2 credentials"
    with pytest.raises(ValueError, match="cannot be waived"):
        waiver.plan([{"name": name, "conclusion": result} for name, result in {**termux, detect: "failure"}.items()],
                    [detect])
    # A matrix caller: GitHub appends the matrix values, cut short past about a hundred characters.
    signed = "Windows signed-package acceptance (x64, https://hermes-assets.nousresearch.com/releases/tag/rc.2-..."
    bundle = f"{signed} / Windows packaged bundle (open-app-update)"
    assert waiver.plan([{"name": bundle, "conclusion": "failure"}],
                       [bundle]) == {"windows-packaged": [bundle]}


def _windows_package(arch: str) -> str:
    return (f"Windows signed-package acceptance ({arch}, windows-{arch}, v1.0.2, HermesBundled, {arch}, 395ef8d12c... "
            "/ Windows packaged bundle (open-app-update)")


def test_auto_waive_never_empties_a_platforms_update_coverage():
    """Owner rule: a red leg is waivable only while another leg of its platform's update path passed."""
    x64, arm64 = _windows_package("x64"), _windows_package("arm64")
    needs = {"windows-packaged": {"result": "failure"}}
    # Every Windows signed-package upgrade leg failed: nothing auto-waives it, and the gate stays red.
    every = {x64: "failure", arm64: "failure"}
    excused, blocking = waiver.auto_waive(every)
    assert "windows-packaged" not in excused and "windows" in blocking["windows-packaged"]
    assert {name: ruling.verdict for name, ruling in waiver.verdicts(every, [], RUN_ID).items()} == {
        x64: waiver.Verdict.BLOCKING, arm64: waiver.Verdict.BLOCKING}
    assert waiver.apply(needs, [], RUN_ID, every)[0]["windows-packaged"]["result"] == "failure"
    # A person can still take that decision, by name, with a reason.
    listing = [{"name": name, "conclusion": result} for name, result in every.items()]
    named = waiver.plan(listing, [x64, arm64])
    assert waiver.apply(needs, [_waiver(jobs=named)], RUN_ID, every)[0]["windows-packaged"]["result"] == "success"
    # One leg passed: the platform is still covered, so the other auto-waives.
    one = {x64: "failure", arm64: "success"}
    assert waiver.verdicts(one, [], RUN_ID) == {x64: waiver.Ruling(waiver.Verdict.AUTO_LEG)}
    # Install-e2e: every Windows leg red blocks however green the other OSes are; one green Windows leg frees them.
    windows = {name: "failure" for name in _source_legs("") if "/ windows:" in name}
    windows[LEG] = "failure"
    green = {name: "success" for name in _source_legs("") if "/ windows:" not in name}
    blocking = waiver.auto_waive({**green, **windows})[1]
    assert "rerun its failed legs" in blocking["install-e2e"] and "release.py waive" not in blocking["install-e2e"]
    # ...and its advice is the only way out: its source gate refuses a manual waiver of every Windows leg too.
    red_gate = [{"name": name, "conclusion": result} for name, result in {**green, **windows, GATE: "failure"}.items()]
    with pytest.raises(ValueError, match="no windows source leg passed"):
        waiver.plan(red_gate, list(windows))
    assert waiver.auto_waive({**green, **windows, LEG: "success"})[0]["install-e2e"].legs == tuple(
        name for name in windows if name != LEG)
