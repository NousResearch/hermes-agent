"""Retry a Stable Release from a stage: stage selection, reuse proof and test overlays."""
from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from scripts.releases import lanes as lane_set, resume, sequencer, stable
from scripts.releases.workflow_jobs import ROOT, WORKFLOWS
from tests.ci.test_stable_release_graph import workflow as load_workflow

COMMIT = "a" * 40
OTHER = "b" * 40
CLAIM = "rc.2-v1.0.2"
BASE = "https://assets.example"
EPOCH = 1_800_000_000
RUNS = lane_set.jobs_to_run(lane_set.DEFAULT, "stable")
ALL_GREEN = {job: "success" for job in resume.JOB_STAGE}


def _plan(start, earlier=ALL_GREEN, rerun=()):
    return resume.plan(start=start, runs=RUNS, earlier=earlier, rerun=rerun)


def test_stage_reuses_every_earlier_stage_and_reruns_the_rest():
    chosen = _plan("smoke")
    assert "candidates-darwin-arm64" in chosen.reused and "candidates-win32-bundle" in chosen.reused
    assert {"smoke-darwin-arm64", "smoke-win32-x64", "ci", "install-e2e", "windows-packaged"} <= chosen.fresh
    assert not chosen.reused & chosen.fresh


def test_gates_reuse_every_job_and_switch_their_run_flags_off():
    chosen = _plan("gates")
    flags = chosen.jobs(RUNS)
    assert not chosen.fresh
    assert not any(flags[job] for job in chosen.reused)
    # Joins and planners stage nothing new, so they always run again.
    assert flags["candidate-manifest"] and flags["transitions-win32"] and flags["docker"]


def test_a_red_job_before_the_stage_refuses_the_retry():
    with pytest.raises(ValueError, match="retry --from build"):
        _plan("smoke", {**ALL_GREEN, "candidates-win32-x64": "failure"})


@pytest.mark.parametrize("call", sorted(lane_set.DIAGNOSTIC_CALLS))
def test_a_red_diagnostic_build_reruns_instead_of_refusing_the_retry(call):
    runs = lane_set.jobs_to_run(lane_set.CANARY, "canary")
    for start in ("smoke", "gates", "failed"):
        chosen = resume.plan(start=start, runs=runs, earlier={**ALL_GREEN, call: "failure"})
        assert call in chosen.fresh and "candidates-darwin-arm64" in chosen.reused, start


def _smoke_calls(file, prefix=""):
    """Each install smoke a workflow file runs, as (architecture, the name its rows are listed under)."""
    for job_id, job in load_workflow(file)["jobs"].items():
        shown, called = f"{prefix}{job.get('name', job_id)}", job.get("uses", "").rpartition("/")[2]
        if called == "desktop-bundle-smoke.yml":
            yield job["with"]["arch"], shown
        elif called == "desktop-release-linux.yml":
            yield from (row for row in _smoke_calls(called, f"{shown} / ") if row[0] == job["with"]["arch"])


def test_a_diagnostic_build_is_reused_only_when_every_smoke_in_it_ran_and_passed():
    linux = list(_smoke_calls("desktop-release-linux.yml"))
    expected = {"candidates-light": {shown for _arch, shown in _smoke_calls("desktop-release-light.yml")},
                **{f"candidates-linux-{arch}": {shown for one, shown in linux if one == arch} for arch in ("x64", "arm64")}}
    assert {call: set(smokes) for call, smokes in resume.DIAGNOSTIC_SMOKES.items()} == expected
    assert set(expected) == lane_set.DIAGNOSTIC_CALLS and len(expected["candidates-light"]) == 6

    names = resume.job_names((WORKFLOWS / ROOT).read_text(encoding="utf-8-sig"))
    for call, smokes in expected.items():
        built = [{"name": f"{names[call]} / build", "conclusion": "success"}]
        passed = {smoke: {"name": f"{names[call]} / {smoke} / install and chat", "conclusion": "success"} for smoke in smokes}
        assert resume.claim_results([[*built, *passed.values()]], names)[call] == "success"
        for smoke in smokes:
            # A run cancelled after staging lists the smokes it never started as skipped, or not at all.
            skipped = {"name": f"{names[call]} / {smoke}", "conclusion": "skipped"}
            for rows in ({**passed, smoke: skipped}, {key: row for key, row in passed.items() if key != smoke}):
                assert resume.claim_results([[*built, *rows.values()]], names)[call] != "success", (call, smoke)


def test_failed_reuses_green_jobs_and_reruns_what_consumes_a_rebuilt_artifact():
    chosen = _plan("failed", {**ALL_GREEN, "candidates-win32-arm64": "failure", "install-e2e": "failure"})
    # The bundle assembles the rebuilt arm64 bytes, and the packaged arm upgrades into that bundle.
    assert {"candidates-win32-arm64", "candidates-win32-bundle", "smoke-win32-arm64",
            "windows-packaged", "install-e2e"} == chosen.fresh
    assert "smoke-win32-x64" in chosen.reused and "archive-inputs" in chosen.reused


def test_rerun_forces_a_green_job_to_run():
    chosen = _plan("failed", rerun=["install-e2e"])
    assert chosen.fresh == {"install-e2e"}
    with pytest.raises(ValueError, match="only"):
        _plan("failed", rerun=["publish-bundles"])


def test_archive_inputs_is_not_rerun_when_no_build_runs():
    chosen = _plan("acceptance", {job: r for job, r in ALL_GREEN.items() if job != "archive-inputs"})
    assert "archive-inputs" in chosen.reused


def test_call_results_read_the_jobs_listed_under_each_caller():
    rows = [
        {"name": "Full CI pipeline / tests (1)", "conclusion": "success"},
        {"name": "Full CI pipeline / lint", "conclusion": "failure"},
        {"name": "Smoke macOS arm64 dmg/zip (dmg) / smoke", "conclusion": "success"},
        {"name": "Build signed release candidates (darwin-arm64) / bundled darwin-arm64", "conclusion": "success"},
        {"name": "Build signed release candidates (darwin-arm64) / commit", "conclusion": "skipped"},
        {"name": "nix / build", "conclusion": "cancelled"},
    ]
    assert resume.call_result(rows, "Full CI pipeline") == "failure"
    assert resume.call_result(rows, "Smoke macOS arm64 dmg/zip") == "success"
    assert resume.call_result(rows, "Build signed release candidates (darwin-arm64)") == "success"
    assert resume.call_result(rows, "Build signed release candidates (win32-x64)") == "missing"
    assert resume.call_result(rows, "nix") == "failure"


def test_a_chained_retry_reads_a_reused_job_from_the_run_that_ran_it():
    names = {"ci": "Full CI pipeline", "install-e2e": "Install and update E2E"}
    retry = [{"name": "Full CI pipeline / tests", "conclusion": "skipped"},
             {"name": "Install and update E2E / leg", "conclusion": "success"}]
    first = [{"name": "Full CI pipeline / tests", "conclusion": "success"},
             {"name": "Install and update E2E / leg", "conclusion": "failure"}]
    results = resume.claim_results([retry, first], names)
    assert results["ci"] == "success" and results["install-e2e"] == "success"


def test_job_names_come_from_the_checked_in_workflow():
    names = resume.job_names((WORKFLOWS / ROOT).read_text(encoding="utf-8-sig"))
    # A display name containing "/" must survive parsing intact.
    assert names["smoke-darwin-arm64"] == "Smoke macOS arm64 dmg/zip"
    assert names["nix"] == "nix"
    assert set(resume.JOB_STAGE) <= set(names)


def test_claim_runs_take_only_completed_runs_of_the_claim_up_to_the_chosen_one():
    controller = {"path": ".github/workflows/stable-release.yml", "event": "workflow_dispatch", "head_branch": "main"}
    rows = [{"id": 3, "display_title": f"Stable release {CLAIM}", "status": "completed", **controller},
            {"id": 2, "display_title": f"Stable release {CLAIM}", "status": "in_progress", **controller},
            {"id": 1, "display_title": f"Stable release {CLAIM}", "status": "completed", **controller},
            {"id": 4, "display_title": "Stable release rc.1-v1.0.2", "status": "completed", **controller},
            # A lookalike dispatched from another branch (its own workflow, any job green) is never reused.
            {"id": 5, "display_title": f"Stable release {CLAIM}", "status": "completed",
             **controller, "head_branch": "feature"}]
    found = resume.claim_runs(rows, title=f"Stable release {CLAIM}", upto=None)
    assert [row["id"] for row in found] == [3, 1]
    assert [row["id"] for row in resume.claim_runs(rows, title=f"Stable release {CLAIM}", upto=1)] == [1]


def test_gates_read_reused_jobs_as_passed_only_when_they_skipped():
    needs = {"admit": {"result": "success", "outputs": {"reused": json.dumps(["ci", "install-e2e"])}},
             "ci": {"result": "skipped"}, "install-e2e": {"result": "failure"}, "nix": {"result": "skipped"}}
    out = resume.apply_reuse(needs)
    assert out["ci"]["result"] == "success"
    assert out["install-e2e"]["result"] == "failure"
    assert out["nix"]["result"] == "skipped"
    with pytest.raises(ValueError):
        resume.apply_reuse({"admit": {"outputs": {"reused": '["publish-bundles"]'}}})


def test_the_stable_gate_passes_a_reused_job():
    needs = {"admit": {"result": "success", "outputs": {"reused": '["ci"]'}}, "ci": {"result": "skipped"}}
    stable.require_gate(resume.apply_reuse(needs), ["admit", "ci"], lanes=lane_set.DEFAULT)
    with pytest.raises(ValueError, match="ci=skipped"):
        stable.require_gate(needs, ["admit", "ci"], lanes=lane_set.DEFAULT)


# --- receipt validation ------------------------------------------------------------------------

def _darwin_receipt(commit=COMMIT):
    return {"schema": 2, "tag": "v1.0.2", "commit": commit, "releaseEpoch": EPOCH, "archive": CLAIM,
            "packages": [{"platform": "macos", "arch": "arm64", "tag": "v1.0.2", "commit": commit,
                          "version": "1.0.2", "teamId": "ABCDE12345", "identity": "com.nous.hermes",
                          "artifact": {"url": f"{BASE}/releases/tag/{CLAIM}/Hermes-arm64.zip",
                                       "sha256": "c" * 64}}]}


CLAIM_RECORD = {"claim_tag": CLAIM, "tag": "v1.0.2", "commit": COMMIT, "claim_epoch": EPOCH}


def _verify(reused, fresh=(), *, staged=("darwin-arm64",), receipt=None, handoff_commit=COMMIT):
    data = (json.dumps(receipt or _darwin_receipt(), sort_keys=True, indent=2) + "\n").encode()
    return resume.verify_artifacts(
        reused, fresh, runs=RUNS, lanes=lane_set.DEFAULT, claim=CLAIM_RECORD, public_base=BASE,
        read_handoff=lambda name: ({"tag": CLAIM, "commit": handoff_commit, "name": name}
                                   if name in staged else None),
        read_bytes=lambda url: data), data


def test_a_reused_build_outputs_its_pinned_group_receipt():
    outputs, data = _verify(["candidates-darwin-arm64"])
    assert outputs == {"darwin-arm64-receipt-url": f"{BASE}/releases/tag/{CLAIM}/darwin-arm64-receipt.json",
                       "darwin-arm64-receipt-sha256": hashlib.sha256(data).hexdigest()}


def test_a_receipt_for_another_commit_is_refused():
    with pytest.raises(ValueError):
        _verify(["candidates-darwin-arm64"], receipt=_darwin_receipt(OTHER))
    with pytest.raises(ValueError, match="another release"):
        _verify(["candidates-darwin-arm64"], handoff_commit=OTHER)


def test_a_reused_build_needs_its_staged_handoff():
    with pytest.raises(ValueError, match="not staged"):
        _verify(["candidates-darwin-arm64"], staged=())


def test_a_staged_build_cannot_run_again():
    with pytest.raises(ValueError, match="immutable"):
        _verify([], ["candidates-darwin-arm64"])
    assert _verify([], ["candidates-darwin-arm64"], staged=())[0] == {}


def test_receipt_reads_retry_a_blip_and_stay_on_the_release_origin():
    import io
    import urllib.error

    calls = []

    def opener(url, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.URLError("reset")
        return io.BytesIO(b"{}")

    assert resume.read_public_bytes(f"{BASE}/r.json", BASE, opener=opener, sleep=lambda _s: None) == b"{}"
    assert calls == [20, 20]
    with pytest.raises(ValueError, match="origin"):
        resume.read_public_bytes("https://evil.example/r.json", BASE, opener=opener)


# --- test overlay ------------------------------------------------------------------------------

def _git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8").strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "--quiet")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "user.email", "test@example.test")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("old\n")
    (tmp_path / "tests" / "test_b.py").write_text("old\n")
    (tmp_path / "app.py").write_text("release\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "release")
    release = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "tests" / "test_a.py").write_text("fixed\n")
    (tmp_path / "tests" / "test_b.py").write_text("fixed\n")
    (tmp_path / "app.py").write_text("newer product\n")
    _git(tmp_path, "commit", "-qam", "fix")
    return tmp_path, release


def _run_in(repo):
    def run(argv):
        if argv[:2] == ["git", "fetch"]:
            return ""
        return subprocess.check_output(argv, cwd=repo, text=True, encoding="utf-8").strip()
    return run


def test_overlay_takes_only_tests_from_the_fix_and_admission_accepts_it(repo, tmp_path_factory):
    path, release = repo
    index = str(tmp_path_factory.mktemp("index") / "index")
    overlay = resume.make_overlay(path, release, "HEAD", ["tests/test_a.py"], index_file=index)
    assert _git(path, "show", f"{overlay}:app.py") == "release"
    assert _git(path, "show", f"{overlay}:tests/test_a.py") == "fixed"
    assert _git(path, "show", f"{overlay}:tests/test_b.py") == "old"
    assert resume.validate_overlay(release, overlay, _run_in(path)) == overlay


def test_admission_refuses_an_overlay_that_changes_product_code(repo):
    path, release = repo
    with pytest.raises(ValueError, match="product code"):
        resume.validate_overlay(release, _git(path, "rev-parse", "HEAD"), _run_in(path))
    with pytest.raises(ValueError, match="outside"):
        resume.overlay_paths(["app.py"])


def test_test_overlay_pushes_a_retest_tag_install_e2e_can_take(repo, tmp_path_factory, monkeypatch, capsys):
    from types import SimpleNamespace

    from scripts.releases import entrypoint

    path, release = repo
    remote = tmp_path_factory.mktemp("remote") / "origin.git"
    _git(remote.parent, "init", "-q", "--bare", str(remote))
    _git(path, "remote", "add", "origin", str(remote))
    _git(path, "tag", f"retest-{release[:12]}-1", release)
    _git(path, "push", "-q", "origin", f"refs/tags/retest-{release[:12]}-1")
    # The test fix is merged: it is on the remote's default branch.
    _git(path, "push", "-q", "origin", "HEAD:refs/heads/main")
    monkeypatch.setattr(entrypoint, "_command_repository", lambda args: (path, "origin", "o/r"))
    args = SimpleNamespace(commit=release[:12], test_ref="HEAD", test_path=None, remote="origin",
                           allow_unmerged_test_ref=False)
    entrypoint.cmd_test_overlay(args)

    ref = f"retest-{release[:12]}-2"
    overlay = _git(remote, "rev-parse", f"refs/tags/{ref}")
    assert _git(path, "show", f"{overlay}:app.py") == "release"
    assert _git(path, "show", f"{overlay}:tests/test_b.py") == "fixed"
    assert resume.validate_overlay(release, overlay, _run_in(path)) == overlay
    assert f"-f commit={release} -f tested-commit={overlay}" in capsys.readouterr().out


def test_only_a_test_ref_on_the_default_branch_feeds_an_overlay(repo, tmp_path_factory, monkeypatch):
    """Only reviewed code can feed a release run: an unmerged --test-ref is refused unless a
    maintainer passes --allow-unmerged-test-ref."""
    from types import SimpleNamespace

    from scripts.releases import entrypoint

    path, release = repo
    remote = tmp_path_factory.mktemp("remote") / "origin.git"
    _git(remote.parent, "init", "-q", "--bare", str(remote))
    _git(path, "remote", "add", "origin", str(remote))
    _git(path, "push", "-q", "origin", f"{release}:refs/heads/main")
    monkeypatch.setattr(entrypoint, "_command_repository", lambda args: (path, "origin", "o/r"))
    args = SimpleNamespace(commit=release[:12], test_ref="HEAD", test_path=None, remote="origin",
                           allow_unmerged_test_ref=False)
    with pytest.raises(entrypoint.ReleaseRefused, match="not on origin/main: only reviewed code"):
        entrypoint.cmd_test_overlay(args)
    assert not _git(remote, "tag", "-l", "retest-*")
    entrypoint.cmd_test_overlay(SimpleNamespace(**{**vars(args), "allow_unmerged_test_ref": True}))
    assert _git(remote, "tag", "-l", "retest-*") == f"retest-{release[:12]}-1"


def test_a_job_that_never_ran_runs_fresh_instead_of_refusing_the_retry():
    earlier = {job: result for job, result in ALL_GREEN.items() if job != "macos-packaged-arm64"}
    chosen = _plan("gates", earlier=earlier)
    assert "macos-packaged-arm64" in chosen.fresh and "candidates-darwin-arm64" in chosen.reused
    with pytest.raises(ValueError, match="cannot be reused"):
        _plan("gates", earlier={**earlier, "macos-packaged-arm64": "failure"})


def test_a_test_ref_no_fresh_job_would_run_is_refused():
    with pytest.raises(ValueError, match="no job would run the fixed tests"):
        resume.require_overlay_consumer(_plan("gates"), "main")
    resume.require_overlay_consumer(_plan("gates", rerun=["ci"]), "main")
    resume.require_overlay_consumer(_plan("gates"), "")


def test_retest_refs_count_per_claim():
    assert resume.retest_ref(CLAIM, [f"retest-{CLAIM}-1", f"retest-{CLAIM}-3", "retest-rc.1-v1.0.2-9"]) \
        == f"retest-{CLAIM}-4"


def test_dispatch_names_the_same_claim_on_main():
    command = resume.dispatch_command("o/r", CLAIM, start="failed", reuse_run=7, rerun=["ci"], test_commit=COMMIT)
    assert command[:8] == ["gh", "workflow", "run", "stable-release.yml", "--ref", "main", "--repo", "o/r"]
    assert f"tag={CLAIM}" in command and "resume-from=failed" in command and "reuse-run=7" in command
    assert "rerun=ci" in command and f"test-commit={COMMIT}" in command


# --- one claim, several runs -------------------------------------------------------------------

def test_the_sequencer_judges_a_claim_by_its_newest_run():
    runs = [{"id": 10, "run_attempt": 3, "status": "completed", "conclusion": "failure"},
            {"id": 11, "run_attempt": 1, "status": "completed", "conclusion": "success"}]
    assert sequencer.classify_runs(runs, has_draft=True) == ("green", None)
    runs[1].update(status="in_progress", conclusion=None)
    assert sequencer.classify_runs(runs, has_draft=True) == ("running", None)


# --- a retry run and the auto-waive / failure report (scripts/releases/waiver.py) -------------

LEG = "Install and update E2E / windows: installer-script -> hermes-update (v0.22.0 -> HEAD) / e2e"
# A Windows leg that passed beside LEG: auto-waive never empties a platform's update coverage.
PASSED = "Install and update E2E / windows: installer-script -> installer-script (v0.22.0 -> HEAD) / e2e"
BUILD = "Build signed release candidates (win32-x64) / bundled win32-x64 (sign)"


def test_a_retry_run_alone_decides_the_claims_state_and_its_auto_waivers():
    from scripts.releases.sequencer import discover
    from tests.scripts.test_release_sequencer import _claim_message, _discover_run

    claim = "rc.1-v0.22.1"
    tags = {claim: ("1" * 40, COMMIT, _claim_message("0.22.1", 1, COMMIT))}
    draft = {"id": 9, "tag_name": claim, "draft": True, "prerelease": False}
    first = {"id": 100, "run_attempt": 1, "status": "completed", "conclusion": "failure",
             "head_branch": claim, "head_sha": COMMIT, "html_url": "https://example/runs/100"}
    retry = {**first, "id": 200, "html_url": "https://example/runs/200"}
    listings = {
        # The first run's build went red: alone, that burns the claim.
        100: {BUILD: "failure", "Stable release is green": "skipped"},
        # The retry reused nothing red, rebuilt green, and one test leg failed: auto-waived.
        200: {BUILD: "success", LEG: "failure", PASSED: "success", "All release acceptance checks pass": "success",
              "Stable release is green": "success"},
    }
    read: list[int] = []

    def state(runs):
        base = _discover_run(tags, releases=[draft], workflow_runs=runs)

        def run(argv):
            if argv[:3] == ["gh", "api", "--paginate"] and "/jobs?filter=latest" in argv[3]:
                run_id = int(argv[3].split("/actions/runs/")[1].split("/")[0])
                read.append(run_id)
                # The build's own signing step failed: a real red, not an infra one.
                return "".join(json.dumps({"name": name, "conclusion": result, "id": None,
                                           "steps": [{"name": "Sign", "conclusion": result}]}) + "\n"
                               for name, result in listings[run_id].items())
            return base(argv)
        (record,) = discover("example/hermes-agent", run, read_log=lambda job_id: "")
        return record

    assert state([first])["state"] == "burned"
    read.clear()
    record = state([first, retry])
    assert (record["state"], record["auto_waived"], record["run_url"]) == ("green", [LEG], "https://example/runs/200")
    assert read == [200]
    # Run order in the listing does not matter: the newest run id decides.
    assert state([retry, first])["state"] == "green"


def test_a_branch_dispatched_lookalike_run_never_decides_the_claim():
    """A run of stable-release.yml dispatched from another branch runs that branch's workflow:
    it can take the claim's run-name and pass every job. It is ignored, so a claim whose real
    run burned stays burned however new the lookalike is."""
    from scripts.releases import entrypoint
    from scripts.releases.sequencer import discover
    from tests.scripts.test_release_sequencer import _claim_message, _discover_run

    claim = "rc.1-v0.22.1"
    tags = {claim: ("1" * 40, COMMIT, _claim_message("0.22.1", 1, COMMIT))}
    draft = {"id": 9, "tag_name": claim, "draft": True, "prerelease": False}
    controller = {"event": "workflow_dispatch", "path": ".github/workflows/stable-release.yml",
                  "display_title": stable.claim_run_title(claim), "head_sha": OTHER,
                  "created_at": "2026-12-01T00:00:00Z", "run_attempt": 1, "status": "completed"}
    real = {**controller, "id": 100, "head_branch": "main", "conclusion": "failure",
            "html_url": "https://example/runs/100"}
    lookalike = {**controller, "id": 200, "head_branch": "lookalike", "conclusion": "success",
                 "html_url": "https://example/runs/200"}
    listings = {100: {BUILD: "failure", "Stable release is green": "skipped"},
                200: {BUILD: "success", "Stable release is green": "success"}}
    base = _discover_run(tags, releases=[draft], workflow_runs=[real, lookalike])

    def run(argv):
        if argv[:3] == ["gh", "api", "--paginate"] and "/jobs?filter=latest" in argv[3]:
            run_id = int(argv[3].split("/actions/runs/")[1].split("/")[0])
            return "".join(json.dumps({"name": name, "conclusion": result, "id": None,
                                       "steps": [{"name": "Sign", "conclusion": result}]}) + "\n"
                           for name, result in listings[run_id].items())
        return base(argv)
    (record,) = discover("example/hermes-agent", run, read_log=lambda job_id: "")
    assert (record["state"], record["run_url"]) == ("burned", "https://example/runs/100")
    rows = [{"databaseId": row["id"], "url": row["html_url"], "headBranch": row["head_branch"],
             "headSha": OTHER, "displayTitle": row["display_title"], "status": "completed",
             "event": "workflow_dispatch", "createdAt": row["created_at"]} for row in (real, lookalike)]
    found = entrypoint._attempt_run(lambda argv: json.dumps(rows), "example/hermes-agent", claim, COMMIT)
    assert found["databaseId"] == 100


def test_retry_admission_reads_only_controller_runs_in_job_pages_github_serves():
    from scripts.releases import waiver

    controller = {"event": "workflow_dispatch", "path": ".github/workflows/stable-release.yml",
                  "head_branch": "main", "status": "completed", "display_title": stable.claim_run_title(CLAIM)}
    rows = [{**controller, "id": 100}, {**controller, "id": 200, "head_branch": "lookalike"}]
    read = []

    def run(argv):
        endpoint = argv[-1]
        if "/actions/workflows/" in endpoint:
            return json.dumps([{"workflow_runs": rows}])
        read.append(endpoint)
        return json.dumps([{"jobs": [{"name": "Full CI pipeline / Run tests (1/6)", "conclusion": "success"}]}])
    earlier, newest = resume.earlier_results({"GITHUB_REPOSITORY": "example/hermes-agent"}, CLAIM, run)
    assert newest == 100 and earlier["ci"] == "success"
    # 100-job pages of a real release run answer HTTP 502 (waiver.JOBS_PAGE_SIZE).
    assert read == [f"repos/example/hermes-agent/actions/runs/100/jobs?filter=latest&per_page={waiver.JOBS_PAGE_SIZE}"]


def test_publish_reads_the_newest_run_of_the_claim():
    from scripts.releases import entrypoint

    rows = [{"databaseId": run_id, "url": f"https://example/runs/{run_id}", "headBranch": "main", "event": "workflow_dispatch",
             "headSha": OTHER, "displayTitle": stable.claim_run_title(CLAIM), "status": "completed"}
            for run_id in (100, 300, 200)]
    found = entrypoint._attempt_run(lambda argv: json.dumps(rows), "example/hermes-agent", CLAIM, COMMIT)
    assert found["databaseId"] == 300


def test_a_retry_gate_reads_reused_jobs_as_passed_and_auto_waives_a_red_leg(tmp_path):
    from scripts.releases import waiver

    required = ["admit", "install-e2e", "candidates-win32-x64"]
    needs = {"admit": {"result": "success", "outputs": {"reused": '["candidates-win32-x64"]'}},
             "install-e2e": {"result": "failure"}, "candidates-win32-x64": {"result": "skipped"}}
    env = {"RELEASE_NEEDS": json.dumps(needs), "LANES": json.dumps(lane_set.flags(lane_set.DEFAULT)),
           "POLICY": "stable", "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
           "GITHUB_REPOSITORY": "example/hermes-agent", "GITHUB_RUN_ID": "200", "RELEASE_COMMIT": COMMIT,
           "RELEASE_CLAIM_TAG": "rc.1-v0.22.1", "FAILURE_REPORT_DIR": str(tmp_path / "report")}

    def run(argv):
        if "/git/matching-refs/tags/" in argv[2]:
            return "[]"
        assert "/actions/runs/200/jobs" in argv[3], argv
        # The reused build skipped in this run; only the red leg is listed red.
        return "".join(json.dumps({"name": name, "conclusion": result, "id": None}) + "\n" for name, result in
                       ((LEG, "failure"), (PASSED, "success"), (BUILD, "skipped")))

    stable.gate(required, env, run=run, read_log=lambda job_id: "")
    report = json.loads((tmp_path / "report" / "failure-report.json").read_text())
    assert report["autoWaived"] == [LEG] and report["blocking"] == {}
    assert "Reused from earlier runs of the claim (passed there): candidates-win32-x64" in \
        (tmp_path / "report" / "failure-report.md").read_text()
    assert waiver.auto_waived({LEG: "failure", PASSED: "success", BUILD: "skipped"}, [], 200) == [LEG]
