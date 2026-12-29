"""Trust-boundary invariants for commit and channel claims on Stable Release.

Commit and channel claims execute unreviewed commit code on release runners:
- Every native build leg (Windows, macOS, Termux) must run under ``cache-mode: read``
  and skip every cache-save step, while diagnostic Linux legs (``cache-mode: write``)
  must not run at all.
- Neither the Termux APT GPG signing key nor its passphrase may ever be referenced or
  reachable in a commit/channel Termux build.
- ``win32-assembly-v1`` must restore only by exact lockfile key (no prefix ``restore-keys``).
- Commit claims in ``stable-release.yml`` may run bundles + smoke only and must never
  trigger shared-cache suites, Docker/Nix/PM builds, Store submission, or stable/sandbox
  reconciliation workflows.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.releases import handoff
from scripts.releases import lanes as lane_set
from tests.ci import workflow_steps
from tests.ci.desktop_release_roles import (
    CANARY_TAG,
    DOWNLOADABLE_DISPATCHES,
    LINUX_TARGETS,
    NATIVE_TARGETS,
    SHA,
    admitted,
    commit_claim_stagers,
    evaluate,
    gate,
    linux_builds,
    load,
    native_builds,
    needs_of,
    selection_gates,
    termux_builder,
    termux_builds,
    universal_assembler,
)

ROOT = Path(__file__).resolve().parents[2]
COMMIT_TAG = "commit.20261026T180000Z-v0.33.0"
CHANNEL_TAG = "channel.20261026T180000Z-v0.33.0"


def _workflow(name: str) -> dict:
    return load(ROOT / ".github/workflows" / name)


def _candidate_dispatch(tag: str) -> dict:
    return {**DOWNLOADABLE_DISPATCHES["candidate"], "tag": tag}


@pytest.mark.parametrize("untrusted_inputs", [
    pytest.param(_candidate_dispatch(COMMIT_TAG), id="commit-claim"),
    pytest.param(_candidate_dispatch(CHANNEL_TAG), id="channel-claim"),
    pytest.param(DOWNLOADABLE_DISPATCHES["commit"], id="legacy-build-commit"),
    pytest.param(DOWNLOADABLE_DISPATCHES["channel"], id="legacy-channel"),
])
def test_untrusted_claims_route_only_to_read_only_native_legs_and_skip_linux(untrusted_inputs):
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    legs = native_builds(jobs)
    gates = selection_gates(jobs)
    stagers = commit_claim_stagers(jobs)
    needs = admitted(["validate"], channel=bool(untrusted_inputs.get("channel")))
    is_commit_claim = (
        untrusted_inputs.get("release-phase") == "candidate"
        and str(untrusted_inputs.get("tag", "")).startswith("commit.")
    )

    for target in NATIVE_TARGETS:
        release_job = jobs[legs[(target, "release")]]
        commit_job = jobs[legs[(target, "commit")]]
        stager_name = stagers[target]
        stager_job = jobs[stager_name]
        assert release_job["cache-mode"] == "write"
        assert commit_job["cache-mode"] == "read"
        assert not gate(release_job["if"], untrusted_inputs, needs), (target, "release")
        assert gate(commit_job["if"], untrusted_inputs, needs), (target, "commit")
        stager_needs = {**needs, legs[(target, "commit")]: {"result": "success"}}
        assert gate(stager_job["if"], untrusted_inputs, stager_needs) is is_commit_claim, (target, stager_name)

        gate_needs = {
            **needs,
            legs[(target, "release")]: {"result": "skipped"},
            legs[(target, "commit")]: {"result": "success"},
            stager_name: {"result": "success" if is_commit_claim else "skipped"},
        }
        assert evaluate(jobs[gates[target]]["env"]["SELECTED_BUILD_SUCCEEDED"],
                        untrusted_inputs, gate_needs, job_if=False) is True, target
        if is_commit_claim:
            # A commit claim must fail its selection gate if the fresh controller staging job failed or skipped.
            for bad in ("failure", "skipped"):
                bad_needs = {**gate_needs, stager_name: {"result": bad}}
                assert evaluate(jobs[gates[target]]["env"]["SELECTED_BUILD_SUCCEEDED"],
                                untrusted_inputs, bad_needs, job_if=False) is False, (target, bad)

    linux_jobs = _workflow("desktop-release-linux.yml")["jobs"]
    for target, name in linux_builds(linux_jobs).items():
        assert target in LINUX_TARGETS
        if untrusted_inputs.get("tag"):
            assert not gate(linux_jobs[name]["if"], untrusted_inputs, needs), name


@pytest.mark.parametrize("trusted_tag", ["v0.33.0", CANARY_TAG])
def test_release_and_canary_tags_keep_write_mode_native_and_termux_legs(trusted_tag):
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    inputs = _candidate_dispatch(trusted_tag)
    needs = admitted(["validate"])

    legs = native_builds(jobs)
    gates = selection_gates(jobs)
    stagers = commit_claim_stagers(jobs)
    for target in NATIVE_TARGETS:
        assert gate(jobs[legs[(target, "release")]]["if"], inputs, needs), target
        assert not gate(jobs[legs[(target, "commit")]]["if"], inputs, needs), target
        assert not gate(jobs[stagers[target]]["if"], inputs, {**needs, legs[(target, "commit")]: {"result": "success"}}), target
        gate_needs = {
            **needs,
            legs[(target, "release")]: {"result": "success"},
            legs[(target, "commit")]: {"result": "skipped"},
            stagers[target]: {"result": "skipped"},
        }
        if target == "darwin-arm64":
            # The build Mac staged to R2 itself, so the off-runner stager was skipped.
            gate_needs["stage-darwin-arm64-release"] = {"result": "skipped"}
        assert evaluate(jobs[gates[target]]["env"]["SELECTED_BUILD_SUCCEEDED"],
                        inputs, gate_needs, job_if=False) is True

    t_legs = termux_builds(jobs)
    assert gate(jobs[t_legs["release"]]["if"], inputs, needs)
    assert not gate(jobs[t_legs["commit"]]["if"], inputs, needs)
    assert not gate(jobs[stagers["termux"]]["if"], inputs, {**needs, t_legs["commit"]: {"result": "success"}})
    t_gate = jobs[termux_builder(jobs)]
    t_needs = {
        **needs,
        t_legs["release"]: {"result": "success"},
        t_legs["commit"]: {"result": "skipped"},
        stagers["termux"]: {"result": "skipped"},
    }
    assert evaluate(t_gate["env"]["SELECTED_BUILD_SUCCEEDED"], inputs, t_needs, job_if=False) is True


def test_termux_commit_branch_is_read_only_and_has_no_apt_signing_key_access():
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    t_legs = termux_builds(jobs)
    release_job = jobs[t_legs["release"]]
    commit_job = jobs[t_legs["commit"]]
    gate_job = jobs[termux_builder(jobs)]

    assert release_job["cache-mode"] == "write"
    assert commit_job["cache-mode"] == "read"
    assert commit_job.get("permissions") == {"contents": "read", "packages": "read"}

    # The commit Termux job must never expose GH_TOKEN or R2 secrets in job-level env,
    # never push to GHCR, never reference the APT GPG key or passphrase, and never save caches.
    job_env = commit_job.get("env") or {}
    assert "GH_TOKEN" not in job_env
    assert "GITHUB_TOKEN" not in job_env
    assert "CLOUDFLARE_R2_SECRET_ACCESS_KEY" not in job_env
    assert "CLOUDFLARE_R2_ACCESS_KEY_ID" not in job_env
    serialized_commit = json.dumps(commit_job)
    assert "TERMUX_APT_GPG_KEY" not in serialized_commit
    assert "TERMUX_APT_GPG_PASSPHRASE" not in serialized_commit
    assert "stage_apt_repo.py" not in serialized_commit
    assert not any(str(step.get("uses", "")).startswith("actions/cache/save") for step in commit_job["steps"])
    termux_action_use = "./.build/termux-action/.github/actions/build-termux-deb"
    commit_build = next(step for step in commit_job["steps"] if step.get("uses") == termux_action_use)
    assert commit_build["with"]["build-mode"] == "commit"
    assert commit_build["with"]["save-caches"] in (False, "false")
    assert commit_build["with"]["push-builder-image"] in (False, "false")
    assert "github-token" not in commit_build["with"]
    release_build = next(step for step in release_job["steps"] if step.get("uses") == termux_action_use)
    assert release_build["with"]["build-mode"] == "release"
    assert release_build["with"]["push-builder-image"] in (True, "true")
    for untrusted in (_candidate_dispatch(COMMIT_TAG), _candidate_dispatch(CHANNEL_TAG),
                      DOWNLOADABLE_DISPATCHES["commit"]):
        assert not gate(release_build["with"]["save-caches"], untrusted, {}, job_if=False)
    setup_pm = next(step for step in commit_job["steps"] if step.get("uses") == "./.github/actions/setup-pm")
    assert setup_pm["with"]["save-tools-cache"] is False
    assert setup_pm["with"]["save-node-cache"] is False
    assert setup_pm["with"]["cache-python"] is False
    assert setup_pm["with"]["archive-inputs"] is False

    # Untrusted dispatches route only to termux-deb-commit (never termux-deb-release).
    stager_name = commit_claim_stagers(jobs)["termux"]
    needs = admitted(["validate"])
    for inputs in (_candidate_dispatch(COMMIT_TAG), _candidate_dispatch(CHANNEL_TAG),
                   DOWNLOADABLE_DISPATCHES["commit"]):
        is_claim = inputs.get("release-phase") == "candidate" and str(inputs.get("tag", "")).startswith("commit.")
        assert not gate(release_job["if"], inputs, needs)
        assert gate(commit_job["if"], inputs, needs)
        assert gate(jobs[stager_name]["if"], inputs, {**needs, t_legs["commit"]: {"result": "success"}}) is is_claim
        gate_needs = {
            **needs,
            t_legs["release"]: {"result": "skipped"},
            t_legs["commit"]: {"result": "success"},
            stager_name: {"result": "success" if is_claim else "skipped"},
        }
        assert evaluate(gate_job["env"]["SELECTED_BUILD_SUCCEEDED"], inputs, gate_needs, job_if=False) is True
        if is_claim:
            for bad in ("failure", "skipped"):
                assert evaluate(gate_job["env"]["SELECTED_BUILD_SUCCEEDED"], inputs,
                                {**gate_needs, stager_name: {"result": bad}}, job_if=False) is False
        # Defense in depth: even the APT signing steps inside termux-deb-release refuse commit/channel tags.
        for step in release_job["steps"]:
            if step.get("name") in ("Write the APT signing key", "Stage the APT repo handoff to R2"):
                assert not gate(step["if"], inputs, needs, job_if=False), step["name"]


_STAGING_STUB = '''import json, os, sys
with open(os.environ["STAGING_RECEIPTS"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps({{"copy": {copy!r}, "module": __spec__.name, "cwd": os.getcwd(),
                             "argv": sys.argv[1:]}}) + "\\n")
'''


def test_commit_claim_staging_runs_on_fresh_controller_only_jobs_without_builder_r2_fallback():
    """Unreviewed build jobs never check out .build/commit-controller or stage commit claims to R2."""
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    legs = native_builds(jobs)
    t_legs = termux_builds(jobs)
    stagers = commit_claim_stagers(jobs)
    claim = _candidate_dispatch(COMMIT_TAG)
    needs = admitted(["validate"])
    commit_legs = {**{target: legs[(target, "commit")] for target in NATIVE_TARGETS}, "termux": t_legs["commit"]}

    for target, build_name in commit_legs.items():
        build_job = jobs[build_name]
        serialized = json.dumps(build_job)
        assert ".build/commit-controller" not in serialized, build_name
        # Builder-side R2 staging steps must skip commit claims completely.
        for step in build_job["steps"]:
            if "scripts.releases.handoff stage" in step.get("run", ""):
                assert not gate(step.get("if", "true"), claim, needs, job_if=False), (build_name, step["name"])
        # Builder uploads only built package artifacts for commit claims (never sidecar metadata JSON).
        # Worst case: every step that runs fails, so each fallback upload after it is tried too.
        outcomes = {"stage_direct": {"outcome": "failure"}}
        uploads = []
        for step in build_job["steps"]:
            if not str(step.get("uses", "")).startswith("actions/upload-artifact@"):
                continue
            runs = gate(step["if"], claim, needs, job_if=False, steps=outcomes)
            outcomes[step.get("id", "")] = {"outcome": "failure" if runs else "skipped"}
            uploads += [step] if runs else []
        assert len(uploads) == 1, build_name
        upload = uploads[0]
        assert upload.get("id") == "commit_artifact", build_name
        assert gate(upload["if"], claim, needs, job_if=False)
        assert not gate(upload["if"], _candidate_dispatch("v0.33.0"), needs, job_if=False)
        assert not gate(upload["if"], DOWNLOADABLE_DISPATCHES["commit"], needs, job_if=False)
        assert "version-info" not in str(upload["with"]["path"])
        assert upload["with"]["if-no-files-found"] == "error"
        assert int(upload["with"]["retention-days"]) >= 7
        assert (build_job.get("outputs") or {}).get("commit-artifact-id") == "${{ steps.commit_artifact.outputs.artifact-id }}", build_name

        # Fresh controller-only staging job depends on validate + build leg, checks out only github.sha,
        # and downloads by the producing job's artifact ID (surviving re-run failed jobs on later attempts).
        stager_name = stagers[target]
        stager = jobs[stager_name]
        assert needs_of(stager) == ["validate", build_name], (stager_name, stager.get("needs"))
        assert stager["cache-mode"] == "read", stager_name
        assert stager.get("permissions") == {"contents": "read"}, stager_name
        checkouts = [step for step in stager["steps"] if "checkout@" in str(step.get("uses", ""))]
        assert len(checkouts) == 1, stager_name
        assert checkouts[0]["with"]["ref"] == "${{ github.sha }}", stager_name
        assert checkouts[0]["with"]["persist-credentials"] in (False, "false"), stager_name
        assert "validate.outputs.sha" not in json.dumps(checkouts[0]), stager_name
        assert (stager.get("env") or {}).get("COMMIT_ARTIFACT_ID") == f"${{{{ needs.{build_name}.outputs.commit-artifact-id }}}}", stager_name
        download_idx, download = next(
            (idx, step) for idx, step in enumerate(stager["steps"])
            if str(step.get("uses", "")).startswith("actions/download-artifact@")
        )
        guard_idx, guard = next(
            (idx, step) for idx, step in enumerate(stager["steps"])
            if step.get("name") == "Require one numeric commit-claim artifact ID"
        )
        assert guard_idx < download_idx, (stager_name, guard_idx, download_idx)
        for bad_id in ("", "0", "-1", "12,34", "abc", " 42 "):
            res = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", guard["run"]],
                env={**os.environ, "COMMIT_ARTIFACT_ID": bad_id},
                capture_output=True, text=True, timeout=15, check=False,
            )
            assert res.returncode != 0, (stager_name, bad_id)
        for good_id in ("1", "987654321"):
            res = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", guard["run"]],
                env={**os.environ, "COMMIT_ARTIFACT_ID": good_id},
                capture_output=True, text=True, timeout=15, check=False,
            )
            assert res.returncode == 0, (stager_name, good_id, res.stderr)
        assert download["with"]["artifact-ids"] == "${{ env.COMMIT_ARTIFACT_ID }}", (stager_name, download["with"])
        assert download["with"].get("merge-multiple") in (True, "true"), (stager_name, download["with"])
        assert "name" not in download["with"] and "run_attempt" not in json.dumps(download), (stager_name, download)


def _built_packages(staged: Path, target: str) -> None:
    """What a commit build leg uploads for ``target``: the packages its stager may stage."""
    if target == "termux":
        names = ["deb/hermes-agent_0.33.0_aarch64.deb"]
    elif target.startswith("darwin-"):
        arch = target.split("-")[1]
        names = [f"HermesBundled-0.33.0-mac-{arch}.{ext}" for ext in ("dmg", "zip", "dmg.blockmap", "zip.blockmap")]
    else:
        names = [f"HermesBundled-0.33.0-win-{target.split('-')[1]}.msix"]
    for name in names:
        (staged / name).parent.mkdir(parents=True, exist_ok=True)
        (staged / name).write_bytes(b"package-fixture")


@pytest.mark.parametrize("legacy", ["true", "false"])
@pytest.mark.parametrize("target", [*NATIVE_TARGETS, "termux"])
def test_claim_staging_runs_the_controller_recorder_on_the_built_artifacts(
        tmp_path, target, legacy):
    """Fresh controller staging jobs run only controller modules on the downloaded artifacts."""
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    stager = jobs[commit_claim_stagers(jobs)[target]]
    controller = tmp_path / "controller"
    for module in ("scripts/bundles/release_artifacts.py", "scripts/releases/handoff.py"):
        (controller / module).parent.mkdir(parents=True, exist_ok=True)
        (controller / module).write_text(_STAGING_STUB.format(copy="controller"), encoding="utf-8")
    staged = controller / "staged-artifacts"
    (staged / "deb" if target == "termux" else staged).mkdir(parents=True)
    extra_bin = tmp_path / "bin"
    extra_bin.mkdir()
    _built_packages(staged, target)
    built = {path.relative_to(staged).as_posix() for path in staged.rglob("*") if path.is_file()}
    if target == "darwin-arm64":
        ditto = extra_bin / "ditto"
        ditto.write_text("#!/usr/bin/env bash\nset -e\n[ \"$1\" = -x ] && [ \"$2\" = -k ] && mkdir -p \"$4/Hermes.app\"\n", encoding="utf-8")
        ditto.chmod(0o755)
    receipts = tmp_path / "receipts.jsonl"
    context = {
        "inputs": _candidate_dispatch(COMMIT_TAG),
        "needs": {"validate": {"result": "success", "outputs": {
            "sha": SHA, "channel-build": "", "archive-tag": COMMIT_TAG, "legacy-commit-build": legacy}}},
        "github": {"workspace": str(controller)},
    }
    # The record step, then the R2 upload, in the job's order.
    for step in [s for s in stager["steps"] if any(module in s.get("run", "") for module in (
            "scripts.bundles.release_artifacts record", "scripts.releases.handoff stage"))]:
        replay = {**step, "env": {**stager.get("env", {}), **step.get("env", {}),
                                  "GITHUB_WORKSPACE": str(controller), "STAGING_RECEIPTS": str(receipts),
                                  "PATH": f"{extra_bin}{os.pathsep}{os.environ['PATH']}"}}
        workflow_steps.outputs(replay, context, cwd=controller)

    calls = [json.loads(line) for line in receipts.read_text(encoding="utf-8").splitlines()]
    assert {call["module"] for call in calls} == {"scripts.bundles.release_artifacts", "scripts.releases.handoff"}
    for call in calls:
        assert call["copy"] == "controller", call
        argv = call["argv"]
        for flag in ("--root", "--out"):
            if flag in argv:
                path = Path(call["cwd"], argv[argv.index(flag) + 1]).resolve()
                assert path.is_relative_to(staged.resolve()), (flag, call)
    (record,) = [call for call in calls if call["module"] == "scripts.bundles.release_artifacts"]
    assert ("--legacy-commit-build" in record["argv"]) == (legacy == "true")
    # The upload's patterns select exactly the built packages and the metadata the record step wrote.
    metadata = Path(record["cwd"], record["argv"][record["argv"].index("--out") + 1])
    metadata.write_text("{}", encoding="utf-8")
    (upload,) = [call for call in calls if call["module"] == "scripts.releases.handoff"]
    root = Path(upload["cwd"], upload["argv"][upload["argv"].index("--root") + 1])
    includes = [upload["argv"][i + 1] for i, arg in enumerate(upload["argv"]) if arg == "--include"]
    assert set(handoff._select_files(root, includes)) == built | {metadata.relative_to(staged).as_posix()}


@pytest.mark.parametrize("target", [*NATIVE_TARGETS, "termux"])
def test_claim_staging_reads_the_unreviewed_packages_without_the_r2_secrets(target):
    """Unzipping and recording the build leg's packages runs in a step that holds no secret; the
    R2 credentials reach only the step that uploads what that step recorded."""
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    stager = jobs[commit_claim_stagers(jobs)[target]]
    assert "secrets." not in json.dumps(stager.get("env") or {})
    readers = [step for step in stager["steps"]
               if any(tool in step.get("run", "") for tool in ("release_artifacts record", "ditto", "unzip"))]
    assert readers, target
    for step in readers:
        assert "secrets." not in json.dumps(step), (target, step.get("name"))
    for step in stager["steps"]:
        if "secrets." in json.dumps(step.get("env") or {}):
            commands = [line.strip() for line in step["run"].splitlines() if line.strip()]
            assert commands[0].startswith("root=") and "scripts.releases.handoff stage" in commands[1], (target, step["name"])
            assert len([line for line in commands if not line.startswith("--")]) == 2, (target, step["name"])


# What a build leg that rewrote its own upload could add next to its packages: a sidecar the
# recorder would trust, a metadata file or a package the recorder never reads (Store, another
# arch, a second DMG, a stray blockmap, any of them hidden), a nested package, a blockmap whose
# package isn't there, or a symlink in place of a package or the deb directory.
_PLANTED = {"win32-x64": ("version-info-x64.json", "nested/HermesBundled-0.33.0-win-x64.msix",
                          "Store-HermesBundled-0.33.0-win-x64.msix", "HermesBundled-0.33.0-win-arm64.msix",
                          "<package symlink>"),
            "win32-arm64": ("version-info-arm64.json", "metadata-windows-arm64.json",
                            ".Other-0.33.0-win-arm64.msix"),
            "darwin-arm64": ("metadata-macos-arm64.json", "nested/HermesBundled-0.33.0-mac-arm64.zip",
                             "Other-0.33.0-mac-arm64.dmg", "HermesBundled-0.33.0-mac-x64.dmg", "evil.blockmap",
                             ".Other-0.33.0-mac-arm64.dmg", ".evil.blockmap",
                             "HermesBundled-0.33.0-mac-arm64.dmg.blockmap.blockmap",
                             "Other-0.33.0-mac-arm64.dmg.blockmap", "<package symlink>"),
            "termux": ("metadata-termux-aarch64.json", "deb/nested/hermes-agent_0.33.0_aarch64.deb", "<deb symlink>",
                       "deb/.other_0.33.0_aarch64.deb", "<package symlink>")}


@pytest.mark.parametrize("target,planted", [(t, p) for t, paths in _PLANTED.items() for p in paths])
def test_claim_staging_refuses_anything_but_the_built_packages(tmp_path, target, planted):
    """The build leg ran the claimed code, so its artifact may hold more than its upload step's
    patterns: the stager refuses any other entry before recording or staging anything."""
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    stager = jobs[commit_claim_stagers(jobs)[target]]
    controller = tmp_path / "controller"
    module = controller / "scripts/bundles/release_artifacts.py"
    module.parent.mkdir(parents=True)
    module.write_text(_STAGING_STUB.format(copy="controller"), encoding="utf-8")
    staged = controller / "staged-artifacts"
    _built_packages(staged, target)
    if planted == "<deb symlink>":
        (staged / "deb").rename(tmp_path / "elsewhere")
        (staged / "deb").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    elif planted == "<package symlink>":
        package = min(path for path in staged.rglob("*") if path.is_file())
        package.rename(tmp_path / package.name)
        package.symlink_to(tmp_path / package.name)
    else:
        (staged / planted).parent.mkdir(parents=True, exist_ok=True)
        (staged / planted).write_text("{}", encoding="utf-8")
    receipts = tmp_path / "receipts.jsonl"
    (step,) = [s for s in stager["steps"] if "scripts.bundles.release_artifacts record" in s.get("run", "")]
    replay = {**step, "env": {**stager.get("env", {}), **step.get("env", {}),
                              "GITHUB_WORKSPACE": str(controller), "STAGING_RECEIPTS": str(receipts)}}
    context = {"inputs": _candidate_dispatch(COMMIT_TAG), "github": {"workspace": str(controller)},
               "needs": {"validate": {"result": "success", "outputs": {
                   "sha": SHA, "channel-build": "", "archive-tag": COMMIT_TAG, "legacy-commit-build": "false"}}}}
    with pytest.raises(AssertionError, match="unexpected commit-claim artifact entries"):
        workflow_steps.outputs(replay, context, cwd=controller)
    assert not receipts.exists()


def test_untrusted_commit_legs_disable_persisted_credentials_and_strip_write_scopes():
    """Every build leg executing unreviewed commit code strips git credentials and write scopes."""
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    legs = native_builds(jobs)
    t_legs = termux_builds(jobs)
    expected_perms = {
        legs[("win32-x64", "commit")]: {"contents": "read", "id-token": "write"},
        legs[("win32-arm64", "commit")]: {"contents": "read", "id-token": "write"},
        legs[("darwin-arm64", "commit")]: {"contents": "read"},
        t_legs["commit"]: {"contents": "read", "packages": "read"},
    }
    for job_name, expected in expected_perms.items():
        job = jobs[job_name]
        assert job.get("permissions") == expected, (job_name, job.get("permissions"))
        checkouts = [step for step in job["steps"] if "checkout@" in str(step.get("uses", ""))]
        assert checkouts, job_name
        for step in checkouts:
            assert (step.get("with") or {}).get("persist-credentials") in (False, "false"), (job_name, step)


@pytest.mark.parametrize("legacy_script", [False, True])
def test_build_termux_deb_action_never_saves_caches_or_pushes_ghcr_in_commit_mode(tmp_path, legacy_script):
    """The shared Termux composite action respects save-caches=false and falls back to the pinned base on GHCR miss."""
    from pm.lock import termux_docker_digest

    action = load(ROOT / ".github/actions/build-termux-deb/action.yml")
    steps = action["runs"]["steps"]
    save_steps = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache/save")]
    assert len(save_steps) == 2
    for step in save_steps:
        assert not gate(step["if"], {"save-caches": "false"}, {}, job_if=False), step["name"]
        assert gate(step["if"], {"save-caches": "true"}, {}, job_if=False), step["name"]

    push_step = next(s for s in steps if s.get("id") == "builder_image_push")
    local_step = next(s for s in steps if s.get("id") == "builder_image_local")
    wheelhouse_step = next(s for s in steps if s.get("name") == "Build the wheelhouse")
    assert not gate(push_step["if"], {"push-builder-image": "false"}, {}, job_if=False)
    assert gate(push_step["if"], {"push-builder-image": "true"}, {}, job_if=False)
    assert gate(local_step["if"], {"push-builder-image": "false"}, {}, job_if=False)
    assert not gate(local_step["if"], {"push-builder-image": "true"}, {}, job_if=False)
    assert "GITHUB_TOKEN" not in (local_step.get("env") or {})

    # Replay builder_image_local -> Build the wheelhouse (real termux_build.sh) on a GHCR miss
    # for both current and pre-PR checkouts, verifying docker pull + RepoDigests inspection succeed.
    repo = tmp_path / "repo"
    scripts_dir = repo / "scripts/termux"
    scripts_dir.mkdir(parents=True)
    for name in ("termux-builder.Dockerfile", "termux_build.sh", "build_config.sh", "deb_version.py"):
        shutil.copy2(ROOT / "scripts/termux" / name, scripts_dir / name)
    if legacy_script:
        (scripts_dir / "build_builder_image.sh").write_text("#!/usr/bin/env bash\necho 'legacy script should not run' >&2; exit 88\n", encoding="utf-8")
    else:
        shutil.copy2(ROOT / "scripts/termux/build_builder_image.sh", scripts_dir / "build_builder_image.sh")
    shutil.copytree(ROOT / "pm", repo / "pm", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "scripts/bundles").mkdir(parents=True, exist_ok=True)
    (repo / "scripts/bundles/payload.py").write_text(
        "from pathlib import Path\n"
        "def snapshot(repo, ref, dest):\n"
        "    dest.mkdir(parents=True, exist_ok=True)\n"
        "    (dest / 'pyproject.toml').write_text('[project]\\nname=\"x\"\\nversion=\"0.33.0\"\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (scripts_dir / "wheelhouse_cache.py").write_text(
        "import os, sys\n"
        "with open(os.environ['CACHE_LOG'], 'a', encoding='utf-8') as f: f.write(' '.join(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    (repo / "termux-build/payload/python/data/data/com.termux/files/usr/bin").mkdir(parents=True)
    (repo / "termux-build/payload/python/data/data/com.termux/files/usr/bin/python3.14").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname="x"\nversion="0.33.0"\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "pyproject.toml"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    uname_stub = tools / "uname"
    uname_stub.write_text("#!/usr/bin/env bash\necho aarch64\n", encoding="utf-8")
    uname_stub.chmod(0o755)
    docker_log = tmp_path / "docker.log"
    cache_log = tmp_path / "cache.log"
    expected_base = f"termux/termux-docker@{termux_docker_digest()}"
    docker_stub = tools / "docker"
    docker_stub.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$DOCKER_LOG\"\n"
        "case \"$1\" in\n"
        "  manifest) exit 1 ;;\n"
        "  pull)\n"
        "    [[ \"$2\" == *@sha256:* ]] || { echo \"cannot pull local image $2\" >&2; exit 1; }\n"
        "    exit 0 ;;\n"
        "  image)\n"
        "    # Only registry-pulled digest images carry RepoDigests[0].\n"
        "    img=\"${@: -1}\"\n"
        "    [[ \"$img\" == *@sha256:* ]] || { echo \"no RepoDigests for $img\" >&2; exit 1; }\n"
        "    printf '%s\\n' \"$img\"\n"
        "    exit 0 ;;\n"
        "  build|login|push) echo \"FORBIDDEN docker $1\" >&2; exit 99 ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)
    base_env = {"DOCKER_LOG": str(docker_log), "CACHE_LOG": str(cache_log),
                "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}
    out = workflow_steps.outputs(
        {**local_step, "env": {**local_step.get("env", {}), **base_env}},
        {"github": {"repository_owner": "NousResearch"}},
        cwd=repo,
    )
    assert out["image"] == expected_base, out

    # Now feed builder_image_local's output straight into Build the wheelhouse (commit mode).
    wh_ctx = {
        "inputs": {"build-mode": "commit"},
        "steps": {"builder_image_push": {"outputs": {}}, "builder_image_local": {"outputs": {"image": out["image"]}}},
    }
    wh_env = {
        **wheelhouse_step.get("env", {}), **base_env,
        "HERMES_PAYLOAD_TAG": COMMIT_TAG,
        "HERMES_BUILD_COMMIT": head_sha,
        "HERMES_RELEASE_COMMIT": head_sha,
        "LEGACY_COMMIT_BUILD": "true" if legacy_script else "false",
    }
    workflow_steps.outputs({**wheelhouse_step, "env": wh_env}, wh_ctx, cwd=repo)

    calls = docker_log.read_text(encoding="utf-8").splitlines()
    assert f"pull {expected_base}" in calls, calls
    assert any(c.startswith("image inspect ") and expected_base in c for c in calls), calls
    assert not any(c.startswith(("build ", "login ", "push ")) for c in calls), calls
    assert expected_base in cache_log.read_text(encoding="utf-8")


def test_every_cache_save_step_skips_commit_and_channel_claims():
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    untrusted_cases = (
        _candidate_dispatch(COMMIT_TAG),
        _candidate_dispatch(CHANNEL_TAG),
        DOWNLOADABLE_DISPATCHES["commit"],
        DOWNLOADABLE_DISPATCHES["channel"],
    )
    steps_ctx = {
        "prepare": {"outcome": "success"},
        "mac-signatures": {"outputs": {"cache-matched-key": "different"}},
    }
    save_steps = 0
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            uses = str(step.get("uses", ""))
            is_save = uses.startswith("actions/cache/save") or (
                uses == "./.github/actions/desktop-build-cache"
                and (step.get("with") or {}).get("phase") == "save"
            )
            if not is_save:
                continue
            save_steps += 1
            expr = step.get("if")
            assert expr, f"{job_name}/{step.get('name')} saves cache unconditionally"
            for inputs in untrusted_cases:
                if "hashFiles(" in str(expr) or "matrix.target.label" in str(expr):
                    # Verify the static guard explicitly rejects commit./channel. tags as well as build_commit/channel.
                    assert "!startsWith(inputs.tag, 'commit.')" in str(expr), (job_name, step.get("name"))
                    assert "!startsWith(inputs.tag, 'channel.')" in str(expr), (job_name, step.get("name"))
                    assert "inputs.build_commit == ''" in str(expr), (job_name, step.get("name"))
                else:
                    assert not gate(expr, inputs, {}, job_if=False, steps=steps_ctx), (job_name, step.get("name"))
    assert save_steps >= 6


def test_win32_assembly_cache_uses_exact_key_without_prefix_restore_keys():
    # Both candidate (desktop-release-win32-bundle.yml) and direct-dispatch (desktop-bundled-release.yml)
    # assemblers keep inline post-checkout setup so older maintenance commits without new local actions
    # still check out and assemble; keep their cache, install, and OIDC signing steps in lockstep order.
    tracked_names = {
        "Set up the locked build toolchain",
        "Restore the bundle-assembly caches",
        "Install the locked Windows bundle tooling",
        "Azure login (OIDC)",
        "Mint federated token for the signing dlib",
    }
    shared_sequences: dict[str, list[dict]] = {}
    for workflow_name in ("desktop-release-win32-bundle.yml", "desktop-bundled-release.yml"):
        jobs = _workflow(workflow_name)["jobs"]
        assembler = jobs[universal_assembler(jobs)]
        assert assembler["cache-mode"] == "read", workflow_name
        sequence: list[dict] = []
        for step in assembler["steps"]:
            name = step.get("name")
            if name not in tracked_names:
                continue
            if name == "Restore the bundle-assembly caches":
                assert "win32-assembly-v1-" in step["with"]["key"], workflow_name
                assert "restore-keys" not in step["with"], workflow_name
            if name == "Set up the locked build toolchain":
                assert step["with"]["save-tools-cache"] is False, workflow_name
                assert step["with"]["cache-node"] is False, workflow_name
                # Direct-dispatch gates archive-inputs on disposable inputs; candidate always sets true.
                normalized = {**step, "with": {k: v for k, v in step["with"].items() if k != "archive-inputs"}}
                sequence.append(normalized)
            else:
                sequence.append(step)
        assert {step["name"] for step in sequence} == tracked_names, workflow_name
        shared_sequences[workflow_name] = sequence
    assert shared_sequences["desktop-release-win32-bundle.yml"] == shared_sequences["desktop-bundled-release.yml"]


def test_commit_policy_runs_bundles_and_smoke_only_and_never_touches_release_or_sandbox():
    assert lane_set.COMMIT == frozenset({"windows", "macos-arm64", "smoke"})
    refused = lane_set.POLICY_REFUSED["commit"]
    for forbidden in ("docker", "docker-tests", "ci", "nix", "pm-bundle", "install-e2e",
                      "termux-checks", "windows-live", "upgrade", "windows-store", "linux",
                      "bootstrap-version"):
        assert forbidden in refused, forbidden
        with pytest.raises(ValueError, match="commit"):
            lane_set.select(with_=[forbidden], policy="commit")

    # --with termux is allowed (runs read-only termux-deb-commit, never termux-checks).
    with_termux = lane_set.select(with_=["termux"], policy="commit")
    assert with_termux == frozenset({"windows", "macos-arm64", "smoke", "termux"})
    runs = lane_set.jobs_to_run(with_termux, "commit")
    assert {job for job, active in runs.items() if active} == {
        "archive-inputs",
        "candidates-darwin-arm64", "candidates-win32-arm64", "candidates-win32-x64",
        "candidates-win32-bundle", "candidates-termux",
        "smoke-darwin-arm64", "smoke-win32-arm64", "smoke-win32-x64",
        "candidate-manifest", "publish-commit",
    }

    # Commit concurrency isolates per claim tag; stable/sandbox/reconciler ignore Commit release runs.
    stable_wf = _workflow("stable-release.yml")
    assert evaluate(stable_wf["concurrency"]["group"], {"tag": COMMIT_TAG}, {}) == COMMIT_TAG
    assert evaluate(stable_wf["concurrency"]["group"], {"tag": "v0.33.0"}, {}) == "stable-release"

    pub_wf = _workflow("stable-release-publication.yml")
    commit_wf_run = {"event_name": "workflow_run", "repository": "NousResearch/hermes-agent",
                     "event": {"workflow_run": {
                         "conclusion": "success",
                         "display_title": f"Commit release {COMMIT_TAG}",
                         "head_repository": {"full_name": "NousResearch/hermes-agent"},
                     }}}
    assert not gate(pub_wf["jobs"]["reconcile"]["if"], {}, {}, github=commit_wf_run)
    sandbox_wf = _workflow("sandbox-image.yml")
    assert not gate(sandbox_wf["jobs"]["build"]["if"], {}, {}, github=commit_wf_run)
    # Stable release still passes sandbox-image.yml.
    stable_wf_run = {**commit_wf_run, "event": {"workflow_run": {
        **commit_wf_run["event"]["workflow_run"], "display_title": "Stable release rc.1-v0.33.0",
    }}}
    assert gate(sandbox_wf["jobs"]["build"]["if"], {}, {}, github=stable_wf_run)

    # Desktop store submission never runs on commit claims, and post-build receipt tag step is retired.
    publish_jobs = _workflow("desktop-release-publish.yml")["jobs"]
    store_if = publish_jobs["stable-store"]["if"]
    assert not gate(store_if, {"skip-store": False, "tag": COMMIT_TAG},
                    {"validate": {"result": "success"}})
    desktop = _workflow("desktop-bundled-release.yml")["jobs"]
    assert not any("commit_build receipt" in step.get("run", "")
                   for step in desktop["commit-builds-summary"]["steps"])
    assert desktop["stage-receipt-darwin-arm64"]["cache-mode"] == "read"


@pytest.mark.parametrize("stager_result, selected", [("success", True), ("failure", False), ("skipped", False)])
def test_a_mac_build_that_handed_its_packages_to_the_linux_stager_needs_that_stager(stager_result, selected):
    jobs = _workflow("desktop-bundled-release.yml")["jobs"]
    inputs = _candidate_dispatch("v0.33.0")
    gate = jobs[selection_gates(jobs)["darwin-arm64"]]
    assert "stage-darwin-arm64-release" in gate["needs"]
    needs = {
        **admitted(["validate"]),
        "build-darwin-arm64-release": {"result": "success", "outputs": {"stage-artifact-id": "42"}},
        "stage-darwin-arm64-release": {"result": stager_result},
        "build-darwin-arm64-commit": {"result": "skipped"},
        "stage-commit-darwin-arm64": {"result": "skipped"},
    }
    assert evaluate(gate["env"]["SELECTED_BUILD_SUCCEEDED"], inputs, needs, job_if=False) is selected
