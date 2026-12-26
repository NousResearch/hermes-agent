"""The Linux AppImage builds run on tag builds only and stage to the tag archive, never to a feed."""
import json
import os
import re
import subprocess

import hermes_yaml
import pytest

from scripts.releases.job_groups import DIAGNOSTIC_JOBS, phase_jobs
from tests.ci.desktop_release_roles import (
    CANARY_TAG, ROOT, SHA, admitted, gate, linux_builds,
    linux_smoke_callers, load, needs_of, phase_result,
)
from tests.ci.test_commit_build_staging import shell_step
from tests.ci.test_desktop_release_tag_admission import _workflow
from tests.scripts.test_release_r2 import r2_server


def _linux_workflow():
    return load(ROOT / ".github/workflows/desktop-release-linux.yml")


def _stage_step(job):
    (step,) = [step for step in job["steps"] if "scripts.releases.handoff stage" in step.get("run", "")]
    return step


# ALSA's runtime is libasound2 on 22.04; 24.04 renamed it libasound2t64 and
# left libasound2 a virtual package that apt refuses to pick a provider for.
_ALSA = {"ubuntu:22.04": "libasound2", "ubuntu:24.04": "libasound2t64"}


def _run_userland(tmp_path, target, env, stubs=("apt-get", "ln", "git")):
    """Run the job's "Install the build userland" script with ``stubs`` recording instead of acting."""
    jobs = _linux_workflow()["jobs"]
    job = jobs[linux_builds(jobs)[target]]
    (row,) = job["strategy"]["matrix"]["target"]
    steps = job["steps"]
    prepare = next(i for i, step in enumerate(steps) if step.get("id") == "prepare")
    (step,) = [step for step in steps[:prepare] if step.get("name") == "Install the build userland"]
    step_env = {key: re.sub(r"\$\{\{\s*matrix\.target\.(\w+)\s*\}\}", lambda m: row[m[1]], value)
                for key, value in step.get("env", {}).items()}
    bin_dir, installed = tmp_path / "bin", tmp_path / "installed"
    bin_dir.mkdir()
    installed.touch()
    for name in stubs:
        (bin_dir / name).write_text(
            '#!/bin/sh\nif [ "$1" = install ]; then printf "%s\\n" "$@" >> "$INSTALLED"; fi\n', encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    result = subprocess.run(["bash", "-e", "-c", step["run"]], capture_output=True, text=True, check=False,
                            env={**env, **step_env, "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
                                 "INSTALLED": str(installed)})
    assert result.returncode == 0, result.stdout + result.stderr
    return row, set(installed.read_text(encoding="utf-8").split())


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_linux_userland_can_load_electron(tmp_path, target):
    """Preparation's native probe starts the downloaded Electron, which won't load without its libraries."""
    row, packages = _run_userland(tmp_path, target, dict(os.environ))
    assert {"libgtk-3-0", "libnss3", "libgbm1", _ALSA[row["image"]]} <= packages, packages


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_linux_userland_can_load_cua_driver(tmp_path, target):
    """PM runs cua-driver --version during staging, before the separate smoke job."""
    _, packages = _run_userland(tmp_path, target, dict(os.environ))
    assert {"libxkbcommon0", "libxtst6"} <= packages


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_linux_userland_can_compile_the_x11_hud_helper(tmp_path, target):
    _, packages = _run_userland(tmp_path, target, dict(os.environ))
    assert {"build-essential", "libx11-dev", "libxi-dev"} <= packages


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_linux_userland_supplies_the_native_cache_identity_probes(tmp_path, target):
    _, packages = _run_userland(tmp_path, target, dict(os.environ))
    assert {"rustc", "build-essential"} <= packages


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_linux_checkout_exemption_survives_the_preparation_home(tmp_path, target):
    """The checkout is the runner's uid, not the container's root, and preparation runs git there under its own HOME."""
    from scripts.bundles.desktop_toolchain import bootstrap_environment

    env = {key: value for key, value in os.environ.items()
           if key not in {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"}}
    env.update(HOME=str(tmp_path / "container-home"), GIT_CONFIG_SYSTEM=str(tmp_path / "etc-gitconfig"))
    (tmp_path / "container-home").mkdir()
    _run_userland(tmp_path, target, env, stubs=("apt-get", "ln"))

    worker = bootstrap_environment(tmp_path / "source", tmp_path / "work", tmp_path / "cache", env)
    assert worker["HOME"] != env["HOME"]
    exempt = subprocess.run(["git", "config", "--get-all", "safe.directory"], capture_output=True, text=True,
                            check=False, cwd=tmp_path, env=worker)
    assert "*" in exempt.stdout.split(), exempt.stderr


def test_linux_builds_run_for_candidate_phase_only():
    jobs = _linux_workflow()["jobs"]
    builds = linux_builds(jobs)
    smokes = linux_smoke_callers(jobs)
    assert set(builds.values()) | set(smokes.values()) == DIAGNOSTIC_JOBS
    for target, name in builds.items():
        job, needs = jobs[name], admitted(["validate"])
        assert gate(job["if"], {"tag": CANARY_TAG}, needs) is True, name
        for bad_tag in ("commit.20261026T180000Z-v0.33.0", "channel.20261026T180000Z-v0.33.0"):
            assert not gate(job["if"], {"tag": bad_tag}, needs), (name, bad_tag)
        needs["validate"]["outputs"][target] = "false"
        assert not gate(job["if"], {"tag": CANARY_TAG}, needs)


def test_linux_smokes_are_diagnostic_and_require_a_staged_candidate():
    jobs = _linux_workflow()["jobs"]
    builds = linux_builds(jobs)
    smokes = linux_smoke_callers(jobs)
    bundled_jobs = _workflow()["jobs"]
    verdict = phase_result(bundled_jobs)
    verdict_needs = set(needs_of(bundled_jobs[verdict]))
    assert not (set(smokes.values()) & verdict_needs)
    for phase in ("candidate", "publish"):
        assert not (set(smokes.values()) & set(phase_jobs({"linux-x64": True, "linux-arm64": True}, phase)))

    smoke_wf = hermes_yaml.safe_load((ROOT / ".github/workflows/desktop-bundle-smoke.yml").read_text(encoding="utf-8-sig"))
    smoke_job_def = smoke_wf["jobs"]["smoke"]
    assert smoke_job_def["continue-on-error"] == "${{ inputs.diagnostic == true }}"

    for target, smoke_name in smokes.items():
        build_name = builds[target]
        build_job, smoke_job = jobs[build_name], jobs[smoke_name]
        assert build_job.get("outputs", {}).get("staged") == "${{ steps.stage.outcome }}"
        assert _stage_step(build_job).get("id") == "stage"
        assert smoke_job["with"]["diagnostic"] is True
        assert smoke_job["with"]["format"] == "appimage"
        assert set(needs_of(smoke_job)) == {"validate", build_name}

        base_needs = admitted(["validate", build_name])
        base_needs[build_name]["outputs"] = {"staged": "success"}
        candidate = {"tag": CANARY_TAG, "skip-tests": False}
        assert gate(smoke_job["if"], candidate, base_needs)
        assert not gate(smoke_job["if"], {**candidate, "skip-tests": True}, base_needs)
        for bad_tag in ("commit.20261026T180000Z-v0.33.0", "channel.20261026T180000Z-v0.33.0"):
            assert not gate(smoke_job["if"], {"tag": bad_tag, "skip-tests": False}, base_needs)

        # continue-on-error on the build keeps result == 'success', so staged must gate smoke.
        unstage = {**base_needs, build_name: {"result": "success", "outputs": {"staged": "skipped"}}}
        assert not gate(smoke_job["if"], candidate, unstage)
        failed_stage = {**base_needs, build_name: {"result": "success", "outputs": {"staged": "failure"}}}
        assert not gate(smoke_job["if"], candidate, failed_stage)
        deselected = admitted(["validate", build_name])
        deselected["validate"]["outputs"][target] = "false"
        deselected[build_name]["outputs"] = {"staged": "success"}
        assert not gate(smoke_job["if"], candidate, deselected)


@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
@pytest.mark.parametrize("case", ["configured-with-feed", "configured-missing-feed", "configured-wrong-feed", "unconfigured-no-feed"])
def test_linux_stage_archives_the_appimage_under_its_tag_only(tmp_path, r2_server, target, case):  # health: allow F811 -- pytest injects the imported r2_server fixture by parameter name
    jobs = _linux_workflow()["jobs"]
    step = _stage_step(jobs[linux_builds(jobs)[target]])

    arch = target.removeprefix("linux-")
    release = tmp_path / "apps/desktop/release"
    unpacked = release / f"linux-{arch}-unpacked/resources/agent-payload"
    unpacked.mkdir(parents=True)
    (unpacked / "manifest.json").write_text("{}")
    from hermes_cli.update_channel import release_version

    image = release / f"HermesBundled-{release_version(CANARY_TAG)}-linux-{arch}.AppImage"
    image.write_bytes(b"AppImage transport fixture")
    (release / "builder-debug.yml").write_text("unstaged: true\n")
    expected_feed = "canary-linux.yml" if arch == "x64" else "canary-linux-arm64.yml"
    wrong_feed = "canary-linux-arm64.yml" if arch == "x64" else "canary-linux.yml"
    staged = {image.name}
    if case == "configured-with-feed":
        (release / expected_feed).write_text("version: fixture\n")
        staged.add(expected_feed)
    elif case == "configured-wrong-feed":
        (release / wrong_feed).write_text("version: fixture\n")

    public_url = "" if case == "unconfigured-no-feed" else f"http://127.0.0.1:{r2_server.server_port}/hermes-releases"
    env = {
        "HERMES_PAYLOAD_TAG": CANARY_TAG, "HERMES_ARCHIVE_TAG": CANARY_TAG, "RELEASE_COMMIT": SHA,
        "TARGET": target, "CLOUDFLARE_R2_PUBLIC_URL": public_url, "CLOUDFLARE_R2_ACCOUNT_ID": "loopback",
        "CLOUDFLARE_R2_ACCESS_KEY_ID": "test-inert", "CLOUDFLARE_R2_SECRET_ACCESS_KEY": "test-inert",
        "CLOUDFLARE_R2_BUCKET": "hermes-releases",
    }
    result = shell_step(tmp_path, r2_server, "", "", env, script=step["run"])

    if case in {"configured-missing-feed", "configured-wrong-feed"}:
        assert result.returncode != 0
        assert expected_feed in (result.stdout + result.stderr)
        assert r2_server.store == {}
        return

    assert result.returncode == 0, result.stdout + result.stderr

    prefix = f"releases/tag/{CANARY_TAG}/"
    receipt = json.loads(r2_server.store[f"{prefix}handoff-{target}.json"][0])
    assert (receipt["tag"], receipt["commit"], receipt["name"]) == (CANARY_TAG, SHA, target)
    assert {row["path"] for row in receipt["files"]} == staged
    assert set(r2_server.store) == {prefix + path for path in staged | {f"handoff-{target}.json"}}

    # A retry after a red smoke rebuilds with other bytes; the staged ones stand, so the smoke can run again.
    before = dict(r2_server.store)
    image.write_bytes(b"rebuilt with another builtAt")
    again = shell_step(tmp_path, r2_server, "", "", env, script=step["run"])
    assert again.returncode == 0, again.stdout + again.stderr
    assert r2_server.store == before


def test_linux_smoke_verdict_and_outputs_do_not_trust_continue_on_error(tmp_path):
    """A diagnostic smoke's continue-on-error keeps job result == 'success'; only the positive verdict step grants smoke-passed."""
    smoke_wf = hermes_yaml.safe_load((ROOT / ".github/workflows/desktop-bundle-smoke.yml").read_text(encoding="utf-8-sig"))
    smoke_job = smoke_wf["jobs"]["smoke"]
    (verdict_step,) = [step for step in smoke_job["steps"] if step.get("id") == "verdict"]
    assert verdict_step.get("if") == "success()"
    assert smoke_job["outputs"]["smoke-passed"] == "${{ steps.verdict.outputs.passed == 'true' && 'true' || 'false' }}"
    smoke_on = smoke_wf.get("on", smoke_wf.get(True))
    assert "smoke-passed" in smoke_on["workflow_call"]["outputs"]

    # Run the real verdict step script with both success and non-success chat outcomes.
    for outcome, expected in (("success", "passed=true\n"), ("failure", ""), ("skipped", "")):
        gh_out = tmp_path / f"out-{outcome}"
        gh_out.write_text("", encoding="utf-8")
        proc = subprocess.run(
            ["bash", "-e", "-c", verdict_step["run"]],
            env={**os.environ, "CHAT_OUTCOME": outcome, "GITHUB_OUTPUT": str(gh_out)},
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert gh_out.read_text(encoding="utf-8") == expected

    # Workflow_call outputs on desktop-release-linux.yml must propagate both staged and smoke-passed per arch.
    linux_wf = _linux_workflow()
    linux_outputs = linux_wf.get("on", linux_wf.get(True))["workflow_call"]["outputs"]
    for arch in ("x64", "arm64"):
        assert f"linux-{arch}-staged" in linux_outputs
        assert f"linux-{arch}-smoke-passed" in linux_outputs
        assert f"jobs.build-linux-{arch}.outputs.staged == 'success'" in linux_outputs[f"linux-{arch}-staged"]["value"]
        assert f"jobs.smoke-linux-{arch}.outputs.smoke-passed == 'true'" in linux_outputs[f"linux-{arch}-smoke-passed"]["value"]
