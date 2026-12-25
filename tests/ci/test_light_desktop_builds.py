"""Hermes Light builds beside a canary: signed and smoked, never gating it or touching full Desktop's files."""
import json
import os
import subprocess

import pytest

from scripts.releases import light
from tests.ci.desktop_release_roles import CANARY_TAG, ROOT, SHA, SMOKE_WORKFLOW, evaluate, gate, load, needs_of
from tests.ci.test_commit_build_staging import shell_step
from tests.ci.test_desktop_bundle_smoke import smoke_fetch_script, transport_env
from tests.ci.test_stable_release_graph import ancestors, workflow
from tests.scripts.test_release_r2 import r2_server as r2_server  # noqa: PLC0414 -- the self-alias suppresses F811 for the fixture parameter

LINUX_WORKFLOW = "./.github/workflows/desktop-release-linux.yml"
GATED = ("candidate-manifest", "publish-canary", "acceptance", "publish-bundles", "publication", "complete", "track-canary-red")


def _light():
    return load(ROOT / ".github/workflows/desktop-release-light.yml")


def _runs(job):
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def test_a_light_failure_can_never_reach_a_release_verdict():
    release = workflow("stable-release.yml")["jobs"]
    for name in GATED:
        assert ancestors(release, name).isdisjoint({"candidates-light", "publish-light"}), name
    # Inside the call, only claim admission and the called workflows' own jobs may lack continue-on-error.
    for name, job in _light()["jobs"].items():
        if "uses" not in job and name != "validate":
            assert job.get("continue-on-error") is True, name
        if job.get("uses") == SMOKE_WORKFLOW:
            assert job["with"]["diagnostic"] is True and job["with"]["variant"] == "light", name


def test_only_a_published_canary_with_a_ready_platform_moves_light_feeds():
    job = workflow("stable-release.yml")["jobs"]["publish-light"]
    outputs = {"macos-ready": "false", "windows-ready": "false", "linux-ready": "true"}
    needs = {"admit": {"result": "success", "outputs": {"policy": "canary", "reused": "[]"}},
             "candidates-light": {"result": "success", "outputs": outputs}, "publish-canary": {"result": "success"}}
    assert gate(job["if"], {}, needs)
    assert not gate(job["if"], {}, {**needs, "candidates-light": {"result": "success", "outputs": dict.fromkeys(outputs, "false")}})
    assert not gate(job["if"], {}, {**needs, "publish-canary": {"result": "failure"}})
    assert not gate(job["if"], {}, {**needs, "admit": {"result": "success", "outputs": {"policy": "stable"}}})


def test_a_retry_publishes_the_diagnostic_builds_it_reuses():
    # A reused build's call is skipped, so it hands its feed job no outputs; admission's `reused` stands in for them.
    release = workflow("stable-release.yml")["jobs"]
    calls = ("candidates-light", "candidates-linux-x64", "candidates-linux-arm64")

    def needs(reused):
        admit = {"policy": "canary", "reused": json.dumps(reused)}
        return {"admit": {"result": "success", "outputs": admit}, "publish-canary": {"result": "success"},
                **{call: {"result": "skipped", "outputs": {}} for call in calls}}

    def ready(job, reused):
        """The readiness flags the job would run with that come out true."""
        values = {key: str(evaluate(value, {}, needs(reused), job_if=False)).lower() for key, value in job["env"].items()
                  if key.endswith(("_READY", "_STAGED", "_PASSED", "REUSED"))}
        return {key for key, value in values.items() if value == "true"}

    light_job = release["publish-light"]
    assert gate(light_job["if"], {}, needs(["candidates-light"])) and not gate(light_job["if"], {}, needs([]))
    script = next(step["run"] for step in light_job["steps"] if "releases.light publish" in step.get("run", ""))
    env = dict.fromkeys(("MACOS_READY", "WINDOWS_READY", "LINUX_READY", "REUSED"), "")
    result = subprocess.run(["bash", "-euc", 'python() { echo "$@"; }\n' + script], capture_output=True, text=True, check=True,
                            env={**os.environ, **env, **dict.fromkeys(ready(light_job, ["candidates-light"]), "true")})
    assert result.stdout.split("--ready")[1].split() == ["macos", "windows", "linux"]

    linux_job = release["publish-linux-updater"]
    assert ready(linux_job, ["candidates-linux-x64"]) == {"LINUX_X64_STAGED", "LINUX_X64_SMOKE_PASSED"}
    assert ready(linux_job, ["candidates-linux-arm64"]) == {"LINUX_ARM64_STAGED", "LINUX_ARM64_SMOKE_PASSED"}


def test_every_light_target_is_built_staged_and_smoked():
    jobs = _light()["jobs"]
    linux = {job["with"]["arch"] for job in jobs.values() if job.get("uses") == LINUX_WORKFLOW and job["with"]["variant"] == "light"}
    windows = {f"win32-{row['arch']}" for row in jobs["build-win32"]["strategy"]["matrix"]["include"]}
    staged = {f"linux-{arch}" for arch in linux} | windows | {
        target for target in ("darwin-arm64", "windows-universal")
        if any(f"stage --target {target} " in _runs(job) for job in jobs.values())}
    assert staged == set(light.TARGETS)
    smoked = {f"{job['with']['platform']}-{job['with']['arch']}" for job in jobs.values() if job.get("uses") == SMOKE_WORKFLOW}
    assert smoked | {f"linux-{arch}" for arch in linux} == set(light.TARGETS) - {"windows-universal"}


def test_smokes_wait_for_a_staged_package_because_a_failed_build_still_reports_success():
    jobs = _light()["jobs"]
    for name, job in jobs.items():
        if job.get("uses") != SMOKE_WORKFLOW:
            continue
        (producer,) = [need for need in needs_of(job) if need != "validate"]
        needs = {"validate": {"result": "success"}, producer: {"result": "success", "outputs": {"staged": "success"}}}
        assert gate(job["if"], {"skip-tests": False}, needs), name
        assert not gate(job["if"], {"skip-tests": True}, needs), name
        for outcome in ("failure", "skipped", ""):
            assert not gate(job["if"], {"skip-tests": False}, {**needs, producer: {"result": "success", "outputs": {"staged": outcome}}}), (name, outcome)
    bundle = jobs["assemble-win32-bundle"]["if"]
    both = {"staged-x64": "true", "staged-arm64": "true"}
    assert gate(bundle, {}, {"build-win32": {"result": "success", "outputs": both}})
    for missing in both:
        assert not gate(bundle, {}, {"build-win32": {"result": "success", "outputs": {**both, missing: ""}}})


def test_light_never_saves_full_desktops_dependency_cache():
    # A Light preparation holds a subset of the inputs; saved under the shared key it would replace the whole set.
    for name, job in _light()["jobs"].items():
        phases = [step["with"]["phase"] for step in job.get("steps", []) if step.get("uses") == "./.github/actions/desktop-build-cache"]
        assert phases in ([], ["restore"]), name
    for name, job in load(ROOT / ".github/workflows/desktop-release-linux.yml")["jobs"].items():
        for step in job.get("steps", []):
            if step.get("with", {}).get("phase") != "save":
                continue
            prepared = {"prepare": {"outcome": "success"}}
            inputs = {"tag": CANARY_TAG, "variant": "bundled"}
            assert gate(step["if"], inputs, {}, job_if=False, steps=prepared), name
            assert not gate(step["if"], {**inputs, "variant": "light"}, {}, job_if=False, steps=prepared), name


@pytest.mark.parametrize("platform,arch,fmt,target,suffix", [
    ("linux", "x64", "appimage", "linux-x64", "linux-x86_64.AppImage"),
    ("linux", "arm64", "appimage", "linux-arm64", "linux-arm64.AppImage"),
    ("darwin", "arm64", "dmg", "darwin-arm64", "mac-arm64.dmg"),
    ("win32", "x64", "msixbundle", "windows-universal", "win.msixbundle"),
])
def test_the_light_smoke_fetches_light_from_an_archive_that_also_holds_full_desktop(
        tmp_path, r2_server, platform, arch, fmt, target, suffix):
    env = transport_env(tmp_path, r2_server)
    names = {"light": f"HermesLight-0.28.0-{suffix}", "bundled": f"HermesBundled-0.28.0-{suffix}"}
    for variant, name in names.items():
        root = tmp_path / variant
        root.mkdir()
        (root / name).write_bytes(variant.encode())
        stage = f"python -m scripts.releases.handoff stage --tag {CANARY_TAG} --commit {SHA} " \
                f"--name {'light-' if variant == 'light' else ''}{target} --root '{root}' --include '{name}'"
        result = shell_step(tmp_path, r2_server, "", "", env, script=stage)
        assert result.returncode == 0, result.stdout + result.stderr
    result = shell_step(tmp_path, r2_server, "", "", {**env, "PLATFORM": platform, "ARCH": arch, "FORMAT": fmt, "VARIANT": "light"},
                        script=smoke_fetch_script())
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "output").read_text(encoding="utf-8").strip().endswith(names["light"])
