"""Hermes Light builds beside a canary: signed and smoked, never gating it or touching full Desktop's files."""
import json
import os
import subprocess

import pytest

from scripts.releases import light
from scripts.releases.lanes import CANARY, flags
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


def _publish_light(outputs, *, result="success", policy="canary", canary="success", lanes=CANARY, reused=()):
    """Whether publish-light runs after these results, and the platforms it would then publish."""
    job = workflow("stable-release.yml")["jobs"]["publish-light"]
    admit = {"policy": policy, "lanes": json.dumps(flags(lanes)), "reused": json.dumps(list(reused))}
    needs = {"admit": {"result": "success", "outputs": admit}, "publish-canary": {"result": canary},
             "candidates-light": {"result": result, "outputs": outputs}}
    env = {key: str(evaluate(value, {}, needs, job_if=False)).lower() for key, value in job["env"].items()
           if key.endswith("_READY") or key == "REUSED"}
    script = next(step["run"] for step in job["steps"] if "releases.light publish" in step.get("run", ""))
    ran = subprocess.run(["bash", "-euc", 'python() { echo "$@"; }\n' + script], capture_output=True, text=True, check=True,
                         env={**os.environ, **env})
    return gate(job["if"], {}, needs), ran.stdout.split("--ready")[1].split()


def test_light_publishes_only_ready_platforms_and_only_after_the_canary():
    outputs = {"macos-ready": "false", "windows-ready": "false", "linux-ready": "true"}
    assert _publish_light(outputs) == (True, ["linux"])
    # With nothing ready it still runs: a retry rendered the canary page again, without Light's live downloads.
    assert _publish_light(dict.fromkeys(outputs, "false")) == (True, [])
    assert _publish_light({}, result="failure") == (True, [])
    for held in ({"canary": "failure"}, {"policy": "stable"}, {"lanes": CANARY - {"light"}}):
        assert not _publish_light(outputs, **held)[0], held


def test_a_retry_publishes_the_diagnostic_builds_it_reuses():
    # A reused build's call is skipped, so it hands its feed job no outputs; admission's `reused` stands in for them.
    assert _publish_light({}, result="skipped", reused=["candidates-light"]) == (True, ["macos", "windows", "linux"])

    job = workflow("stable-release.yml")["jobs"]["publish-linux-updater"]
    for arch in ("x64", "arm64"):
        call = f"candidates-linux-{arch}"
        needs = {"admit": {"result": "success", "outputs": {"policy": "canary", "reused": json.dumps([call])}},
                 "publish-canary": {"result": "success"},
                 **{f"candidates-linux-{one}": {"result": "skipped", "outputs": {}} for one in ("x64", "arm64")}}
        proven = {key for key, value in job["env"].items() if key.startswith("LINUX_") and evaluate(value, {}, needs, job_if=False) is True}
        assert proven == {f"LINUX_{arch.upper()}_STAGED", f"LINUX_{arch.upper()}_SMOKE_PASSED"}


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


def test_macos_is_ready_only_when_the_download_and_the_update_package_both_pass():
    # People download the DMG, but updates install the ZIP: a feed may not serve one nothing has launched.
    light_workflow = _light()
    smokes = {job["with"]["format"]: name for name, job in light_workflow["jobs"].items()
              if job.get("uses") == SMOKE_WORKFLOW and job["with"]["platform"] == "darwin"}
    assert set(smokes) == {"dmg", "zip"}
    ready = light_workflow[True]["workflow_call"]["outputs"]["macos-ready"]["value"].replace("jobs.", "needs.")
    for failed in (None, *smokes.values()):
        jobs = {name: {"result": "success", "outputs": {"smoke-passed": "false" if name == failed else "true"}} for name in smokes.values()}
        # The evaluator rewrites true to True, inside strings too.
        assert evaluate(ready, {}, jobs, job_if=False).lower() == ("false" if failed else "true"), failed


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
