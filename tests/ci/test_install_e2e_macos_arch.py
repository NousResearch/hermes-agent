"""install-e2e's macOS packaged arm refuses an Intel bundle pair before any setup.

The arm runs on an Apple Silicon runner and no Intel macOS bundle ships, so an
x64 pair would otherwise get as far as app launch (or Rosetta) before failing.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import hermes_yaml
import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "install-e2e-macos-bundled.yml"


def _bundled_job() -> dict:
    jobs = hermes_yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (job,) = [job for job in jobs.values()
              if "packaged-app" in str(job.get("if", "")) and "open-app-update" in str(job.get("if", ""))]
    return job


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("arch,refused", [("arm64", False), ("x64", True), ("", True)])
def test_the_packaged_arm_refuses_a_non_arm64_bundle_before_setup(arch, refused):
    steps = _bundled_job()["steps"]
    first = steps[0]
    # The gate runs before checkout, toolchain setup and the installer.
    assert "uses" not in first
    assert first["env"]["BUNDLE_ARCH"] == "${{ inputs.bundle-arch }}"
    ran = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", first["run"]], env={"BUNDLE_ARCH": arch},
                         capture_output=True, text=True, encoding="utf-8", check=False)
    assert (ran.returncode != 0) is refused, ran.stdout + ran.stderr
    if refused:
        assert "unsupported macOS bundle architecture" in ran.stdout


@pytest.mark.platforms("posix")
def test_install_e2e_normalizes_legacy_three_key_matrix_into_macos_gui(tmp_path):
    import json
    import os

    install_wf = hermes_yaml.safe_load((ROOT / ".github" / "workflows" / "install-e2e.yml").read_text(encoding="utf-8"))
    gen_step = next(s for s in install_wf["jobs"]["generate-matrix"]["steps"] if s.get("id") == "gen")
    legacy_payload = {
        "linux": {"include": [{"name": "linux: a", "install_method": "installer-script"}]},
        "windows": {"include": [{"name": "windows: b", "install_method": "installer-script"}]},
        "macos": {
            "include": [
                {"name": "macos: cli", "install_method": "installer-script"},
                {"name": "macos: gui", "install_method": "desktop-installer@latest"},
            ]
        },
    }
    fake_script = tmp_path / "scripts" / "sandbox" / "generate-e2e-matrix.mjs"
    fake_script.parent.mkdir(parents=True)
    fake_script.write_text(
        f"if (process.argv.includes('markdown')) {{ console.log('| leg |'); }} "
        f"else {{ console.log({json.dumps(json.dumps(legacy_payload))}); }}\n",
        encoding="utf-8",
    )
    gh_out = tmp_path / "out.txt"
    gh_sum = tmp_path / "sum.md"
    gh_out.write_text("", encoding="utf-8")
    gh_sum.write_text("", encoding="utf-8")
    script = gen_step["run"].replace("${{ needs.pick-releases.outputs.tags }}", "[]")
    env = {**os.environ, "ROUTE": "all", "GITHUB_OUTPUT": str(gh_out), "GITHUB_STEP_SUMMARY": str(gh_sum)}
    ran = subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=False)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    outputs = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines() if "=" in line)
    assert [e["name"] for e in json.loads(outputs["macos"])["include"]] == ["macos: cli"]
    assert [e["name"] for e in json.loads(outputs["macos_gui"])["include"]] == ["macos: gui"]
    assert outputs["macos-legs"] == "1"
    assert outputs["macos_gui-legs"] == "1"
