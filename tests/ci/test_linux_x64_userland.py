"""Preparation must not fall through to Jammy's unpatched system Python."""
import os
from pathlib import Path
import shlex
import subprocess

import pytest

from tests.ci.desktop_release_roles import workflow_jobs


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_linux_workflow_shell_selects_the_right_userland(tmp_path, target):
    job = workflow_jobs("desktop-release-linux.yml")[f"build-{target}"]
    # GitHub validates step shells before a matrix row exists. The runner passes
    # the step body as a file; it does not expand matrix expressions here.
    for step in job["steps"]:
        assert "${{" not in step.get("shell", ""), step.get("name")
    shell = next(step["shell"] for step in job["steps"] if step.get("name") == "Build and package")
    step_file = tmp_path / "step with spaces.sh"
    step_file.write_text("printf 'native arm step\\n'\nfalse | true\n", encoding="utf-8")
    row, = job["strategy"]["matrix"]["target"]
    env = {k: v.replace("${{ matrix.target.label }}", row["label"]) for k, v in job["env"].items()}
    result = subprocess.run([arg.replace("{0}", str(step_file)) for arg in shlex.split(shell)],
                            env={**os.environ, **env, "GITHUB_WORKSPACE": str(tmp_path),
                                 "GITHUB_ENV": str(tmp_path / "env"), "GITHUB_PATH": str(tmp_path / "paths"),
                                 "HERMES_NODE": "", "HERMES_PYTHON": "", "X64_BOOTSTRAP_PYTHON": ""},
                            capture_output=True, text=True, check=False)
    assert result.returncode != 0
    if target == "linux-arm64":
        assert result.stdout.strip() == "native arm step"
    else:
        assert result.stdout == "" and "Missing PM x64 bootstrap Python" in result.stderr


@pytest.mark.platforms("linux")
def test_build_requires_a_real_bootstrap_before_launching_docker(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/ci/linux_x64_userland.sh"
    launcher = tmp_path / "docker"
    launcher.write_text("#!/bin/sh\nexit 0\n")
    launcher.chmod(0o755)
    step = tmp_path / "prepare.sh"
    step.touch()
    result = subprocess.run(["bash", script, "build", step], capture_output=True, text=True, check=False,
                            env={"GITHUB_WORKSPACE": str(tmp_path), "GITHUB_PATH": str(tmp_path / "paths"),
                                 "GITHUB_ENV": str(tmp_path / "env"), "PATH": f"{tmp_path}:/usr/bin:/bin",
                                 "X64_FLOOR_IMAGE": "floor", "X64_BUILDER_IMAGE": "builder",
                                 "X64_BOOTSTRAP_PYTHON": str(tmp_path / "missing" / "python3")})
    assert result.returncode != 0
    assert "bootstrap" in result.stderr.lower()


@pytest.mark.platforms("linux")
def test_build_forwards_r2_public_url_without_leaking_r2_secrets(tmp_path):
    import json
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts/ci/linux_x64_userland.sh"
    log = tmp_path / "docker-build.jsonl"
    launcher = tmp_path / "docker"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['DOCKER_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    launcher.chmod(0o755)
    bootstrap_py = tmp_path / "bootstrap-python3"
    bootstrap_py.write_text("#!/bin/sh\nexit 0\n")
    bootstrap_py.chmod(0o755)
    step = tmp_path / "build-step.sh"
    step.write_text("echo ok\n", encoding="utf-8")

    result = subprocess.run(
        ["bash", script, "build", step], capture_output=True, text=True, check=False,
        env={
            "GITHUB_WORKSPACE": str(tmp_path),
            "GITHUB_PATH": str(tmp_path / "paths"),
            "GITHUB_ENV": str(tmp_path / "env"),
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "X64_BUILDER_IMAGE": "builder-img",
            "X64_BOOTSTRAP_PYTHON": str(bootstrap_py),
            "CLOUDFLARE_R2_PUBLIC_URL": "https://hermes-assets.nousresearch.com/",
            "CLOUDFLARE_R2_ACCOUNT_ID": "acct-secret",
            "CLOUDFLARE_R2_ACCESS_KEY_ID": "key-secret",
            "CLOUDFLARE_R2_SECRET_ACCESS_KEY": "super-secret",
            "DOCKER_LOG": str(log),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1
    argv = calls[0]
    forwarded = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--env" and i + 1 < len(argv)]
    assert "CLOUDFLARE_R2_PUBLIC_URL" in forwarded
    for secret in ("CLOUDFLARE_R2_ACCOUNT_ID", "CLOUDFLARE_R2_ACCESS_KEY_ID", "CLOUDFLARE_R2_SECRET_ACCESS_KEY"):
        assert all(not entry.startswith(secret) for entry in forwarded), f"secret leaked into x64 container: {secret}"


@pytest.mark.platforms("linux")
def test_build_mounts_the_checkout_object_alternates_read_only(tmp_path):
    """A borrowed object store must reach the container, or blob reads fetch from the network."""
    import json
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts/ci/linux_x64_userland.sh"
    log = tmp_path / "docker-calls.jsonl"
    launcher = tmp_path / "docker"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['DOCKER_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    launcher.chmod(0o755)
    bootstrap_py = tmp_path / "bootstrap-python3"
    bootstrap_py.write_text("#!/bin/sh\nexit 0\n")
    bootstrap_py.chmod(0o755)
    step = tmp_path / "build-step.sh"
    step.write_text("echo ok\n", encoding="utf-8")
    workspace = tmp_path / "work"
    mirror = tmp_path / "mirror.git/objects"
    shared = tmp_path / "shared.git/objects"
    for store in (workspace / ".git/objects/info", mirror / "info", shared):
        store.mkdir(parents=True)
    # No trailing newline on the last entry; relative and missing stores are not mounted.
    (workspace / ".git/objects/info/alternates").write_text(
        f"{mirror}\n../relative/objects\n{tmp_path / 'missing/objects'}", encoding="utf-8")
    (mirror / "info/alternates").write_text(f"{shared}\n", encoding="utf-8")

    result = subprocess.run(
        ["bash", script, "build", step], capture_output=True, text=True, check=False,
        env={"GITHUB_WORKSPACE": str(workspace), "GITHUB_PATH": str(tmp_path / "paths"),
             "GITHUB_ENV": str(tmp_path / "env"), "PATH": f"{tmp_path}:/usr/bin:/bin",
             "X64_BUILDER_IMAGE": "builder-img", "X64_BOOTSTRAP_PYTHON": str(bootstrap_py),
             "DOCKER_LOG": str(log)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    argv, = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    volumes = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--volume"]
    stores = [v for v in volumes if v.endswith(":ro")]
    assert stores == [f"{mirror}:{mirror}:ro", f"{shared}:{shared}:ro"]


@pytest.mark.platforms("linux")
def test_accept_forwards_appimage_digest_to_checks_worker(tmp_path):
    import hashlib
    import json
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts/ci/linux_x64_userland.sh"
    release = tmp_path / "apps/desktop/release"
    release.mkdir(parents=True)
    appimage = release / "HermesBundled-0.1.0-linux-x64.AppImage"
    payload = b"AppImage-fixture-bytes"
    appimage.write_bytes(payload)
    expected_digest = hashlib.sha256(payload).hexdigest()

    log = tmp_path / "docker-calls.jsonl"
    launcher = tmp_path / "docker"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['DOCKER_LOG'], 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    launcher.chmod(0o755)
    result = subprocess.run(
        ["bash", script, "accept"], capture_output=True, text=True, check=False,
        env={"GITHUB_WORKSPACE": str(tmp_path), "PATH": f"{tmp_path}:/usr/bin:/bin",
             "X64_FLOOR_IMAGE": "floor-img", "X64_GPU_IMAGE": "gpu-img",
             "DOCKER_LOG": str(log)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    for call, ubuntu in zip(calls, ("22.04", "24.04")):
        bash_idx = call.index("-ec")
        inner_cmd = call[bash_idx + 1]
        assert 'python3 -I /checks.py "$ubuntu" "$digest"' in inner_cmd
        assert call[bash_idx + 2:bash_idx + 5] == ["bash", ubuntu, expected_digest]
