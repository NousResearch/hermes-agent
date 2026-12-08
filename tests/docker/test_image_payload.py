"""The image's non-root runtime uses its staged tools and generated assets."""
from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.docker.conftest import docker_exec, wait_for_container_ready


def test_python_uses_pm_interpreter_as_runtime_user(built_image: str) -> None:
    probe = """
from pathlib import Path
import sys
from pm.lock import Facts
from pm.registry import get_package
from pm.store import current_target

store = Path('/opt/hermes/tools')
assert not list(store.glob('fetch-*')), 'completed download archives must not ship'
fact = Facts(store / 'facts.json').get('python')
expected = get_package('python').binary(store / fact['entry'], current_target())
assert Path(sys._base_executable).resolve() == expected.resolve()
import hermes_yaml as yaml
print('PM interpreter and application dependencies load as hermes')
"""
    result = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--user", "hermes",
         "--entrypoint", "/opt/hermes/.venv/bin/python", built_image, "-c", probe],
        capture_output=True, text=True, timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_ships_generated_icon_without_build_environment(built_image: str) -> None:
    probe = """
from pathlib import Path
from PIL import Image

with Image.open('/opt/hermes/hermes_cli/web_dist/favicon.ico') as image:
    image.load()
    assert image.width > 0 and image.height > 0
assert not Path('/opt/hermes/node_modules/vite').exists()
assert not Path('/opt/hermes/node_modules/esbuild').exists()
assert Path('/opt/hermes/node_modules/typescript/bin/tsc').is_file()
"""
    result = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--user", "hermes",
         "--entrypoint", "/opt/hermes/.venv/bin/python", built_image, "-c", probe],
        capture_output=True, text=True, timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def fresh_data_container(built_image: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """The image booted through its entrypoint with an empty host dir bind-mounted
    over /opt/data, so nothing staged under the image's own /opt/data survives."""
    host_data = tmp_path_factory.mktemp("opt-data")
    name = "hermes-test-pnpm-fresh-data"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
    subprocess.run(
        ["docker", "run", "-d", "--name", name, "--network", "none",
         "-v", f"{host_data}:/opt/data", built_image, "sleep", "infinity"],
        check=True, capture_output=True, timeout=60,
    )
    try:
        wait_for_container_ready(name, deadline_s=60)
        yield name
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
        # stage2 chowns the mount to the runtime UID, which the host test user cannot delete.
        subprocess.run(
            ["docker", "run", "--rm", "-v", f"{host_data}:/clean", "--entrypoint", "sh", built_image,
             "-c", "rm -rf /clean/* /clean/.[!.]*; chown 0:0 /clean"],
            capture_output=True, timeout=30, check=False,
        )


def test_runtime_user_runs_the_locked_pnpm_from_the_image_store(fresh_data_container: str) -> None:
    """pnpm is a required PM package: the image ships its pinned entry outside the
    /opt/data volume and on PATH (#152519, #161394)."""
    probe = """
import json, os, shutil, subprocess
from pathlib import Path
from pm import drift, installed_package

package = installed_package('pnpm')
assert package is not None, 'no lockfile-pinned pnpm in the PM store'
on_path = shutil.which('pnpm')
assert on_path, 'pnpm is not on PATH'
version = subprocess.run([on_path, '--version'], capture_output=True, text=True, check=True).stdout.strip()
print(json.dumps({
    'uid': os.getuid(),
    'entry': str(package.path),
    'binary': str(package.binary.resolve()),
    'on_path': str(Path(on_path).resolve()),
    'locked': package.version,
    'version': version,
    'drift': drift(),
}))
"""
    result = docker_exec(fresh_data_container, "python", "-c", probe)
    assert result.returncode == 0, result.stdout + result.stderr
    out = json.loads(result.stdout)
    assert out["uid"] == 10000
    assert Path(out["entry"]).is_relative_to("/opt/hermes/tools"), out
    assert out["on_path"] == out["binary"], out
    assert out["version"] == out["locked"], out
    assert "pnpm" not in out["drift"], out["drift"]


def test_runtime_reports_no_pnpm_drift(fresh_data_container: str) -> None:
    dispatch = docker_exec(fresh_data_container, "hermes", "memory", "--help")
    assert dispatch.returncode == 0, dispatch.stdout + dispatch.stderr
    assert "pnpm" not in dispatch.stderr, dispatch.stderr

    doctor = docker_exec(fresh_data_container, "hermes", "pm", "doctor", timeout=60)
    pnpm_rows = [line for line in doctor.stdout.splitlines() if " pnpm" in line]
    assert len(pnpm_rows) == 1 and pnpm_rows[0].startswith("✓ pnpm "), doctor.stdout + doctor.stderr


def test_extra_install_passes_the_tool_preflight(fresh_data_container: str) -> None:
    """`hermes pm install --extra <name>` refuses before its venv sync while any
    required tool is missing; that refusal is what blocked Docker extras (#152519)."""
    probe = "import json; from pm import activate; print(json.dumps(activate(allow_incomplete=True)))"
    result = docker_exec(fresh_data_container, "python", "-c", probe)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == []
